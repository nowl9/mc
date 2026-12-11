"""Kernel jail for sandbox children (Linux): no capabilities, Landlock and a small seccomp filter.

The sandbox's static policy and audit hook run inside the snippet's own process. Once numpy and duckdb are
imported, ``ctypes``, ``socket`` and ``duckdb`` sit in ``sys.modules``, and a snippet that reaches them that way
gets past both. The kernel does not care how a call was reached. Before a snippet runs, the sandbox child calls
:func:`apply` on itself, which

* sets ``no_new_privs`` and drops every capability, so root in a Colab VM is no longer special;
* with Landlock (Linux 5.13+), lets the process read only the Python runtime, the directories of the shared
  libraries it has mapped and the bundle's samples, and write only its private temporary directory. Nothing is
  executable. A sealed hold-out file inside a readable tree stays unreadable: such a tree is opened up child by
  child around it. TCP bind and connect are refused (ABI 4+), and signals and abstract unix sockets cannot leave
  the jail (ABI 6+);
* with seccomp, refuses sockets, exec, new sessions and process groups (so the whole group dies with the run),
  signals to other processes, ptrace and process_vm_*, namespaces, io_uring, raising rlimits, and the privileged
  mount, bpf, keyring and file-handle calls.

``os.stat`` still works everywhere: Landlock does not govern metadata, and metadata is what the hold-out rule
permits. This module uses only the standard library, because the sandbox hands its source to the child.
"""

from __future__ import annotations

import contextlib
import ctypes
import errno
import json
import os
import platform
import re
import stat
import struct
import sys

__all__ = ["PTRACE_RANK", "JailError", "apply", "confine_child", "describe", "describe_child", "expected_child",
           "floor_status", "landlock_abi", "plan_read_rules", "probe_reach", "runtime_read_roots"]


class JailError(OSError):
    """The jail could not be applied as planned."""


# --------------------------------------------------------------------------- libc and syscalls

_LIBC = None


def _libc():
    global _LIBC
    if _LIBC is None:
        _LIBC = ctypes.CDLL(None, use_errno=True)
        _LIBC.syscall.restype = ctypes.c_long
        _LIBC.prctl.restype = ctypes.c_int
    return _LIBC


def _arg(a):
    if a is None:
        return ctypes.c_void_p(0)
    if isinstance(a, int):
        return ctypes.c_long(a)
    return a


def _syscall(nr: int, *args) -> int:
    ctypes.set_errno(0)
    r = _libc().syscall(ctypes.c_long(nr), *[_arg(a) for a in args])
    if r < 0:
        e = ctypes.get_errno()
        raise JailError(e, os.strerror(e))
    return r


def _prctl(option: int, a2: int = 0, a3: int = 0, a4: int = 0, a5: int = 0) -> int:
    ctypes.set_errno(0)
    r = _libc().prctl(*(ctypes.c_ulong(v) for v in (option, a2, a3, a4, a5)))
    if r < 0:
        e = ctypes.get_errno()
        raise JailError(e, os.strerror(e))
    return r


# x86_64 has its own syscall table; aarch64, riscv64 and loongarch64 share the asm-generic one. Any other machine
# (ppc64le, s390x, i686, armv7l, ...) numbers its syscalls differently: _nr refuses it rather than guess. So does
# a 32-bit Python under a 64-bit kernel (i386 or armhf on x86_64 or aarch64, or x32): uname reports the kernel's
# machine, but the process calls through a 32-bit syscall table and its seccomp_data.arch is not the 64-bit one.
_POINTER_BITS = struct.calcsize("P") * 8
_MACHINE = None if _POINTER_BITS != 64 else {
    "x86_64": "x86_64", "amd64": "x86_64", "aarch64": "aarch64", "arm64": "aarch64",
    "riscv64": "generic", "loongarch64": "generic"}.get(platform.machine().lower())


def _machine_label() -> str:
    name = platform.machine() or "this machine"
    return name if _POINTER_BITS == 64 else f"{name} with a {_POINTER_BITS}-bit userland"
_AUDIT_ARCH = {"x86_64": 0xC000003E, "aarch64": 0xC00000B7}
_NR = {  # name: (x86_64, aarch64 / asm-generic)
    "socket": (41, 198), "socketpair": (53, 199), "setsid": (112, 157), "setpgid": (109, 154),
    "ptrace": (101, 117), "process_vm_readv": (310, 270), "process_vm_writev": (311, 271),
    "kill": (62, 129), "tkill": (200, 130), "tgkill": (234, 131), "rt_sigqueueinfo": (129, 138),
    "rt_tgsigqueueinfo": (297, 240), "pidfd_open": (434, 434), "pidfd_send_signal": (424, 424),
    "pidfd_getfd": (438, 438), "execve": (59, 221), "execveat": (322, 281), "unshare": (272, 97),
    "setns": (308, 268), "io_uring_setup": (425, 425), "io_uring_enter": (426, 426),
    "io_uring_register": (427, 427), "clone3": (435, 435), "userfaultfd": (323, 282),
    "perf_event_open": (298, 241), "bpf": (321, 280), "keyctl": (250, 219), "add_key": (248, 217),
    "request_key": (249, 218), "open_by_handle_at": (304, 265), "mount": (165, 40), "umount2": (166, 39),
    "pivot_root": (155, 41), "chroot": (161, 51), "setrlimit": (160, 164), "prlimit64": (302, 261),
    "kcmp": (312, 272), "open_tree": (428, 428), "move_mount": (429, 429), "fsopen": (430, 430),
    "fsconfig": (431, 431), "fsmount": (432, 432), "fspick": (433, 433), "mount_setattr": (442, 442),
    "seccomp": (317, 277), "capset": (126, 91), "capget": (125, 90),
}
_DENIED_CALLS = (
    "socket", "socketpair", "setsid", "setpgid", "ptrace", "process_vm_readv", "process_vm_writev", "tkill",
    "pidfd_open", "pidfd_send_signal", "pidfd_getfd", "execve", "execveat", "unshare", "setns", "io_uring_setup",
    "io_uring_enter", "io_uring_register", "userfaultfd", "perf_event_open", "bpf", "keyctl", "add_key",
    "request_key", "open_by_handle_at", "mount", "umount2", "pivot_root", "chroot", "setrlimit", "kcmp",
    "open_tree", "move_mount", "fsopen", "fsconfig", "fsmount", "fspick", "mount_setattr",
)


def _nr(name: str, machine: str | None = None) -> int:
    """``name``'s syscall number; ``machine`` is a :data:`_MACHINE` value (default: this machine's)."""
    table = machine or _MACHINE
    if table == "x86_64":
        return _NR[name][0]
    if table in ("aarch64", "generic"):
        return _NR[name][1]
    raise JailError(errno.ENOTSUP, f"no syscall numbers for {machine or _machine_label()}")


# --------------------------------------------------------------------------- Landlock

_LL_CREATE, _LL_ADD, _LL_RESTRICT = 444, 445, 446   # the same number on every architecture
FS_EXECUTE, FS_WRITE_FILE, FS_READ_FILE, FS_READ_DIR = 1 << 0, 1 << 1, 1 << 2, 1 << 3
FS_REMOVE_DIR, FS_REMOVE_FILE, FS_MAKE_DIR, FS_MAKE_REG = 1 << 4, 1 << 5, 1 << 7, 1 << 8
FS_REFER, FS_TRUNCATE, FS_IOCTL_DEV = 1 << 13, 1 << 14, 1 << 15
_FILE_RIGHTS = FS_EXECUTE | FS_WRITE_FILE | FS_READ_FILE | FS_TRUNCATE | FS_IOCTL_DEV
READ = FS_READ_FILE | FS_READ_DIR
WRITE = READ | FS_WRITE_FILE | FS_REMOVE_DIR | FS_REMOVE_FILE | FS_MAKE_DIR | FS_MAKE_REG | FS_TRUNCATE
_NET_ALL = 0b11                # BIND_TCP | CONNECT_TCP (ABI 4+)
_SCOPE_ALL = 0b11              # ABSTRACT_UNIX_SOCKET | SIGNAL (ABI 6+)
MAX_RULES = 4096


def landlock_abi() -> int:
    """The kernel's Landlock ABI version, 0 when Landlock is missing or disabled."""
    if platform.system() != "Linux":
        return 0
    try:
        return max(0, _syscall(_LL_CREATE, None, 0, 1))   # LANDLOCK_CREATE_RULESET_VERSION
    except (JailError, AttributeError, OSError):
        return 0


def _fs_handled(abi: int) -> int:
    mask = (1 << 13) - 1                       # ABI 1: EXECUTE .. MAKE_SYM
    if abi >= 2:
        mask |= FS_REFER
    if abi >= 3:
        mask |= FS_TRUNCATE
    if abi >= 5:
        mask |= FS_IOCTL_DEV
    return mask


def _inside(path: str, root: str) -> bool:
    return path == root or path.startswith(root.rstrip("/") + "/")


def runtime_read_roots(modules=()) -> list[str]:
    """Directories a Python child needs to keep importing after the jail closes: the standard library, the site
    directories, the packages of ``modules`` and the directories of every shared library already mapped (for
    the libraries numpy and the standard library load lazily). Read before the jail closes: it reads /proc."""
    import site
    import sys
    import sysconfig

    paths = sysconfig.get_paths()
    roots = [paths.get(k) for k in ("stdlib", "platstdlib", "purelib", "platlib")]
    try:
        roots += site.getsitepackages()
    except AttributeError:  # pragma: no cover - virtualenv's old site.py
        pass
    roots += [p for p in sys.path if p.rstrip("/").endswith("lib-dynload")]
    for mod in modules:
        f = getattr(mod, "__file__", None)
        if f:
            roots.append(os.path.dirname(os.path.dirname(os.path.abspath(f))))
    try:
        with open("/proc/self/maps", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                parts = line.split(None, 5)
                if len(parts) == 6:
                    path = parts[5].strip().removesuffix(" (deleted)")
                    if path.startswith("/") and ".so" in os.path.basename(path):
                        roots.append(os.path.dirname(path))
    except OSError:
        pass
    real: list[str] = []
    for r in roots:
        if r and os.path.isdir(r):
            rr = os.path.realpath(r)
            if rr not in real:
                real.append(rr)
    keep: list[str] = []
    for r in sorted(real, key=len):
        if not any(_inside(r, k) for k in keep):
            keep.append(r)
    return keep


def plan_read_rules(roots, sealed=(), sealed_roots=(), sealed_regexes=(), *, limit: int = MAX_RULES):
    """Read grants covering ``roots`` minus the sealed hold-out.

    Returns ``(read, list_only, withheld)``. A root that holds a sealed file, or the root of a sealed pattern, is
    not granted whole: it gets ``READ_DIR`` (names only) and each child is planned in turn, so the sealed entries
    are never readable. A root that is sealed, lies inside a sealed file's path or matches a sealed pattern is
    withheld. Symlinks are judged by where they lead."""
    concrete = set()
    for p in sealed:
        concrete.add(os.path.abspath(p))
        concrete.add(os.path.realpath(p))
    pattern_roots = {os.path.realpath(r) for r in sealed_roots if r}
    anchors = concrete | pattern_roots
    rxs = [re.compile(r) for r in sealed_regexes]
    read: list[str] = []
    list_only: list[str] = []
    withheld: list[str] = []

    def is_sealed(path: str, real: str) -> bool:
        if real in pattern_roots or any(_inside(real, c) or _inside(path, c) for c in concrete):
            return True
        return any(rx.match(path) or rx.match(real) for rx in rxs)

    def visit(path: str, depth: int) -> None:
        if len(read) + len(list_only) > limit:
            raise JailError(errno.E2BIG, f"more than {limit} Landlock rules needed around the sealed hold-out")
        real = os.path.realpath(path)
        if is_sealed(path, real):
            withheld.append(path)
            return
        below = [a for a in anchors if a != real and _inside(a, real)]
        if not below:
            read.append(real)
            return
        if depth > 64 or not os.path.isdir(real) or (depth and os.path.islink(path)):
            withheld.append(path)
            return
        list_only.append(real)
        try:
            names = sorted(os.listdir(real))
        except OSError:
            return
        for name in names:
            visit(os.path.join(real, name), depth + 1)

    for root in roots:
        if root:
            visit(os.path.abspath(root), 0)
    return read, list_only, withheld


def _landlock(abi: int, rules: list[tuple[str, int]]) -> int:
    handled = _fs_handled(abi)
    size = 8 if abi < 4 else 16 if abi < 6 else 24
    attr = struct.pack("=QQQ", handled, _NET_ALL if abi >= 4 else 0, _SCOPE_ALL if abi >= 6 else 0)[:size]
    attr_buf = ctypes.create_string_buffer(attr, size)
    ruleset = _syscall(_LL_CREATE, ctypes.addressof(attr_buf), size, 0)
    added = 0
    try:
        for path, access in rules:
            try:
                fd = os.open(path, os.O_PATH | os.O_CLOEXEC)
            except FileNotFoundError:
                continue
            try:
                mode = os.fstat(fd).st_mode
                acc = access & handled
                if not stat.S_ISDIR(mode):
                    acc &= _FILE_RIGHTS
                if not acc:
                    continue
                rule = ctypes.create_string_buffer(struct.pack("=Qi", acc, fd), 12)   # landlock_path_beneath_attr
                _syscall(_LL_ADD, ruleset, 1, ctypes.addressof(rule), 0)              # LANDLOCK_RULE_PATH_BENEATH
                added += 1
            finally:
                os.close(fd)
        _syscall(_LL_RESTRICT, ruleset, 0)
    finally:
        os.close(ruleset)
    return added


# --------------------------------------------------------------------------- capabilities and seccomp


class _CapHeader(ctypes.Structure):
    _fields_ = [("version", ctypes.c_uint32), ("pid", ctypes.c_int)]


class _CapData(ctypes.Structure):
    _fields_ = [("effective", ctypes.c_uint32), ("permitted", ctypes.c_uint32), ("inheritable", ctypes.c_uint32)]


def _drop_capabilities() -> None:
    for cap in range(64):              # the bounding set needs CAP_SETPCAP, which goes last
        try:
            _prctl(24, cap)            # PR_CAPBSET_DROP
        except JailError as exc:
            if exc.errno == errno.EINVAL:
                break
            if exc.errno != errno.EPERM:
                raise
    try:
        _prctl(47, 4)                  # PR_CAP_AMBIENT, PR_CAP_AMBIENT_CLEAR_ALL
    except JailError:
        pass
    _capset((_CapData * 2)())          # empty effective, permitted and inheritable sets


def _capcall(name: str, data) -> None:
    """capget(2) or capset(2) with a _LINUX_CAPABILITY_VERSION_3 header, through libc's wrapper (the syscall
    numbers differ between machines), or the raw syscall where libc has none."""
    hdr = _CapHeader(0x20080522, 0)
    fn = getattr(_libc(), name, None)
    if fn is None:
        _syscall(_nr(name), ctypes.addressof(hdr), ctypes.addressof(data))
        return
    fn.restype = ctypes.c_int
    ctypes.set_errno(0)
    if fn(ctypes.c_void_p(ctypes.addressof(hdr)), ctypes.c_void_p(ctypes.addressof(data))) != 0:
        e = ctypes.get_errno()
        raise JailError(e, os.strerror(e))


def _capset(data) -> None:
    _capcall("capset", data)


_LD_W, _JEQ, _JGE, _RET = 0x20, 0x15, 0x35, 0x06
_RET_ALLOW, _RET_ERRNO, _RET_KILL = 0x7FFF0000, 0x00050000, 0x80000000


def seccomp_program(self_pid: int, machine: str | None = None) -> bytes:
    """The classic-BPF filter :func:`apply` installs, as ``struct sock_filter`` bytes."""
    label = machine or _machine_label()
    machine = machine or _MACHINE
    if machine not in _AUDIT_ARCH:
        raise JailError(errno.ENOTSUP, f"no seccomp filter for {label}")
    col = 0 if machine == "x86_64" else 1
    nr = {k: v[col] for k, v in _NR.items()}
    me = self_pid & 0xFFFFFFFF
    prog: list[list] = []
    labels: dict[str, int] = {}

    def op(code, k=0, jt=0, jf=0):
        prog.append([code, jt, jf, k])

    op(_LD_W, 4)                                       # seccomp_data.arch
    op(_JEQ, _AUDIT_ARCH[machine], 0, "KILL")          # a foreign ABI (int 0x80, compat): kill
    op(_LD_W, 0)                                       # seccomp_data.nr
    if machine == "x86_64":
        op(_JGE, 0x40000000, "DENY", 0)                # the x32 ABI
    for name in _DENIED_CALLS:
        op(_JEQ, nr[name], "DENY", 0)
    op(_JEQ, nr["clone3"], "ENOSYS", 0)                # glibc falls back to clone(2), whose flags are visible
    op(_JEQ, nr["kill"], "KILL_ARG", 0)
    for name in ("tgkill", "rt_sigqueueinfo", "rt_tgsigqueueinfo"):
        op(_JEQ, nr[name], "SELF_ARG", 0)
    op(_JEQ, nr["prlimit64"], "PRLIMIT", 0)
    op(_RET, _RET_ALLOW)
    labels["KILL_ARG"] = len(prog)                     # kill(pid): own pid, own group (0 or -pid) only
    op(_LD_W, 16)
    op(_JEQ, 0, "ALLOW", 0)
    op(_JEQ, me, "ALLOW", 0)
    op(_JEQ, (-self_pid) & 0xFFFFFFFF, "ALLOW", "DENY")
    labels["SELF_ARG"] = len(prog)                     # tgkill / rt_(tg)sigqueueinfo: own thread group only
    op(_LD_W, 16)
    op(_JEQ, me, "ALLOW", "DENY")
    labels["PRLIMIT"] = len(prog)                      # prlimit64 may read limits, never set them
    op(_LD_W, 32)
    op(_JEQ, 0, 0, "DENY")
    op(_LD_W, 36)
    op(_JEQ, 0, "ALLOW", "DENY")
    labels["ALLOW"] = len(prog)
    op(_RET, _RET_ALLOW)
    labels["DENY"] = len(prog)
    op(_RET, _RET_ERRNO | errno.EPERM)
    labels["ENOSYS"] = len(prog)
    op(_RET, _RET_ERRNO | errno.ENOSYS)
    labels["KILL"] = len(prog)
    op(_RET, _RET_KILL)
    out = bytearray()
    for i, (code, jt, jf, k) in enumerate(prog):
        jt = labels[jt] - i - 1 if isinstance(jt, str) else jt
        jf = labels[jf] - i - 1 if isinstance(jf, str) else jf
        if not (0 <= jt <= 255 and 0 <= jf <= 255):
            raise JailError(errno.E2BIG, "seccomp jump out of range")
        out += struct.pack("=HBBI", code, jt, jf, k & 0xFFFFFFFF)
    return bytes(out)


class _SockFprog(ctypes.Structure):
    _fields_ = [("len", ctypes.c_ushort), ("filter", ctypes.c_void_p)]


def _seccomp_state(status_fd: int | None = None) -> tuple[int, int | None]:
    """This thread's seccomp mode (PR_GET_SECCOMP: 0 none, 2 filter) and, where the kernel counts them (Linux 5.9+:
    ``Seccomp_filters`` in /proc/thread-self/status, read through ``status_fd`` if given, which stays readable once
    a Landlock domain closes /proc), how many filters it has."""
    mode = _prctl(21)
    try:
        if status_fd is None:
            with open("/proc/thread-self/status", "rb") as fh:
                data = fh.read()
        else:
            data = os.pread(status_fd, 1 << 16, 0)
    except OSError:
        return mode, None
    m = re.search(rb"^Seccomp_filters:\s*(\d+)", data, re.M)
    return mode, (int(m.group(1)) if m else None)


def _seccomp(self_pid: int, status_fd: int | None = None) -> None:
    """Install the sandbox's filter on every thread, and check the kernel took it: one more filter than before (a
    filter inherited from a container runtime already sets the mode to 2). A seccomp(2) that returned 0 without
    installing one (a shim, an emulator) is no jail. A kernel that counts no filters, under an inherited one, leaves
    the call's own success as the only evidence."""
    code = seccomp_program(self_pid)
    buf = ctypes.create_string_buffer(code, len(code))
    fprog = _SockFprog(len(code) // 8, ctypes.addressof(buf))
    mode, before = _seccomp_state(status_fd)
    # SECCOMP_SET_MODE_FILTER with SECCOMP_FILTER_FLAG_TSYNC: every thread of the process, or none
    if _syscall(_nr("seccomp"), 1, 1, ctypes.addressof(fprog)) != 0:
        raise JailError(errno.EBUSY, "a thread could not take the seccomp filter")
    now, after = _seccomp_state(status_fd)
    if before is not None and after is not None:
        if after != before + 1:
            raise JailError(errno.ENOTSUP, f"the kernel reports {after} seccomp filter(s) after installing one "
                                           f"onto {before}")
    elif mode != 2 and now != 2:                      # PR_GET_SECCOMP: 2 is SECCOMP_MODE_FILTER
        raise JailError(errno.ENOTSUP, "the kernel reports no seccomp filter in force after installing one")


# --------------------------------------------------------------------------- apply


def _threads() -> int:
    try:
        return len(os.listdir("/proc/self/task"))
    except OSError:
        return 0


def apply(*, read=(), read_files=(), write=(), sealed=(), sealed_roots=(), sealed_regexes=(),
          landlock: bool = True, seccomp: bool = True) -> dict:
    """Jail the calling process. Never raises: the returned status says what holds.

    ``status["landlock"]`` is the Landlock ABI in force (0: no filesystem jail); ``status["seccomp"]`` and
    ``status["capabilities"]`` report the rest; ``status["errors"]`` says what failed. Landlock binds only the
    calling thread, so it is skipped (and reported) when the process already has other threads."""
    st: dict = {"landlock": 0, "landlock_rules": 0, "withheld": [], "seccomp": False, "no_new_privs": False,
                "capabilities": "unchanged", "errors": []}
    if platform.system() != "Linux":
        st["errors"].append(f"no kernel jail on {platform.system()}")
        return st
    n_threads = _threads()
    status_fd = None
    if seccomp:                 # opened before a Landlock domain closes /proc: the filter count is read through it
        with contextlib.suppress(OSError):
            status_fd = os.open("/proc/thread-self/status", os.O_RDONLY | os.O_CLOEXEC)
    try:
        return _apply(st, status_fd, n_threads, read=read, read_files=read_files, write=write, sealed=sealed,
                      sealed_roots=sealed_roots, sealed_regexes=sealed_regexes, landlock=landlock, seccomp=seccomp)
    finally:
        if status_fd is not None:
            os.close(status_fd)


def _apply(st: dict, status_fd: int | None, n_threads: int, *, read, read_files, write, sealed, sealed_roots,
           sealed_regexes, landlock: bool, seccomp: bool) -> dict:
    try:
        _prctl(38, 1)                                  # PR_SET_NO_NEW_PRIVS
        st["no_new_privs"] = True
    except (JailError, AttributeError) as exc:
        st["errors"].append(f"no_new_privs: {exc}")
        return st
    plan = None
    if landlock:
        abi = landlock_abi()
        if not abi:
            st["errors"].append("Landlock is not available on this kernel")
        elif n_threads != 1:
            st["errors"].append(f"Landlock skipped: {n_threads} threads, and it binds only the calling thread")
        else:
            try:
                plan = (abi, plan_read_rules(read, sealed, sealed_roots, sealed_regexes))
            except (JailError, OSError) as exc:
                st["errors"].append(f"Landlock plan: {exc}")
    try:
        _drop_capabilities()
        st["capabilities"] = "none"
    except (JailError, AttributeError) as exc:
        st["errors"].append(f"capabilities: {exc}")
    if plan is not None:
        abi, (grant, list_only, withheld) = plan
        rules = [(p, READ) for p in grant] + [(p, FS_READ_DIR) for p in list_only]
        rules += [(p, FS_READ_FILE) for p in read_files] + [(p, WRITE) for p in write]
        if os.path.exists("/etc/ld.so.cache"):
            rules.append(("/etc/ld.so.cache", FS_READ_FILE))   # dlopen() of a library numpy loads lazily
        try:
            st["landlock_rules"] = _landlock(abi, rules)
            st["landlock"] = abi
            st["withheld"] = withheld
        except (JailError, OSError) as exc:
            st["errors"].append(f"Landlock: {exc}")
    if seccomp:
        try:
            _seccomp(os.getpid(), status_fd)
            st["seccomp"] = True
        except (JailError, AttributeError, OSError) as exc:
            st["errors"].append(f"seccomp: {exc}")
    return st


# --------------------------------------------------------------------------- a trusted child, lightly confined

# The project's test suite and the reviewer CLIs cannot run in the sandbox's jail (they need the network, the
# project tree, their own sandboxes). What they must not do is read the memory of the council, of the notebook
# kernel or of the shell, which hold the keys. Run as ``python -I -S jail.py --confine CONFIG -- COMMAND...``
# (see council.proc.confined), this module takes CAP_SYS_PTRACE out of what COMMAND will hold, sets
# no_new_privs where allowed (a setuid program cannot give it back) and, where the kernel has Landlock, puts it in
# a domain of its own: the kernel then refuses it ptrace access (/proc/<pid>/mem, process_vm_readv) to every
# process outside the domain, whatever its user and capabilities. Then it tries, as COMMAND will be, to open the
# memory and environment block of the processes CONFIG names, and reports what it could open.
CAP_SETPCAP, CAP_SYS_PTRACE, CAP_SYS_ADMIN = 8, 19, 21
_FS_MAKE_BLOCK = 1 << 11
_SCOPE_SIGNAL = 1 << 1
# what a confined child keeps of CAP_SYS_PTRACE, from least to most: :func:`floor_status` keeps the lower of the
# launcher's report and what the starting process can grant
PTRACE_RANK = {"unchanged": 0, "not held": 1, "dropped": 2, "not in the bounding set": 2}


def _capget():
    data = (_CapData * 2)()
    _capcall("capget", data)
    return data


def _held(data, cap: int, field: str) -> bool:
    idx, bit = divmod(cap, 32)
    return bool(getattr(data[idx], field) >> bit & 1)


def _bset_has(cap: int) -> bool:
    try:
        return _prctl(23, cap) == 1                         # PR_CAPBSET_READ
    except JailError:
        return False


def _lower_ptrace() -> str:
    """Take CAP_SYS_PTRACE out of the bounding, inheritable and ambient sets: what this process execs next does
    not hold it (root included: root's programs get the bounding set). Where that holds, take it out of this
    process's own sets too, so what the launcher probes is what the command will reach. Returns 'dropped', 'not in
    the bounding set' (nothing to drop) or 'not held' (an unprivileged process that cannot drop it: it stays in the
    bounding set, so a setuid-root or file-capability program can still hand it out, unless no_new_privs is set)."""
    was_in_bset = in_bset = _bset_has(CAP_SYS_PTRACE)
    if in_bset:
        try:
            _prctl(24, CAP_SYS_PTRACE)                      # PR_CAPBSET_DROP, needs CAP_SETPCAP
            in_bset = False
        except JailError as exc:
            if exc.errno != errno.EPERM:
                raise
    try:
        _prctl(47, 3, CAP_SYS_PTRACE)                       # PR_CAP_AMBIENT, PR_CAP_AMBIENT_LOWER
    except JailError:
        pass
    data = _capget()
    idx, bit = divmod(CAP_SYS_PTRACE, 32)
    if os.geteuid() != 0 and in_bset and _held(data, CAP_SYS_PTRACE, "permitted"):
        raise JailError(errno.EPERM, "CAP_SYS_PTRACE is held and stays in the bounding set (no CAP_SETPCAP)")
    if os.geteuid() == 0 and in_bset:
        raise JailError(errno.EPERM, "CAP_SYS_PTRACE stays in the bounding set (no CAP_SETPCAP)")
    fields = ("inheritable",) if in_bset else ("inheritable", "permitted", "effective")
    if any(_held(data, CAP_SYS_PTRACE, f) for f in fields):
        for f in fields:
            setattr(data[idx], f, getattr(data[idx], f) & ~(1 << bit) & 0xFFFFFFFF)
        _capset(data)
    if in_bset:
        return "not held"
    return "dropped" if was_in_bset else "not in the bounding set"


def _child_domain(abi: int, landlock: str) -> str:
    """Enter a Landlock domain that restricts nothing a test suite or a CLI needs: with ABI 6+, only signals to
    processes outside it; before that (``landlock='any'``), only the creation of block devices, which also
    stops mount(2) inside it. Either way the kernel refuses ptrace access to processes outside the domain."""
    kind = _domain_kind(abi, landlock)
    if abi >= 6:
        attr = struct.pack("=QQQ", 0, 0, _SCOPE_SIGNAL)
    elif kind:
        attr = struct.pack("=Q", _FS_MAKE_BLOCK)
    else:
        return ""
    buf = ctypes.create_string_buffer(attr, len(attr))
    ruleset = _syscall(_LL_CREATE, ctypes.addressof(buf), len(attr), 0)
    try:
        _syscall(_LL_RESTRICT, ruleset, 0)
    finally:
        os.close(ruleset)
    return kind


def _no_new_privs_set() -> bool:
    try:
        with open("/proc/self/status", encoding="utf-8") as fh:
            return any(line.split()[1:2] == ["1"] for line in fh if line.startswith("NoNewPrivs:"))
    except OSError:
        return False


def confine_child(*, landlock: str = "scope", no_new_privs: bool = False) -> dict:
    """Confine the calling process before it execs a trusted child. Never raises.

    ``no_new_privs``: set it (PR_SET_NO_NEW_PRIVS), so no setuid or file-capability program the child runs gains
    privileges, CAP_SYS_PTRACE included; it also lets a process without CAP_SYS_ADMIN enter a Landlock domain.
    ``landlock``: ``'scope'`` enters a domain only on ABI 6+ (signal scope, which leaves mount(2) alone, as a
    CLI that builds its own sandbox may need); ``'any'`` also uses a block-device domain on older ABIs; ``'none'``
    skips Landlock. Entering a domain needs CAP_SYS_ADMIN or ``no_new_privs``."""
    st: dict = {"ptrace": "unchanged", "landlock": "", "no_new_privs": False, "errors": []}
    if platform.system() != "Linux":
        st["errors"].append(f"no confinement on {platform.system()}")
        return st
    try:
        st["ptrace"] = _lower_ptrace()
    except (JailError, AttributeError, OSError) as exc:
        st["errors"].append(f"CAP_SYS_PTRACE: {exc}")
    if no_new_privs:
        try:
            _prctl(38, 1)                                   # PR_SET_NO_NEW_PRIVS
        except (JailError, AttributeError) as exc:
            st["errors"].append(f"no_new_privs: {exc}")
    st["no_new_privs"] = _no_new_privs_set()                # also true when this process inherited it
    if landlock == "none":
        return st
    abi = landlock_abi()
    if not abi:
        st["errors"].append("this kernel has no Landlock")
        return st
    if abi < 6 and landlock != "any":
        st["errors"].append(f"Landlock ABI {abi} has no signal scope; no domain entered")
        return st
    try:
        admin = _held(_capget(), CAP_SYS_ADMIN, "effective")
    except (JailError, AttributeError, OSError):
        admin = False
    if not admin and not st["no_new_privs"]:
        st["errors"].append("a Landlock domain needs no_new_privs here; none entered")
        return st
    try:
        st["landlock"] = _child_domain(abi, landlock)
    except (JailError, OSError) as exc:
        st["errors"].append(f"Landlock: {exc}")
    return st


def _domain_kind(abi: int, landlock: str) -> str:
    if abi >= 6:
        return f"Landlock signal scope (ABI {abi})"
    return f"Landlock domain (ABI {abi})" if landlock == "any" and abi else ""


def expected_child(*, landlock: str = "scope", no_new_privs: bool = False) -> dict:
    """The most :func:`confine_child` can report in a launcher this process starts, worked out here from this
    process's own capabilities, no_new_privs and the kernel's Landlock ABI. A child cannot change it, so
    :func:`floor_status` holds the launcher's report to it. Linux; elsewhere nothing is granted."""
    st: dict = {"ptrace": "unchanged", "landlock": "", "no_new_privs": False}
    if platform.system() != "Linux":
        return st
    root = os.geteuid() == 0

    def launcher_has(cap: int) -> bool:   # root's programs get the bounding set; others what is ambient
        if root:
            return _bset_has(cap)
        try:
            return _prctl(47, 1, cap) == 1                  # PR_CAP_AMBIENT, PR_CAP_AMBIENT_IS_SET
        except JailError:
            return False

    if not _bset_has(CAP_SYS_PTRACE):
        st["ptrace"] = "not in the bounding set"
    elif launcher_has(CAP_SETPCAP):
        st["ptrace"] = "dropped"
    elif not root and not launcher_has(CAP_SYS_PTRACE):
        st["ptrace"] = "not held"
    st["no_new_privs"] = bool(no_new_privs) or _no_new_privs_set()
    abi = landlock_abi() if landlock != "none" else 0
    if abi and (abi >= 6 or landlock == "any") and (launcher_has(CAP_SYS_ADMIN) or st["no_new_privs"]):
        st["landlock"] = _domain_kind(abi, landlock)
    return st


def floor_status(reported: dict, expected: dict) -> dict:
    """The launcher's report, no better than ``expected`` (:func:`expected_child`): a report that claims more than
    the starting process can grant did not come from a working launcher, and the claim is dropped."""
    st = dict(reported)
    errors = list(st.get("errors") or [])
    got, most = st.get("ptrace"), expected.get("ptrace", "unchanged")
    if PTRACE_RANK.get(got, 0) > PTRACE_RANK.get(most, 0):
        errors.append(f"the launcher reported CAP_SYS_PTRACE {got!r}, more than this process can grant ({most!r})")
        st["ptrace"] = most
    if st.get("landlock") and not expected.get("landlock"):
        errors.append(f"the launcher reported a {st['landlock']}, which this process cannot give it")
        st["landlock"] = ""
    if st.get("no_new_privs") and not expected.get("no_new_privs"):
        errors.append("the launcher reported no_new_privs, which was not asked for")
        st["no_new_privs"] = False
    st["errors"] = errors
    return st


def probe_reach(pids) -> list[dict]:
    """For each pid: could this process open its memory (``/proc/<pid>/mem``, what ptrace access gives), its
    environment block (``/proc/<pid>/environ``) and its command line (``/proc/<pid>/cmdline``, which any process
    may read unless ``/proc`` hides other processes)? Opens only; nothing is read. ``None`` when the process is
    gone."""
    out = []
    for pid in pids:
        if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 0:
            continue
        row: dict = {"pid": pid}
        for what in ("mem", "environ", "cmdline"):
            try:
                os.close(os.open(f"/proc/{pid}/{what}", os.O_RDONLY | os.O_CLOEXEC))
                row[what] = True
            except (FileNotFoundError, ProcessLookupError):
                row[what] = None
            except OSError:
                row[what] = False
        out.append(row)
    return out


def describe_child(st: dict | None) -> str:
    if not st:
        return "not confined"
    parts = []
    if st.get("ptrace") in ("dropped", "not in the bounding set"):
        parts.append("without CAP_SYS_PTRACE")
    elif st.get("ptrace") == "not held":
        parts.append("unprivileged" + ("" if st.get("no_new_privs") else " (a setuid program could give it "
                                                                          "CAP_SYS_PTRACE)"))
    if st.get("landlock"):
        parts.append(f"in a {st['landlock']}")
    if st.get("errors"):
        parts.append("; ".join(st["errors"]))
    return ", ".join(parts) or "not confined"


def _start_environ() -> dict:
    """The environment this process was started with (Python's start-up may have added LC_CTYPE since)."""
    try:
        with open("/proc/self/environ", "rb") as fh:
            data = fh.read()
    except OSError:
        return dict(os.environ)
    env = {}
    for raw in data.split(b"\0"):
        key, eq, value = raw.partition(b"=")
        if eq and key:
            env[key] = value
    return env


def _launch(argv: list[str]) -> int:
    """``python -I -S jail.py --confine CONFIG -- COMMAND...``: :func:`confine_child`, probe what the confined
    process can open of the processes CONFIG's ``probe`` names (:func:`probe_reach`), write the status as one JSON
    line to the pipe CONFIG's ``status_fd`` names and close it, then exec COMMAND (searched on its own PATH) with
    the environment this process was started with. COMMAND never holds the pipe, so it cannot rewrite the report."""
    if len(argv) < 4 or argv[0] != "--confine" or argv[2] != "--":
        print("usage: jail.py --confine CONFIG -- COMMAND...", file=sys.stderr)
        return 64
    try:
        cfg = json.loads(argv[1])
    except ValueError:
        print("jail.py: CONFIG is not JSON", file=sys.stderr)
        return 64
    if not isinstance(cfg, dict):
        print("jail.py: CONFIG is not a JSON object", file=sys.stderr)
        return 64
    st = confine_child(landlock=str(cfg.get("landlock", "scope")), no_new_privs=cfg.get("no_new_privs") is True)
    probe = cfg.get("probe")
    if isinstance(probe, list):
        st["reach"] = probe_reach(probe)
    fd = cfg.get("status_fd")
    if isinstance(fd, int) and not isinstance(fd, bool) and fd > 2:
        try:
            view = memoryview((json.dumps(st) + "\n").encode("utf-8"))
            while view:
                view = view[os.write(fd, view):]
        except OSError:
            pass
        finally:
            with contextlib.suppress(OSError):
                os.close(fd)
    cmd = argv[3:]
    try:
        os.execvpe(cmd[0], cmd, _start_environ())
    except OSError as exc:
        print(f"jail.py: cannot run {cmd[0]}: {exc.strerror}", file=sys.stderr)
        return 127
    return 127                                              # pragma: no cover - execvpe does not return


def describe(st: dict) -> str:
    parts = [f"Landlock ABI {st['landlock']} ({st['landlock_rules']} rules)" if st.get("landlock")
             else "no Landlock"]
    parts.append("seccomp" if st.get("seccomp") else "no seccomp")
    parts.append("no capabilities" if st.get("capabilities") == "none" else "capabilities unchanged")
    if st.get("withheld"):
        parts.append(f"{len(st['withheld'])} sealed path(s) withheld from readable trees")
    if st.get("errors"):
        parts.append("; ".join(st["errors"]))
    return ", ".join(parts)


if __name__ == "__main__":
    raise SystemExit(_launch(sys.argv[1:]))
