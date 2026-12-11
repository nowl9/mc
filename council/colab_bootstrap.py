"""Colab / VPS bootstrap and the encrypted OAuth vault (COUNCIL_SPEC section 1).

In a notebook cell::

    from council.colab_bootstrap import bootstrap, council_env, mount_drive, unpack_oauth_vault, pack_oauth_vault
    bootstrap()                  # install missing deps; report secrets (never exported) and tools
    env, _ = council_env()       # the secrets and google.colab.ai's token, for the `python -m council` process
    mount_drive()                # /content/drive
    unpack_oauth_vault()         # restore ~/.codex and ~/.gemini from Drive (if a vault exists)
    ...                          # codex login / agy login once, if needed
    pack_oauth_vault()           # save the refreshed OAuth state back to Drive, encrypted

The vault is ``~/.codex`` and ``~/.gemini`` packed into a ``.tar.gz`` and
encrypted symmetrically: Fernet (AES-128-CBC + HMAC-SHA256) under a key
derived with scrypt from a passphrase read from Colab ``userdata``
(``COUNCIL_VAULT_PASSPHRASE``, falling back to the environment), or
``gpg --symmetric`` (AES-256) as the alternative. It is written atomically with
mode 0600 to ``/content/drive/MyDrive/pm-maker-council/oauth-vault.tar.gz.enc``
by default; a path under ``/content/drive`` is refused while Drive is not
mounted there (it would be the VM's disk). Bulky non-OAuth state (``sessions``,
``log``, ``logs``, ``tmp``, ``cache``, ``history.jsonl``) is left out and
listed. Packing strictly REFUSES ``.pem``, ``.key`` and ``.env`` files,
other private-key containers and credential stores (Stage 0's file-name rule,
backup copies such as ``app.env.bak`` or ``id_ed25519.old`` included), any
path through a trading venue or wallet directory, and trading credentials by
content: every byte of every packed file is scanned, as UTF-8 and as
UTF-16/32 (NULs dropped), and compressed files or archives, which cannot be
scanned, are refused. By default the pack aborts and names them;
``skip_refused=True`` leaves them out instead, but a vault over 200 MiB always
aborts the pack, and the archive passes unpacking's checks before it replaces
the old vault. Symlinks, devices and FIFOs are
never archived. Unpacking tries only the method the vault was packed with
(Fernet unless you say gpg), accepts a gpg vault only if gpg decrypted it with
the passphrase and verified its integrity (a plaintext packet is refused),
accepts only regular files and directories under ``.codex/`` and ``.gemini/``,
re-applies the refusal rules to every member's path and content before
anything is written, never follows a symlink at any level, and restores files
0600 and directories 0700. Secret values are never printed.
"""

from __future__ import annotations

import argparse
import base64
import importlib
import importlib.metadata as md
import importlib.util
import io
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any, Iterator

# import name -> pip requirement: the floors the council was tested against, identical to pyproject.toml's
# dependencies (a test keeps the two in step). pytest is needed at run time: Stage 0 runs the baseline suite.
REQUIREMENTS: dict[str, str] = {
    "duckdb": "duckdb>=2.0",
    "numpy": "numpy>=1.26",
    "pydantic": "pydantic>=2.7",
    "jsonschema": "jsonschema>=4.21",
    "anthropic": "anthropic>=2.19",
    "cryptography": "cryptography>=42",
    "pytest": "pytest>=8.0",
}
# Colab secrets the council process needs. google.colab.userdata answers only inside the notebook kernel, and the
# notebook runs the council as a child process (`python -m council`), so the kernel reads them (council_env) and
# hands them to that child through a pipe (council.envguard.handover): they never enter its environment block,
# which /proc/<pid>/environ would show its own children. Nothing is exported to the kernel's own os.environ.
# Inside the council, ANTHROPIC_API_KEY reaches only the judge (the reviewer CLIs get an allow-listed environment
# without it) and CODEX_API_KEY only codex exec; the baseline tests get neither. OPENAI_API_KEY is not read:
# codex exec ignores it. MODEL_PROXY_API_KEY is Colab's own token for google.colab.ai (Reviewer_Alpha), not a
# secret you add: colabtools reads it from os.environ, or else from userdata, which a child process cannot reach,
# so the kernel reads it here and google.colab.ai inside the council finds it in os.environ. No reviewer CLI or
# test gets it in its environment, and none can read the council's memory or environment block (envguard, jail).
COUNCIL_SECRET_NAMES = ("ANTHROPIC_API_KEY", "CODEX_API_KEY", "MODEL_PROXY_API_KEY")
CODEX_NPM_PACKAGE = "@openai/codex"

VAULT_DIRS = (".codex", ".gemini")
VAULT_PASSPHRASE_SECRET = "COUNCIL_VAULT_PASSPHRASE"
VAULT_MIN_PASSPHRASE = 12
DRIVE_MOUNT = Path("/content/drive")
DEFAULT_VAULT_PATH = DRIVE_MOUNT / "MyDrive" / "pm-maker-council" / "oauth-vault.tar.gz.enc"
DEFAULT_EXCLUDES = ("sessions", "log", "logs", "tmp", "cache", "history.jsonl")  # bulky, not OAuth state
VAULT_FILE_MAX = 50 * 1024 * 1024
VAULT_TOTAL_MAX = 200 * 1024 * 1024
MAGIC = b"PMCOUNCIL-VAULT\x01"        # 16 bytes; then log2(n), r, p, 16-byte salt, Fernet token
SCRYPT_LOG2_N, SCRYPT_R, SCRYPT_P = 15, 8, 1


# =========================================================================== environment


def in_colab() -> bool:
    if "google.colab" in sys.modules:
        return True
    try:
        return importlib.util.find_spec("google.colab") is not None
    except (ImportError, ValueError):
        return False


def _version_tuple(v: str) -> tuple[int, ...]:
    return tuple(int(x) for x in re.findall(r"\d+", v)[:3])


def missing_requirements(requirements: dict[str, str] | None = None) -> list[str]:
    """Requirements that are absent or older than the minimum."""
    out = []
    for req in (requirements or REQUIREMENTS).values():
        dist, _, minimum = req.partition(">=")
        try:
            have = md.version(dist)
        except md.PackageNotFoundError:
            out.append(req)
            continue
        if minimum and _version_tuple(have) < _version_tuple(minimum):
            out.append(req)
    return out


def pip_install(requirements: list[str], *, quiet: bool = True) -> int:
    if not requirements:
        return 0
    cmd = [sys.executable, "-m", "pip", "install", *(["-q"] if quiet else []), *requirements]
    return subprocess.run(cmd, check=False).returncode


def colab_secret(name: str) -> str | None:
    """``google.colab.userdata.get(name)``, then ``os.environ``. Never logged."""
    try:
        from google.colab import userdata  # type: ignore[import-not-found]

        try:
            value = userdata.get(name)
        except Exception:  # SecretNotFoundError / NotebookAccessError / TimeoutException
            value = None
        if value:
            return value
    except Exception:  # not in Colab
        pass
    return os.environ.get(name) or None


def read_colab_secrets(names: tuple[str, ...] = COUNCIL_SECRET_NAMES) -> tuple[dict[str, str], dict[str, str]]:
    """Read Colab secrets in this process (it must be the notebook kernel). Returns (values, status), status
    being name -> 'loaded' | 'absent (...)'. Nothing is printed or exported."""
    try:
        from google.colab import userdata  # type: ignore[import-not-found]
    except Exception:
        return {}, {n: "absent (not in Colab)" for n in names}
    values: dict[str, str] = {}
    status: dict[str, str] = {}
    for n in names:
        try:
            value = userdata.get(n)
        except Exception as exc:          # SecretNotFoundError, NotebookAccessError, or not in the kernel
            status[n] = f"absent ({type(exc).__name__})"
            continue
        if value:
            values[n], status[n] = value, "loaded"
        else:
            status[n] = "absent (empty)"
    return values, status


def council_env(names: tuple[str, ...] = COUNCIL_SECRET_NAMES,
                base: dict[str, str] | None = None) -> tuple[dict[str, str], dict[str, str]]:
    """The environment for a ``python -m council`` child started from the notebook: ``base`` (default
    ``os.environ``) plus the named Colab secrets, read here in the kernel, where ``google.colab.userdata`` answers.
    COUNCIL_SPEC section 1 reads the key from ``userdata`` with ``os.environ`` as the fallback, so a Colab secret
    replaces a value ``base`` already holds, and ``base`` keeps a name only where the secret is absent. Returns
    (env, status); ``os.environ`` itself is not changed."""
    env = dict(os.environ if base is None else base)
    values, status = read_colab_secrets(tuple(names))
    out: dict[str, str] = {}
    for n in names:
        if n in values:
            out[n] = "loaded" if not env.get(n) else (
                "loaded (the environment held a different value; the Colab secret wins)" if env[n] != values[n]
                else "loaded")
            env[n] = values[n]
        else:
            out[n] = "already set (os.environ fallback)" if env.get(n) else status.get(n, "absent")
    return env, out


def tool_status(env: dict[str, str] | None = None) -> dict[str, Any]:
    """What this machine offers. ``env``: the environment the council will run with (default ``os.environ``);
    in the notebook, ``COUNCIL_ENV``. Only names and states are reported, never a secret's value."""
    from . import envguard
    from .duckdb_sandbox import DuckDBSandbox
    from .providers import AnthropicSynthesizer, CodexBackend, ColabAIBackend, provider_lock_dir, resolve_anthropic_key

    env = dict(os.environ) if env is None else env
    colab_ok, colab_why = ColabAIBackend().available(env)     # as the council process will see it
    synth = AnthropicSynthesizer(api_key=resolve_anthropic_key(env)[0])
    synth_ok, synth_why = synth.available()
    _, key_source = resolve_anthropic_key(env)
    codex_path = shutil.which("codex")
    try:
        auth = CodexBackend(auth=env.get("COUNCIL_CODEX_AUTH") or "auto").auth_mode(env)
    except ValueError as exc:
        auth = f"invalid ({exc})"
    hint = " (sign in with `codex login --device-auth`, or set CODEX_API_KEY)" if auth == "none" else ""
    return {
        "google.colab.ai": "available" if colab_ok else colab_why,
        "agy": shutil.which("agy") or "not on PATH",
        "codex": f"{codex_path} | auth {auth}{hint}" if codex_path else "not on PATH",
        "provider locks": str(provider_lock_dir(env)),
        "anthropic": f"ready (key from {key_source})" if synth_ok else synth_why,
        "gpg": shutil.which("gpg") or "not on PATH (Fernet vault still works)",
        "flock": shutil.which("flock") or "not on PATH (fcntl locks still work)",
        "sandbox jail": DuckDBSandbox.jail_status(),
        "process guard": envguard.describe(envguard.STATUS),
        "child launcher": _child_confinement(),
    }


def _child_confinement() -> str:
    """How the baseline suite and the reviewer CLIs would start here: the launcher, run once on this Python."""
    from .jail import describe_child
    from .proc import confined, run_group

    try:
        with confined([sys.executable, "-I", "-S", "-c", "pass"], landlock="any", no_new_privs=True) as (cmd, st):
            run_group(cmd, timeout=30)
            return describe_child(st())
    except (OSError, subprocess.SubprocessError) as exc:
        return f"launcher failed: {exc}"


def install_codex_cli() -> str:
    """``npm install -g @openai/codex``; then ``codex login`` (ChatGPT Plus OAuth, stored in ~/.codex)."""
    npm = shutil.which("npm")
    if not npm:
        return "npm not found: install Node.js first"
    proc = subprocess.run([npm, "install", "-g", CODEX_NPM_PACKAGE], capture_output=True, text=True, check=False)
    return "installed" if proc.returncode == 0 else f"npm failed: {proc.stderr.strip()[-300:]}"


def mount_drive(mountpoint: Path | str = DRIVE_MOUNT) -> Path:
    """Mount Google Drive (Colab only). Returns the mount point."""
    from google.colab import drive  # type: ignore[import-not-found]

    drive.mount(str(mountpoint))
    return Path(mountpoint)


def bootstrap(*, install_missing: bool = True, load_secrets: bool = True, install_codex: bool = False,
              quiet: bool = False) -> dict[str, Any]:
    colab = in_colab()
    missing = missing_requirements()
    installed = None
    if missing and install_missing:
        installed = pip_install(missing) == 0
        importlib.invalidate_caches()
        missing = missing_requirements()
    # which secrets exist, and what the council would do with them; nothing is exported or returned
    env, secrets_status = council_env() if load_secrets else (dict(os.environ), {})
    codex = install_codex_cli() if install_codex else None
    status = {"in_colab": colab, "python": sys.version.split()[0], "missing_requirements": missing,
              "pip_install_ok": installed, "secrets": secrets_status, "codex_install": codex,
              "tools": tool_status(env)}
    del env
    if not quiet:
        print(f"council bootstrap | Colab: {'yes' if colab else 'no'} | Python {status['python']}")
        print(f"  requirements: {'all present' if not missing else 'MISSING ' + ', '.join(missing)}")
        for name, st in secrets_status.items():
            print(f"  secret {name:<18} {st}" + (" (passed to the council process only: council_env())"
                                                  if st.startswith("loaded") else ""))
        if codex:
            print(f"  codex CLI install: {codex}")
        for tool, st in status["tools"].items():
            print(f"  {tool:<16} {st}")
        alpha = ("google.colab.ai" if status["tools"]["google.colab.ai"] == "available"
                 else "agy -p" if shutil.which("agy") else "UNAVAILABLE")
        print(f"  Reviewer_Alpha: {alpha} | Reviewer_Beta: codex exec "
              f"({'on PATH' if shutil.which('codex') else 'NOT on PATH'})")
    return status


# =========================================================================== OAuth vault: policy


class VaultError(RuntimeError):
    pass


class VaultRefused(VaultError):
    """Packing would include refused files (keys, dotenv files, trading credentials, links)."""

    def __init__(self, refused: list[str]):
        super().__init__("refusing to archive: " + "; ".join(refused[:20])
                         + (f" (+{len(refused) - 20} more)" if len(refused) > 20 else "")
                         + ". Remove them, or pass skip_refused=True to leave them out.")
        self.refused = refused


# File names: Stage 0's credential-file rule (dotenv files, credential stores, SSH identities, key containers, and
# backup copies of any of them: stage0_gates.secret_filename), plus SSH public keys, which have no place here.
_PUBLIC_KEY_NAME = re.compile(r"(?i)(^|/)id_(rsa|dsa|ecdsa|ed25519)(_sk)?\.pub$")
# Paths: a component naming a trading venue or wallet refuses everything under it (.codex/kalshi/config.toml), and a
# trading word followed anywhere later in the path by a credential word refuses the file (.codex/trading/auth.json,
# .gemini/polymarket-creds.json).
_VENUE_COMPONENT = re.compile(r"(?i)kalshi|polymarket|(?<![a-z])clob(?![a-z])|wallet|metamask")
_TRADING_PATH = re.compile(
    r"(?is)(kalshi|polymarket|poly|pm[_\-]?us|clob|exchange|broker|trading|wallet).*"
    r"(key|secret|cred|token|auth|passphrase|mnemonic|seed)")
# Content that refuses a file. OAuth tokens never take the 0x + 64-hex shape of hex_secret_assignment, so wallet
# material under any name (WALLET_SECRET, MY_SEED, POLYMARKET_PRIVATE_KEY in an MCP env block) is caught.
_TRADING_CONTENT_PATTERNS = ("private_key_block", "kalshi_api_key_id", "kalshi_access_header", "exchange_account_id",
                             "evm_wallet_address", "evm_private_key", "hex_secret_assignment", "mnemonic_phrase",
                             "clob_credentials")
# Compressed data and archives cannot be content-scanned, so they are refused rather than packed unread.
_UNSCANNABLE_MAGIC = {b"\x1f\x8b": "gzip", b"PK\x03\x04": "zip", b"PK\x05\x06": "zip", b"PK\x07\x08": "zip",
                      b"BZh": "bzip2", b"\xfd7zXZ\x00": "xz", b"(\xb5/\xfd": "zstd", b"7z\xbc\xaf\x27\x1c": "7z",
                      b"Rar!\x1a\x07": "rar", b"\x04\x22\x4d\x18": "lz4", MAGIC: "council vault"}
SCAN_CHUNK = 4 * 1024 * 1024
SCAN_OVERLAP = 64 * 1024          # far longer than any pattern's match, so a secret across a chunk edge is still seen


def scan_texts(data: bytes) -> Iterator[str]:
    """The text views of ``data`` the content rules run on, chunk by chunk (SCAN_CHUNK bytes, each overlapping the
    previous one by SCAN_OVERLAP), so every byte of the file is read: UTF-8, BOM or not, with invalid bytes replaced
    (the decoder never swallows the ASCII after an invalid byte, so ASCII secrets inside a binary file are seen);
    and, when the chunk holds NUL bytes, the chunk without them, which turns UTF-16 and UTF-32 text in either byte
    order, BOM or not, into the ASCII it spells."""
    step = SCAN_CHUNK - SCAN_OVERLAP
    for start in range(0, max(len(data), 1), step):
        chunk = data[start: start + SCAN_CHUNK]
        yield chunk.decode("utf-8", errors="replace")
        if b"\x00" in chunk:
            yield chunk.replace(b"\x00", b"").decode("latin-1")
        if start + SCAN_CHUNK >= len(data):
            break


def content_refusal(data: bytes) -> str | None:
    """Why the bytes of a file must never enter the vault, or None."""
    for magic, kind in _UNSCANNABLE_MAGIC.items():
        if data.startswith(magic):
            return f"{kind} data cannot be scanned for credentials"
    from .stage0_gates import SECRET_PATTERNS

    patterns = [p for p in SECRET_PATTERNS if p.name in _TRADING_CONTENT_PATTERNS]
    for text in scan_texts(data):
        for pat in patterns:
            if pat.regex.search(text):
                return f"contains a trading credential ({pat.name})"
    return None


def refusal_reason(rel: str, data: bytes | None = None) -> str | None:
    """Why ``rel`` (posix, relative to home) must never enter the vault, or None. ``data``: the file's bytes, all
    of them scanned (files up to VAULT_FILE_MAX are packed)."""
    from .stage0_gates import secret_filename

    if secret_filename(rel) or _PUBLIC_KEY_NAME.search(rel):
        return "key / dotenv / credential-store filename"
    parts = PurePosixPath(rel).parts
    if any(_VENUE_COMPONENT.search(p) for p in parts) or _TRADING_PATH.search("/".join(parts[1:])):
        return "trading-credential path"
    if data is not None:
        return content_refusal(data)
    return None


@dataclass
class VaultPlan:
    home: Path
    files: list[tuple[Path, str]] = field(default_factory=list)   # (absolute path, arcname)
    dirs: list[str] = field(default_factory=list)
    refused: list[str] = field(default_factory=list)
    excluded: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    total_bytes: int = 0


def plan_vault(home: Path | str | None = None, *, dirs: tuple[str, ...] = VAULT_DIRS,
               exclude: tuple[str, ...] = DEFAULT_EXCLUDES) -> VaultPlan:
    """Walk ~/.codex and ~/.gemini without following links; classify every entry."""
    home = Path(home or Path.home()).expanduser()
    plan = VaultPlan(home)
    for top in dirs:
        root = home / top
        if not root.exists() and not root.is_symlink():
            plan.missing.append(top)
            continue
        if root.is_symlink() or not root.is_dir():
            plan.refused.append(f"{top}: top-level vault directory is a symlink or not a directory")
            continue
        plan.dirs.append(top)
        for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
            rel_dir = Path(dirpath).relative_to(home).as_posix()
            keep = []
            for d in sorted(dirnames):
                rel = f"{rel_dir}/{d}"
                if d in exclude:
                    plan.excluded.append(rel)
                elif (Path(dirpath) / d).is_symlink():
                    plan.refused.append(f"{rel}: symlink")
                elif why := refusal_reason(rel):
                    plan.refused.append(f"{rel}/: {why} (nothing under it is packed)")
                else:
                    keep.append(d)
                    plan.dirs.append(rel)
            dirnames[:] = keep
            for name in sorted(filenames):
                p = Path(dirpath) / name
                rel = f"{rel_dir}/{name}"
                if name in exclude:
                    plan.excluded.append(rel)
                    continue
                st = os.lstat(p)
                if stat.S_ISLNK(st.st_mode):
                    plan.refused.append(f"{rel}: symlink")
                    continue
                if not stat.S_ISREG(st.st_mode):
                    plan.refused.append(f"{rel}: not a regular file")
                    continue
                if st.st_size > VAULT_FILE_MAX:
                    plan.refused.append(f"{rel}: larger than {VAULT_FILE_MAX // (1024 * 1024)} MiB")
                    continue
                why = refusal_reason(rel, p.read_bytes())
                if why:
                    plan.refused.append(f"{rel}: {why}")
                    continue
                plan.files.append((p, rel))
                plan.total_bytes += st.st_size
    if plan.total_bytes > VAULT_TOTAL_MAX:
        plan.refused.append(_too_large(plan.total_bytes))
    return plan


def _too_large(total: int) -> str:
    return (f"vault would hold {total} bytes (> {VAULT_TOTAL_MAX}), more than unpacking accepts; skip_refused does "
            "not apply: leave bulky directories out with exclude=")


# =========================================================================== OAuth vault: crypto


def vault_passphrase(passphrase: str | None = None) -> str:
    value = passphrase or colab_secret(VAULT_PASSPHRASE_SECRET)
    if not value:
        raise VaultError(f"no vault passphrase: add {VAULT_PASSPHRASE_SECRET} to Colab secrets (or the environment)")
    if len(value) < VAULT_MIN_PASSPHRASE:
        raise VaultError(f"the vault passphrase must be at least {VAULT_MIN_PASSPHRASE} characters")
    return value


def _fernet(passphrase: str, salt: bytes, log2n: int = SCRYPT_LOG2_N, r: int = SCRYPT_R, p: int = SCRYPT_P):
    from cryptography.fernet import Fernet
    from cryptography.hazmat.primitives.kdf.scrypt import Scrypt

    key = Scrypt(salt=salt, length=32, n=2 ** log2n, r=r, p=p).derive(passphrase.encode("utf-8"))
    return Fernet(base64.urlsafe_b64encode(key))


def encrypt_fernet(data: bytes, passphrase: str) -> bytes:
    salt = os.urandom(16)
    token = _fernet(passphrase, salt).encrypt(data)
    return MAGIC + bytes([SCRYPT_LOG2_N, SCRYPT_R, SCRYPT_P]) + salt + token


def decrypt_fernet(blob: bytes, passphrase: str) -> bytes:
    from cryptography.fernet import InvalidToken

    if not blob.startswith(MAGIC) or len(blob) < len(MAGIC) + 19:
        raise VaultError("not a council Fernet vault")
    off = len(MAGIC)
    log2n, r, p = blob[off], blob[off + 1], blob[off + 2]
    # bounded, so a planted header cannot make scrypt take gigabytes of memory or minutes of CPU (pack writes 15, 8, 1)
    if not (10 <= log2n <= 20 and 1 <= r <= 16 and 1 <= p <= 4 and 128 * r * 2 ** log2n <= 256 * 1024 * 1024):
        raise VaultError("vault header carries implausible scrypt parameters")
    salt = blob[off + 3: off + 19]
    try:
        return _fernet(passphrase, salt, log2n, r, p).decrypt(blob[off + 19:])
    except InvalidToken:
        raise VaultError("cannot decrypt the vault: wrong passphrase or the file was modified") from None


def _gpg(args: list[str], passphrase: str, workdir: Path) -> list[str]:
    """Run gpg in a fresh, empty GNUPGHOME (no keys: only the passphrase can decrypt). Returns the keywords of its
    machine-readable status lines (``--status-fd 1``; the output always goes to a file with ``-o``)."""
    gpg = shutil.which("gpg")
    if not gpg:
        raise VaultError("gpg not found on PATH")
    home = workdir / "gnupg"
    home.mkdir(mode=0o700, exist_ok=True)
    env = dict(os.environ, GNUPGHOME=str(home))
    proc = subprocess.run([gpg, "--batch", "--yes", "--quiet", "--no-tty", "--pinentry-mode", "loopback",
                           "--status-fd", "1", "--passphrase-fd", "0", *args],
                          input=(passphrase + "\n").encode("utf-8"), capture_output=True, env=env, timeout=300,
                          check=False)
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip().splitlines()
        raise VaultError("gpg failed: " + (err[-1] if err else f"exit {proc.returncode}"))
    return [ln.split()[1] for ln in proc.stdout.decode("utf-8", errors="replace").splitlines()
            if ln.startswith("[GNUPG:] ") and len(ln.split()) > 1]


def check_gpg_decryption(status: list[str]) -> None:
    """A gpg vault counts only if gpg decrypted it with the passphrase AND verified its integrity: ``gpg --decrypt``
    also exits 0 on an unencrypted literal-data packet (``gpg --store``), which anyone who can write the vault file
    could plant. Required: DECRYPTION_OKAY and GOODMDC (gpg reports GOODMDC for AEAD packets too), one PLAINTEXT,
    inside the decryption, and no BADMDC / DECRYPTION_FAILED."""
    if "BEGIN_DECRYPTION" not in status or "DECRYPTION_OKAY" not in status:
        raise VaultError("not an encrypted gpg vault: gpg decrypted nothing (a plaintext packet is refused)")
    if "GOODMDC" not in status or {"BADMDC", "DECRYPTION_FAILED"} & set(status):
        raise VaultError("the gpg vault has no valid integrity protection (MDC/AEAD): refused")
    if status.count("PLAINTEXT") != 1 or status.index("PLAINTEXT") < status.index("BEGIN_DECRYPTION"):
        raise VaultError("the gpg vault holds data outside its encrypted packet: refused")


def encrypt_gpg(data: bytes, passphrase: str) -> bytes:
    with tempfile.TemporaryDirectory(prefix="council-vault-") as tmp:
        work = Path(tmp)
        src, dst = work / "vault.tar.gz", work / "vault.gpg"
        src.write_bytes(data)
        os.chmod(src, 0o600)
        _gpg(["--symmetric", "--cipher-algo", "AES256", "--s2k-mode", "3", "--s2k-digest-algo", "SHA512",
              "--s2k-count", "65011712", "--compress-algo", "none", "-o", str(dst), str(src)], passphrase, work)
        return dst.read_bytes()


def decrypt_gpg(blob: bytes, passphrase: str) -> bytes:
    with tempfile.TemporaryDirectory(prefix="council-vault-") as tmp:
        work = Path(tmp)
        src, dst = work / "vault.gpg", work / "vault.tar.gz"
        src.write_bytes(blob)
        check_gpg_decryption(_gpg(["--decrypt", "-o", str(dst), str(src)], passphrase, work))
        return dst.read_bytes()


def _require_drive(path: Path) -> None:
    """COUNCIL_SPEC section 1 keeps the vault on mounted Google Drive. A path under the mount point while Drive is
    not mounted there is the VM's own disk, which a runtime reset wipes: refuse it, for packing and for reading."""
    mount = Path(DRIVE_MOUNT)
    if os.path.ismount(mount):
        return
    mounts = {mount, Path(os.path.realpath(mount))}
    # as written and with every symlink resolved (an alias such as /mydrive -> /content/drive/MyDrive); POSIX keeps
    # a leading '//', which names the same place as '/'
    for text in (os.path.abspath(path), os.path.realpath(path)):
        p = Path("/" + text.lstrip("/"))
        if any(p == m or m in p.parents for m in mounts):
            raise VaultError(f"Google Drive is not mounted at {mount}, so {path} would be on the VM's local disk, "
                             f"which does not outlive the runtime: run mount_drive() first, or pass a path outside "
                             f"{mount}")


def _atomic_write(dest: Path, data: bytes) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f".{dest.name}.{os.getpid()}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.chmod(tmp, 0o600)
        os.replace(tmp, dest)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


# =========================================================================== OAuth vault: pack / unpack


def _tar_bytes(plan: VaultPlan) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz", format=tarfile.PAX_FORMAT) as tar:
        for rel in plan.dirs:
            info = tarfile.TarInfo(rel)
            info.type, info.mode, info.mtime = tarfile.DIRTYPE, 0o700, int(time.time())
            tar.addfile(info)
        for path, rel in plan.files:
            data = path.read_bytes()
            info = tarfile.TarInfo(rel)
            info.size, info.mode, info.mtime = len(data), 0o600, int(os.lstat(path).st_mtime)
            tar.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def pack_oauth_vault(dest: Path | str = DEFAULT_VAULT_PATH, *, home: Path | str | None = None,
                     passphrase: str | None = None, method: str = "fernet", skip_refused: bool = False,
                     dirs: tuple[str, ...] = VAULT_DIRS, exclude: tuple[str, ...] = DEFAULT_EXCLUDES) -> dict:
    """Encrypt ~/.codex and ~/.gemini to ``dest``. Raises VaultRefused if a refused file is present (with
    ``skip_refused``, refused files are left out, but a vault over VAULT_TOTAL_MAX is still refused), and VaultError
    if ``dest`` is under /content/drive (as written or through a symlink) while Google Drive is not mounted there,
    if the archive fails the checks unpacking applies, or if ``dest`` cannot be written. The old vault is replaced
    only by one that passed."""
    if method not in ("fernet", "gpg"):
        raise VaultError("method must be fernet or gpg")
    dest = Path(dest).expanduser()
    _require_drive(dest)
    plan = plan_vault(home, dirs=dirs, exclude=exclude)
    if plan.total_bytes > VAULT_TOTAL_MAX:        # never skippable: unpacking would refuse the whole vault
        raise VaultRefused([_too_large(plan.total_bytes)])
    if plan.refused and not skip_refused:
        raise VaultRefused(plan.refused)
    if not plan.files:
        raise VaultError("nothing to pack: no files under " + ", ".join(f"~/{d}" for d in dirs))
    pw = vault_passphrase(passphrase)
    tar = _tar_bytes(plan)
    _tar_entries(tar, dirs)       # the checks unpacking applies: a vault it would refuse never replaces a good one
    blob = encrypt_fernet(tar, pw) if method == "fernet" else encrypt_gpg(tar, pw)
    try:
        _atomic_write(dest, blob)
    except OSError as exc:
        raise VaultError(f"cannot write the vault to {dest}: {exc.strerror or exc}") from None
    return {"dest": str(dest), "method": method, "files": len(plan.files), "bytes": plan.total_bytes,
            "encrypted_bytes": len(blob), "refused_left_out": plan.refused, "excluded": plan.excluded,
            "missing": plan.missing}


VAULT_METHODS = ("fernet", "gpg")


def _decrypt(blob: bytes, pw: str, method: str) -> bytes:
    """Only the method the vault was packed with is tried: a Fernet vault (the default) is never handed to gpg, so a
    file without the council header cannot reach gpg's parser unless you asked for gpg."""
    if method == "fernet":
        if not blob.startswith(MAGIC):
            raise VaultError("not a council Fernet vault (no PMCOUNCIL-VAULT header); a vault packed with "
                             "method='gpg' is opened with method='gpg' (CLI: --method gpg)")
        return decrypt_fernet(blob, pw)
    if method == "gpg":
        if blob.startswith(MAGIC):
            raise VaultError("this is a Fernet vault: open it with method='fernet'")
        return decrypt_gpg(blob, pw)
    raise VaultError(f"method must be one of {', '.join(VAULT_METHODS)}")


def _member_parts(m: tarfile.TarInfo, dirs: tuple[str, ...]) -> tuple[str, ...]:
    name = m.name
    parts = PurePosixPath(name).parts
    if name.startswith("/") or ".." in parts or not parts or parts[0] not in dirs:
        raise VaultError(f"vault member outside {'/'.join(dirs)}: {name!r}")
    if not (m.isreg() or m.isdir()):
        raise VaultError(f"vault member is not a regular file or directory: {name!r}")
    return parts


def _vault_entries(src: Path | str, passphrase: str | None, method: str,
                   dirs: tuple[str, ...]) -> list[tuple[tuple[str, ...], tarfile.TarInfo, bytes | None]]:
    """Decrypt a vault and check every member before anything is written: names (inside ~/.codex or ~/.gemini, no
    links or devices, no duplicates), sizes (checked as the archive is read), and the packing refusal rules on each
    member's path AND content, so a vault cannot restore what pack_oauth_vault would have refused."""
    src = Path(src).expanduser()
    _require_drive(src)
    if not src.is_file():
        raise VaultError(f"no vault at {src}")
    return _tar_entries(_decrypt(src.read_bytes(), vault_passphrase(passphrase), method), dirs)


def _tar_entries(data: bytes, dirs: tuple[str, ...]) -> list[tuple[tuple[str, ...], tarfile.TarInfo, bytes | None]]:
    """The members of a vault's (decrypted) archive, each checked; raises VaultError on the first that fails."""
    entries: list[tuple[tuple[str, ...], tarfile.TarInfo, bytes | None]] = []
    seen: set[tuple[str, ...]] = set()
    total = 0
    try:
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
            for m in tar:
                parts = _member_parts(m, dirs)
                if parts in seen:
                    raise VaultError(f"vault member appears twice: {m.name!r}")
                seen.add(parts)
                rel = "/".join(parts)
                payload = None
                if m.isreg():
                    if m.size > VAULT_FILE_MAX:
                        raise VaultError(f"vault member too large: {m.name!r}")
                    total += m.size
                    if total > VAULT_TOTAL_MAX:
                        raise VaultError("vault content too large")
                    fh = tar.extractfile(m)
                    payload = fh.read() if fh is not None else b""
                    if len(payload) != m.size:
                        raise VaultError(f"vault member is truncated: {m.name!r}")
                why = refusal_reason(rel, payload)
                if why:
                    raise VaultError(f"vault member refused ({why}): {m.name!r}")
                entries.append((parts, m, payload))
    except (tarfile.TarError, EOFError, OSError) as exc:
        raise VaultError(f"the vault's archive is damaged: {exc}") from None
    return entries


def inspect_oauth_vault(src: Path | str = DEFAULT_VAULT_PATH, *, passphrase: str | None = None,
                        method: str = "fernet", dirs: tuple[str, ...] = VAULT_DIRS) -> list[dict]:
    """List what a vault would restore (names, types, sizes), after the same checks as unpacking."""
    return [{"name": "/".join(parts), "type": "dir" if m.isdir() else "file", "size": m.size}
            for parts, m, _ in _vault_entries(src, passphrase, method, dirs)]


_O_CLOEXEC = getattr(os, "O_CLOEXEC", 0)


def _open_dir(name: str, dir_fd: int, *, create: bool) -> int:
    """Open directory ``name`` relative to ``dir_fd`` without following a symlink (O_NOFOLLOW): a planted link at
    any level cannot redirect a restore, a mkdir or a chmod outside the vault directories."""
    if create:
        try:
            os.mkdir(name, 0o700, dir_fd=dir_fd)
        except FileExistsError:
            pass
    try:
        return os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | _O_CLOEXEC, dir_fd=dir_fd)
    except OSError as exc:
        raise VaultError(f"refusing to restore through {name!r}: it is a symlink or not a directory "
                         f"({exc.strerror})") from None


def _restore(home_fd: int, parts: tuple[str, ...], payload: bytes | None, overwrite: bool) -> bool:
    """Create the directories of ``parts`` (0700) and, for a file, write it 0600; every step is relative to an
    already-open directory and refuses symlinks. Returns False when an existing file was kept."""
    opened: list[int] = []
    try:
        fd = home_fd
        for comp in parts if payload is None else parts[:-1]:
            fd = _open_dir(comp, fd, create=True)
            opened.append(fd)
        if payload is None:                                   # a directory member
            os.fchmod(fd, 0o700)
            return True
        name = parts[-1]
        try:
            st = os.stat(name, dir_fd=fd, follow_symlinks=False)
        except FileNotFoundError:
            st = None
        if st is not None:
            if stat.S_ISLNK(st.st_mode):
                raise VaultError(f"refusing to overwrite a symlink: {'/'.join(parts)}")
            if not stat.S_ISREG(st.st_mode):
                raise VaultError(f"refusing to replace a non-file: {'/'.join(parts)}")
            if not overwrite:
                return False
            if st.st_nlink > 1:
                raise VaultError(f"refusing to overwrite a hard-linked file: {'/'.join(parts)}")
        ffd = os.open(name, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW | _O_CLOEXEC, 0o600, dir_fd=fd)
        with os.fdopen(ffd, "wb") as out:
            os.fchmod(out.fileno(), 0o600)
            out.write(payload)
        return True
    finally:
        for f in reversed(opened):
            os.close(f)


def _preflight(home: Path, entries: list[tuple[tuple[str, ...], tarfile.TarInfo, bytes | None]],
               overwrite: bool) -> None:
    """Refuse, before the first write, a target tree that holds a symlink, a non-directory or (when overwriting) a
    hard-linked file where the vault would restore. The writes themselves refuse symlinks again (O_NOFOLLOW), so
    a link planted between this check and the write is refused too."""
    for parts, _m, payload in entries:
        dir_parts = parts if payload is None else parts[:-1]
        path = home
        for comp in dir_parts:
            path = path / comp
            try:
                st = os.lstat(path)
            except FileNotFoundError:
                break
            if not stat.S_ISDIR(st.st_mode):
                raise VaultError(f"refusing to restore through {path}: it is a symlink or not a directory")
        else:
            if payload is not None:
                try:
                    st = os.lstat(home.joinpath(*parts))
                except FileNotFoundError:
                    continue
                if stat.S_ISLNK(st.st_mode):
                    raise VaultError(f"refusing to overwrite a symlink: {home.joinpath(*parts)}")
                if not stat.S_ISREG(st.st_mode):
                    raise VaultError(f"refusing to replace a non-file: {home.joinpath(*parts)}")
                if overwrite and st.st_nlink > 1:
                    raise VaultError(f"refusing to overwrite a hard-linked file: {home.joinpath(*parts)}")


def unpack_oauth_vault(src: Path | str = DEFAULT_VAULT_PATH, *, home: Path | str | None = None,
                       passphrase: str | None = None, overwrite: bool = False, method: str = "fernet",
                       dirs: tuple[str, ...] = VAULT_DIRS) -> dict:
    """Decrypt and restore under ``home``: files 0600, directories 0700, nothing outside ~/.codex, ~/.gemini, no
    symlink followed at any level. Every member is checked before the first one is written."""
    entries = _vault_entries(src, passphrase, method, dirs)
    home = Path(home or Path.home()).expanduser()
    _preflight(home, entries, overwrite)
    home.mkdir(mode=0o700, parents=True, exist_ok=True)
    restored, kept = [], []
    home_fd = os.open(home, os.O_RDONLY | os.O_DIRECTORY | _O_CLOEXEC)
    try:
        for top in sorted({parts[0] for parts, _, _ in entries}):
            os.close(_open_dir(top, home_fd, create=True))
        for parts, _m, payload in entries:
            done = _restore(home_fd, parts, payload, overwrite)
            if payload is not None:
                (restored if done else kept).append("/".join(parts))
    finally:
        os.close(home_fd)
    return {"src": str(Path(src).expanduser()), "home": str(home), "restored": restored, "kept_existing": kept}


def vault_cli(args: argparse.Namespace) -> int:
    try:
        if args.vault_cmd == "pack":
            rep = pack_oauth_vault(args.dest or DEFAULT_VAULT_PATH, method=args.method, skip_refused=args.skip_refused)
            print(f"packed {rep['files']} file(s), {rep['bytes']} bytes -> {rep['dest']} ({rep['method']}, "
                  f"{rep['encrypted_bytes']} bytes encrypted)")
            for r in rep["refused_left_out"]:
                print(f"  left out (refused): {r}")
            for r in rep["excluded"]:
                print(f"  left out (default exclude, not OAuth state): {r}")
            return 0
        if args.vault_cmd == "unpack":
            rep = unpack_oauth_vault(args.src or DEFAULT_VAULT_PATH, home=args.home, overwrite=args.overwrite,
                                     method=args.method)
            print(f"restored {len(rep['restored'])} file(s) under {rep['home']}"
                  + (f"; kept {len(rep['kept_existing'])} existing (use --overwrite)" if rep["kept_existing"] else ""))
            return 0
        if args.vault_cmd == "inspect":
            for m in inspect_oauth_vault(args.src or DEFAULT_VAULT_PATH, method=args.method):
                print(f"  {m['type']:<4} {m['size']:>9}  {m['name']}")
            return 0
    except VaultError as exc:
        print(f"vault: {exc}", file=sys.stderr)
        return 1
    return 64


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m council.colab_bootstrap")
    ap.add_argument("--no-install", action="store_true", help="only report missing requirements")
    ap.add_argument("--install-codex", action="store_true", help=f"npm install -g {CODEX_NPM_PACKAGE}")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    st = bootstrap(install_missing=not args.no_install, install_codex=args.install_codex, quiet=args.json)
    if args.json:
        print(json.dumps(st, indent=1, default=str))
    return 0 if not st["missing_requirements"] else 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
