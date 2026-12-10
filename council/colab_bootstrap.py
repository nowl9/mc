"""Colab bootstrap: dependencies, secrets, and reviewer tooling in one call.

In a notebook cell::

    from council.colab_bootstrap import bootstrap
    status = bootstrap()                 # install missing deps, load Colab secrets, report tools

or from a shell: ``python -m council.colab_bootstrap [--install-codex]``.

Secrets are read from Colab's secret store (the key icon in the left sidebar) with
``google.colab.userdata.get`` and exported to the process environment. Their values are never
printed or returned: only whether each one is present.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import importlib.metadata as md
import os
import re
import shutil
import subprocess
import sys
from typing import Any

# import name -> pip requirement (minimum versions the council was tested against)
REQUIREMENTS: dict[str, str] = {
    "duckdb": "duckdb>=2.0",
    "pydantic": "pydantic>=2.7",
    "jsonschema": "jsonschema>=4.21",
    "numpy": "numpy>=1.26",
    "anthropic": "anthropic>=2.19",
    "pytest": "pytest>=8.0",
}
SECRET_NAMES = ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "CODEX_API_KEY")
CODEX_NPM_PACKAGE = "@openai/codex"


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


def load_colab_secrets(names: tuple[str, ...] = SECRET_NAMES, *, overwrite: bool = False) -> dict[str, str]:
    """Export Colab secrets to os.environ. Returns name -> 'loaded' | 'already set' | 'absent' | reason."""
    status: dict[str, str] = {}
    try:
        from google.colab import userdata  # type: ignore[import-not-found]
    except Exception:
        return {n: ("already set" if os.environ.get(n) else "absent (not in Colab)") for n in names}
    for n in names:
        if os.environ.get(n) and not overwrite:
            status[n] = "already set"
            continue
        try:
            value = userdata.get(n)
        except Exception as exc:  # SecretNotFoundError, NotebookAccessError, TimeoutException
            status[n] = f"absent ({type(exc).__name__})"
            continue
        if value:
            os.environ[n] = value
            status[n] = "loaded"
        else:
            status[n] = "absent (empty)"
    return status


def tool_status() -> dict[str, Any]:
    from .providers import AnthropicBackend, ColabAIBackend

    colab_ai_ok, colab_ai_why = ColabAIBackend().available()
    anthropic_ok, anthropic_why = AnthropicBackend().available()
    return {
        "google.colab.ai": "available" if colab_ai_ok else colab_ai_why,
        "agy": shutil.which("agy") or "not on PATH",
        "codex": shutil.which("codex") or "not on PATH",
        "anthropic": "ready" if anthropic_ok else anthropic_why,
        "flock": shutil.which("flock") or "not on PATH (fcntl locks still work)",
        "sha256sum": shutil.which("sha256sum") or "not on PATH (Python hashing still works)",
    }


def install_codex_cli() -> str:
    """``npm install -g @openai/codex``. Needs Node.js; `codex exec` then needs CODEX_API_KEY or OPENAI_API_KEY
    (the backend copies the latter into the former) or a `codex login`."""
    npm = shutil.which("npm")
    if not npm:
        return "npm not found: install Node.js first"
    proc = subprocess.run([npm, "install", "-g", CODEX_NPM_PACKAGE], capture_output=True, text=True, check=False)
    return "installed" if proc.returncode == 0 else f"npm failed: {proc.stderr.strip()[-300:]}"


def bootstrap(*, install_missing: bool = True, load_secrets: bool = True, install_codex: bool = False,
              quiet: bool = False) -> dict[str, Any]:
    colab = in_colab()
    missing = missing_requirements()
    installed = None
    if missing and install_missing:
        installed = pip_install(missing) == 0
        importlib.invalidate_caches()
        missing = missing_requirements()
    secrets = load_colab_secrets() if load_secrets else {}
    codex = install_codex_cli() if install_codex else None
    status = {"in_colab": colab, "python": sys.version.split()[0], "missing_requirements": missing,
              "pip_install_ok": installed, "secrets": secrets, "codex_install": codex, "tools": tool_status()}
    if not quiet:
        print(f"council bootstrap | Colab: {'yes' if colab else 'no'} | Python {status['python']}")
        print(f"  requirements: {'all present' if not missing else 'MISSING ' + ', '.join(missing)}")
        for name, st in secrets.items():
            print(f"  secret {name:<18} {st}")
        if codex:
            print(f"  codex CLI install: {codex}")
        for tool, st in status["tools"].items():
            print(f"  {tool:<16} {st}")
        print("  Reviewer_Alpha: " + ("google.colab.ai" if status["tools"]["google.colab.ai"] == "available"
                                      else "agy -p" if shutil.which("agy") else "UNAVAILABLE (use --dry-run)"))
    return status


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m council.colab_bootstrap")
    ap.add_argument("--no-install", action="store_true", help="only report missing requirements")
    ap.add_argument("--install-codex", action="store_true", help=f"npm install -g {CODEX_NPM_PACKAGE}")
    args = ap.parse_args(argv)
    st = bootstrap(install_missing=not args.no_install, install_codex=args.install_codex)
    return 0 if not st["missing_requirements"] else 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
