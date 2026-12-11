#!/usr/bin/env python3
"""Make the LocalAI backend venv relocatable again after in-place pip/uv installs.

LocalAI unpacks the OCI backend to an arbitrary `/backends/<name>` path and its
`run.sh` expects a relocatable portable-Python venv:
  - `venv/bin/python3` -> `../../python/bin/python3` (relative symlink)
  - `venv/bin/python`  -> `python3`
  - `venv/pyvenv.cfg`  -> `home = ../python`
  - console-script shebangs -> `#!/usr/bin/env python3`

Installing packages with `uv pip install --python <abs>/venv/bin/python` rewrites
those back to absolute `/backend/venv/bin/python*` paths, which break once the
backend directory is moved. This script restores the relocatable layout.

Usage:
    relocate_venv.py --prepare  <backend_dir>   # point venv at ./python for builds
    relocate_venv.py --finalize <backend_dir>   # restore relocatable layout
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

SHEBANG_TEMPLATE = b"#!/usr/bin/env python3"


def _venv_dir(backend_dir: Path) -> Path:
    return backend_dir / "venv"


def _resolved(path: Path) -> Path:
    try:
        return path.resolve()
    except OSError:
        return path


def prepare(backend_dir: Path) -> None:
    """Point the venv at the packaged portable Python (absolute, for build-time use)."""
    venv = _venv_dir(backend_dir)
    portable = backend_dir / "python"
    bin_dir = venv / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)

    cfg = venv / "pyvenv.cfg"
    if cfg.exists():
        _set_pyvenv_home(cfg, str(portable))

    for name in ("python3", "python"):
        link = bin_dir / name
        if link.is_symlink() or link.exists():
            link.unlink()
    (bin_dir / "python3").symlink_to(portable / "bin" / "python3")
    (bin_dir / "python").symlink_to("python3")
    print(f"[relocate_venv] prepared {venv} -> {portable}")


def finalize(backend_dir: Path) -> None:
    """Restore the relocatable layout LocalAI expects after the backend is unpacked."""
    venv = _venv_dir(backend_dir)
    bin_dir = venv / "bin"
    if not bin_dir.is_dir():
        print(f"[relocate_venv] no venv/bin under {venv}; nothing to do")
        return

    cfg = venv / "pyvenv.cfg"
    if cfg.exists():
        _set_pyvenv_home(cfg, "../python")

    python_bin = bin_dir / "python"
    python3_bin = bin_dir / "python3"
    for link in (python3_bin, python_bin):
        if link.is_symlink() or link.exists():
            link.unlink()
    python3_bin.symlink_to("../../python/bin/python3")
    python_bin.symlink_to("python3")

    rewritten = _rewrite_shebangs(bin_dir, backend_dir)
    print(f"[relocate_venv] finalized {venv}: restored symlinks, pyvenv.cfg, {rewritten} shebang(s)")


def _set_pyvenv_home(cfg: Path, value: str) -> None:
    lines = cfg.read_text(encoding="utf-8").splitlines()
    out: list[str] = []
    replaced = False
    for line in lines:
        if line.startswith("home = ") or line.startswith("home="):
            out.append(f"home = {value}")
            replaced = True
        else:
            out.append(line)
    if not replaced:
        out.insert(0, f"home = {value}")
    cfg.write_text("\n".join(out) + "\n", encoding="utf-8")


def _rewrite_shebangs(bin_dir: Path, backend_dir: Path) -> int:
    prefixes = {
        f"#!{backend_dir}/venv/bin/python".encode(),
        b"#!/backend/venv/bin/python",
        b"#!/venv/bin/python",
    }
    count = 0
    for entry in sorted(bin_dir.iterdir()):
        if entry.is_symlink() or not entry.is_file():
            continue
        try:
            data = entry.read_bytes()
        except OSError:
            continue
        if not data.startswith(b"#!"):
            continue
        newline_at = data.find(b"\n")
        if newline_at == -1:
            continue
        shebang = data[:newline_at]
        if not any(shebang.startswith(prefix) for prefix in prefixes):
            continue
        entry.write_bytes(SHEBANG_TEMPLATE + data[newline_at:])
        count += 1
    return count


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare", action="store_true", help="point venv at ./python for build-time installs")
    mode.add_argument("--finalize", action="store_true", help="restore relocatable layout for deployment")
    parser.add_argument("backend_dir", type=Path)
    args = parser.parse_args(argv)

    backend_dir = args.backend_dir.resolve()
    if not backend_dir.is_dir():
        parser.error(f"backend_dir does not exist: {backend_dir}")

    if args.prepare:
        prepare(backend_dir)
    else:
        finalize(backend_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
