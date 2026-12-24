"""Compile the zero-dependency C++20 + OpenMP native core (.dll on Windows, .so on Linux/Colab).

Uses content-fingerprint caching (source + header + compiler + profile flags) and atomic swap.
"""

from __future__ import annotations

import hashlib
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def target_library_path(root: Path | None = None) -> Path:
    base = root or Path(__file__).resolve().parent
    ext = ".dll" if platform.system() == "Windows" else ".so"
    prefix = "" if platform.system() == "Windows" else "lib"
    return base / f"{prefix}nmd_native{ext}"


def _compiler_fingerprint(compiler: str) -> str:
    proc = subprocess.run([compiler, "--version"], capture_output=True, text=True, check=False)
    return (proc.stdout or proc.stderr or compiler).splitlines()[0].strip()


def _build_fingerprint(src: Path, hdr: Path, compiler: str, portable: bool) -> str:
    h = hashlib.sha256()
    h.update(src.read_bytes())
    h.update(hdr.read_bytes())
    h.update(_compiler_fingerprint(compiler).encode())
    h.update(f"{platform.system()}|{platform.machine()}|portable={portable}|v2".encode())
    return h.hexdigest()


def build_native(*, force: bool = False, portable: bool = False) -> Path:
    native_dir = Path(__file__).resolve().parent
    src = native_dir / "nmd_native.cpp"
    hdr = native_dir / "nmd_native.h"
    out = target_library_path(native_dir)
    fp_file = native_dir / ".nmd_native_build.sha256"

    compiler = shutil.which("g++") or shutil.which("clang++")
    if compiler is None:
        raise RuntimeError("No C++20 compiler (g++ or clang++) found on PATH.")

    fp = _build_fingerprint(src, hdr, compiler, portable)
    if out.exists() and not force and fp_file.exists() and fp_file.read_text(encoding="utf-8").strip() == fp:
        return out

    is_win = platform.system() == "Windows"
    base_flags = [compiler, "-O3", "-std=c++20", "-shared", "-ffp-contract=off"]
    arch_flags = [] if portable else ["-march=native"]
    pic_flags = [] if is_win else ["-fPIC"]
    win_static = [
        "-static-libgcc",
        "-static-libstdc++",
        "-Wl,-Bstatic",
        "-lstdc++",
        "-lpthread",
        "-Wl,-Bdynamic",
    ] if is_win else []

    candidates = [
        [*base_flags, "-fopenmp", *arch_flags, *pic_flags, *win_static],
        [*base_flags, "-fopenmp", *pic_flags, *win_static],
        [*base_flags, "-fopenmp", *pic_flags],
        [*base_flags, *pic_flags],  # Last-resort serial fallback without OpenMP
    ]

    # Compile to a temporary file in the same directory and swap atomically
    fd, tmp_name = tempfile.mkstemp(prefix=".nmd_tmp_", suffix=out.suffix, dir=str(native_dir))
    os.close(fd)
    tmp_path = Path(tmp_name)
    errors: list[str] = []
    try:
        for flags in candidates:
            cmd = [*flags, str(src), "-o", str(tmp_path)]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode == 0 and tmp_path.exists() and tmp_path.stat().st_size > 0:
                os.replace(tmp_path, out)
                fp_file.write_text(fp + "\n", encoding="utf-8")
                return out
            errors.append(f"CMD: {' '.join(cmd)}\nSTDERR: {proc.stderr.strip()}")
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)

    raise RuntimeError("Native C++ build failed across all flag profiles:\n" + "\n---\n".join(errors))


if __name__ == "__main__":
    force_flag = "--force" in sys.argv
    portable_flag = "--portable" in sys.argv
    built = build_native(force=force_flag, portable=portable_flag)
    print(f"Built native library: {built}")
