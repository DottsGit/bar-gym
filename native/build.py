"""Cross-platform builder for the BarGym native Recoil Skirmish AI plugin.

Produces:
  - Windows: <out_dir>/SkirmishAI.dll
  - Linux:   <out_dir>/libSkirmishAI.so
  - macOS:   <out_dir>/libSkirmishAI.dylib
"""
from __future__ import annotations

import argparse
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

NATIVE_DIR = Path(__file__).resolve().parent


def library_filename() -> str:
    sys_name = platform.system().lower()
    if sys_name == 'windows':
        return 'SkirmishAI.dll'
    if sys_name == 'darwin':
        return 'libSkirmishAI.dylib'
    return 'libSkirmishAI.so'


def _find_vcvars64() -> Path | None:
    candidates = []
    vswhere = Path(os.environ.get('ProgramFiles(x86)', r'C:\Program Files (x86)')) / 'Microsoft Visual Studio' / 'Installer' / 'vswhere.exe'
    if vswhere.is_file():
        try:
            inst = subprocess.check_output(
                [str(vswhere), '-latest', '-products', '*', '-requires', 'Microsoft.VisualStudio.Component.VC.Tools.x86.x64',
                 '-property', 'installationPath'],
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
            if inst:
                candidates.append(Path(inst) / 'VC' / 'Auxiliary' / 'Build' / 'vcvars64.bat')
        except Exception:
            pass
    for base in (r'C:\Program Files\Microsoft Visual Studio', r'C:\Program Files (x86)\Microsoft Visual Studio'):
        for year in ('2022', '2019'):
            for edition in ('BuildTools', 'Community', 'Professional', 'Enterprise'):
                candidates.append(Path(base) / year / edition / 'VC' / 'Auxiliary' / 'Build' / 'vcvars64.bat')
    return next((p for p in candidates if p.is_file()), None)


def build_native(out_dir: Path | None = None, build_type: str = 'Release', force: bool = False) -> Path:
    out_dir = Path(out_dir) if out_dir else (NATIVE_DIR / 'build')
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / library_filename()
    src = NATIVE_DIR / 'BarGymAI.cpp'
    if target.is_file() and not force and target.stat().st_mtime >= src.stat().st_mtime:
        return target

    inc = NATIVE_DIR / 'include'
    if platform.system().lower() == 'windows':
        vcvars = _find_vcvars64()
        if vcvars is not None:
            obj = out_dir / 'BarGymAI.obj'
            opt = '/O2 /DNDEBUG' if build_type.lower() == 'release' else '/Od /Zi'
            bat = out_dir / '_build_bargym.bat'
            bat.write_text(
                f'@echo off\r\n'
                f'call "{vcvars}" >nul || exit /b 1\r\n'
                f'cl /nologo /std:c++17 /EHsc /MT {opt} '
                f'/DBUILDING_AI /DBUILDING_SKIRMISH_AI '
                f'/I"{inc}" /Fo"{obj}" "{src}" '
                f'/LD /Fe:"{target}" /link ws2_32.lib\r\n',
                encoding='utf-8',
            )
            try:
                res = subprocess.run(['cmd.exe', '/c', str(bat)], cwd=str(out_dir), capture_output=True, text=True)
            finally:
                try:
                    bat.unlink()
                except OSError:
                    pass
            if res.returncode != 0:
                raise RuntimeError(f'MSVC build failed ({res.returncode}):\n{res.stdout}\n{res.stderr}')
            return target
        # Fallback: g++ / clang++ on Windows (MinGW / MSYS2)
        cxx = shutil.which('g++') or shutil.which('clang++')
        if cxx:
            opt = '-O2' if build_type.lower() == 'release' else '-O0 -g'
            subprocess.run(
                [cxx, '-std=c++17', opt, '-shared', '-DBUILDING_AI', '-DBUILDING_SKIRMISH_AI',
                 f'-I{inc}', str(src), '-o', str(target), '-lws2_32', '-static-libgcc', '-static-libstdc++'],
                check=True,
            )
            return target
        raise RuntimeError('No C++17 compiler found on Windows (install Visual Studio Build Tools or MinGW g++).')

    # Linux / macOS: prefer cmake if available, else direct g++ / clang++
    cxx = shutil.which('g++') or shutil.which('clang++') or shutil.which('c++')
    if not cxx:
        raise RuntimeError('No C++17 compiler (g++/clang++) found in PATH.')
    opt = '-O2' if build_type.lower() == 'release' else '-O0 -g'
    subprocess.run(
        [cxx, '-std=c++17', opt, '-fPIC', '-shared', '-DBUILDING_AI', '-DBUILDING_SKIRMISH_AI',
         f'-I{inc}', str(src), '-o', str(target)],
        check=True,
    )
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description='Build BarGym native Recoil SkirmishAI library')
    parser.add_argument('--out', type=Path, default=None, help='Output directory (default: native/build)')
    parser.add_argument('--build-type', default='Release', choices=('Release', 'Debug'))
    parser.add_argument('--force', action='store_true')
    args = parser.parse_args()
    out = build_native(out_dir=args.out, build_type=args.build_type, force=args.force)
    print(f'Built {out} ({out.stat().st_size:,} bytes)')


if __name__ == '__main__':
    main()
