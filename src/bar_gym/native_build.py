"""Locate, compile, and install the native BarGym Recoil SkirmishAI shared library."""
from __future__ import annotations

import argparse
import os
import platform
import shutil
import subprocess
from pathlib import Path


def library_filename() -> str:
    sys_name = platform.system().lower()
    if sys_name == 'windows':
        return 'SkirmishAI.dll'
    if sys_name == 'darwin':
        return 'libSkirmishAI.dylib'
    return 'libSkirmishAI.so'


def native_source_dir() -> Path:
    """Return the directory containing ``BarGymAI.cpp``, ``AIInfo.lua``, and vendored Recoil headers."""
    # Editable / source checkout layout: packages/bar-gym/src/bar_gym/native_build.py -> packages/bar-gym/native
    pkg_dir = Path(__file__).resolve().parent
    candidates = [
        pkg_dir.parents[1] / 'native',
        pkg_dir / '_native',
    ]
    for c in candidates:
        if (c / 'BarGymAI.cpp').is_file():
            return c
    raise FileNotFoundError(f'BarGym native sources not found (checked {candidates})')


def _find_vcvars64() -> Path | None:
    candidates: list[Path] = []
    vswhere = (
        Path(os.environ.get('ProgramFiles(x86)', r'C:\Program Files (x86)'))
        / 'Microsoft Visual Studio'
        / 'Installer'
        / 'vswhere.exe'
    )
    if vswhere.is_file():
        try:
            inst = subprocess.check_output(
                [
                    str(vswhere),
                    '-latest',
                    '-products',
                    '*',
                    '-requires',
                    'Microsoft.VisualStudio.Component.VC.Tools.x86.x64',
                    '-property',
                    'installationPath',
                ],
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


def build_native_ai(out_dir: str | Path | None = None, build_type: str = 'Release', force: bool = False) -> Path:
    """Compile ``BarGymAI.cpp`` into ``SkirmishAI.dll`` / ``libSkirmishAI.so`` if missing or outdated."""
    src_dir = native_source_dir()
    out_path = Path(out_dir) if out_dir else (src_dir / 'build')
    out_path.mkdir(parents=True, exist_ok=True)
    target = out_path / library_filename()
    src = src_dir / 'BarGymAI.cpp'
    if target.is_file() and not force and target.stat().st_mtime >= src.stat().st_mtime:
        return target

    inc = src_dir / 'include'
    if platform.system().lower() == 'windows':
        vcvars = _find_vcvars64()
        if vcvars is not None:
            obj = out_path / 'BarGymAI.obj'
            opt = '/O2 /DNDEBUG' if build_type.lower() == 'release' else '/Od /Zi'
            bat = out_path / '_build_bargym.bat'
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
                res = subprocess.run(['cmd.exe', '/c', str(bat)], cwd=str(out_path), capture_output=True, text=True)
            finally:
                try:
                    bat.unlink()
                except OSError:
                    pass
            if res.returncode != 0:
                raise RuntimeError(f'MSVC build failed ({res.returncode}):\n{res.stdout}\n{res.stderr}')
            return target
        cxx = shutil.which('g++') or shutil.which('clang++')
        if cxx:
            opt = '-O2' if build_type.lower() == 'release' else '-O0 -g'
            subprocess.run(
                [
                    cxx, '-std=c++17', opt, '-shared', '-DBUILDING_AI', '-DBUILDING_SKIRMISH_AI',
                    f'-I{inc}', str(src), '-o', str(target), '-lws2_32', '-static-libgcc', '-static-libstdc++',
                ],
                check=True,
            )
            return target
        raise RuntimeError('No C++17 compiler found on Windows (install Visual Studio Build Tools or MinGW g++).')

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


def locate_native_ai(library: str | Path | None = None, auto_build: bool = True) -> Path:
    """Find an existing BarGym SkirmishAI binary (env ``BAR_GYM_LIBRARY`` -> explicit -> built)."""
    if library:
        p = Path(library)
        if not p.is_file():
            raise FileNotFoundError(f'BarGym library not found at {p}')
        return p
    env_lib = os.environ.get('BAR_GYM_LIBRARY')
    if env_lib:
        p = Path(env_lib)
        if p.is_file():
            return p
    src_dir = native_source_dir()
    built = src_dir / 'build' / library_filename()
    if built.is_file():
        return built
    if auto_build:
        return build_native_ai()
    raise FileNotFoundError(f'BarGym SkirmishAI binary not found at {built}; run `bar-gym-build`')


def install_ai(write_dir: str | Path, library: str | Path | None = None, auto_build: bool = True) -> Path:
    """Install ``AI/Skirmish/BarGym/0.1/{SkirmishAI.*,AIInfo.lua,AIOptions.lua}`` into ``write_dir``."""
    src_dir = native_source_dir()
    lib = locate_native_ai(library=library, auto_build=auto_build)
    ai_dir = Path(write_dir) / 'AI' / 'Skirmish' / 'BarGym' / '0.1'
    ai_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(lib, ai_dir / lib.name)
    for lua_file in ('AIInfo.lua', 'AIOptions.lua'):
        shutil.copyfile(src_dir / lua_file, ai_dir / lua_file)
    return ai_dir


def main() -> None:
    parser = argparse.ArgumentParser(description='Compile the BarGym native Recoil SkirmishAI plugin')
    parser.add_argument('--out', type=Path, default=None, help='Output directory')
    parser.add_argument('--build-type', default='Release', choices=('Release', 'Debug'))
    parser.add_argument('--force', action='store_true')
    args = parser.parse_args()
    path = build_native_ai(out_dir=args.out, build_type=args.build_type, force=args.force)
    print(f'Built {path} ({path.stat().st_size:,} bytes)')


if __name__ == '__main__':
    main()
