"""Extract real Beyond All Reason tactical icons and English unit names directly from local BAR game data.

Reads BAR's standard Rapid VFS packages (``packages/*.sdp`` + ``pool/<xx>/<hash>.gz``) using only
Python's standard library (``gzip``, ``struct``, ``json``, ``re``) — zero extra dependencies and
zero redistributed game assets.
"""
from __future__ import annotations

import base64
import gzip
import json
import os
import re
import struct
from pathlib import Path
from typing import Iterable


_ICONTYPE_RE = re.compile(
    r'([A-Za-z0-9_]+)\s*=\s*\{[^}]*?bitmap\s*=\s*"([^"]+)"[^}]*?size\s*=\s*([0-9.]+)',
    re.S,
)


def _read_sdp_entries(sdp_path: Path) -> dict[str, tuple[str, str, int]]:
    """Parse a Rapid ``.sdp`` gzipped manifest -> ``{lower_path: (orig_path, md5_hex, size)}``."""
    raw = gzip.decompress(sdp_path.read_bytes())
    pos = 0
    n = len(raw)
    out: dict[str, tuple[str, str, int]] = {}
    while pos < n:
        nlen = raw[pos]
        pos += 1
        name = raw[pos : pos + nlen].decode('utf-8', errors='replace')
        pos += nlen
        md5 = raw[pos : pos + 16].hex()
        pos += 16
        _, size = struct.unpack('>II', raw[pos : pos + 8])
        pos += 8
        out[name.lower()] = (name, md5, size)
    return out


def discover_game_data(explicit: str | Path | None = None) -> Path | None:
    """Locate a local BAR ``data/`` directory containing ``packages/`` and ``pool/``."""
    if explicit is not None:
        p = Path(explicit)
        return p if ((p / 'packages').is_dir() and (p / 'pool').is_dir()) else None
    candidates: list[Path] = []
    for env_key in ('PB_EVAL_GAME_DATA', 'BAR_GAME_DATA', 'SPRING_DATADIR'):
        val = os.environ.get(env_key)
        if val:
            for part in val.split(os.pathsep):
                if part.strip():
                    candidates.append(Path(part.strip()))
    candidates.extend(
        [
            Path(r'G:/Games/Beyond-All-Reason/data'),
            Path(r'C:/Program Files/Beyond-All-Reason/data'),
            Path.home() / 'AppData' / 'Local' / 'Programs' / 'Beyond-All-Reason' / 'data',
            Path('/data/bar'),
        ]
    )
    for c in candidates:
        if (c / 'packages').is_dir() and (c / 'pool').is_dir():
            return c
    return None


class BarIconArchive:
    """Lazy loader for real BAR tactical radar icons (``icons/*.png``) and English unit names."""

    def __init__(self, game_data: str | Path | None = None) -> None:
        self.game_data = discover_game_data(game_data)
        self._entries: dict[str, tuple[str, str, int]] = {}
        self._icontypes: dict[str, tuple[str, float]] = {}
        self._human_names: dict[str, str] = {}
        self._png_cache: dict[str, bytes] = {}
        if self.game_data is not None:
            self._load_index(self.game_data)

    @property
    def available(self) -> bool:
        return bool(self._icontypes)

    def _read_pool_bytes(self, rel_path: str) -> bytes | None:
        if self.game_data is None:
            return None
        entry = self._entries.get(rel_path.lower())
        if entry is None:
            return None
        _, md5, _ = entry
        gz_path = self.game_data / 'pool' / md5[:2] / f'{md5[2:]}.gz'
        if not gz_path.is_file():
            return None
        return gzip.decompress(gz_path.read_bytes())

    def _load_index(self, data_dir: Path) -> None:
        pkgs = sorted((data_dir / 'packages').glob('*.sdp'), key=lambda p: p.stat().st_mtime, reverse=True)
        for pkg in pkgs:
            try:
                entries = _read_sdp_entries(pkg)
            except OSError:
                continue
            if 'gamedata/icontypes.lua' not in entries:
                continue
            self._entries = entries
            it_bytes = self._read_pool_bytes('gamedata/icontypes.lua')
            if it_bytes:
                txt = it_bytes.decode('utf-8', errors='replace')
                for m in _ICONTYPE_RE.finditer(txt):
                    self._icontypes[m.group(1).lower()] = (m.group(2), float(m.group(3)))
            en_bytes = self._read_pool_bytes('language/en/units.json')
            if en_bytes:
                try:
                    lang = json.loads(en_bytes.decode('utf-8', errors='replace'))
                    names = lang.get('units', {}).get('names', {})
                    if isinstance(names, dict):
                        self._human_names = {str(k).lower(): str(v) for k, v in names.items()}
                except ValueError:
                    pass
            break

    def unit_info(self, unit_name: str) -> tuple[str | None, float, str]:
        """Return ``(icon_relpath, relative_size, english_name)`` for a BAR internal unit name."""
        key = str(unit_name or '').strip().lower()
        human = self._human_names.get(key) or unit_name
        hit = self._icontypes.get(key)
        if hit is not None:
            return hit[0], hit[1], human
        # Handle scav / variant suffixes (e.g. corak_scav -> corak)
        if '_' in key:
            base = key.split('_', 1)[0]
            hit = self._icontypes.get(base)
            if hit is not None:
                return hit[0], hit[1], self._human_names.get(base) or human
        return None, 1.0, human

    def get_png(self, rel_path: str) -> bytes | None:
        """Load raw PNG bytes for an icon path like ``icons/bot_t1_flea.png``."""
        norm = str(rel_path).replace('\\', '/').lstrip('/').lower()
        if not norm.startswith('icons/') or '..' in norm or not norm.endswith('.png'):
            return None
        cached = self._png_cache.get(norm)
        if cached is not None:
            return cached
        raw = self._read_pool_bytes(norm)
        if raw is not None:
            self._png_cache[norm] = raw
        return raw

    def to_data_uris(self, unit_names: Iterable[str]) -> dict[str, str]:
        """Return ``{icon_relpath: 'data:image/png;base64,...'}`` for the given unit names."""
        out: dict[str, str] = {}
        for uname in unit_names:
            rel, _, _ = self.unit_info(uname)
            if not rel or rel in out:
                continue
            raw = self.get_png(rel)
            if raw:
                out[rel] = 'data:image/png;base64,' + base64.b64encode(raw).decode('ascii')
        return out
