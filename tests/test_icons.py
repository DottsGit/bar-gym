"""Tests for BAR in-game tactical icon extraction and LiveViewer icon serving."""
from __future__ import annotations

import json
import urllib.request

import pytest

from bar_gym.icons import BarIconArchive, discover_game_data
from bar_gym.viewer import LiveViewer


def test_bar_icon_archive_handles_missing_dir(tmp_path):
    arc = BarIconArchive(game_data=tmp_path)
    assert not arc.available
    icon, size, human = arc.unit_info('corak')
    assert icon is None
    assert size == 1.0
    assert human == 'corak'
    assert arc.get_png('icons/bot_t1_raid_0.7.png') is None


def test_bar_icon_archive_rejects_traversal(tmp_path):
    arc = BarIconArchive(game_data=tmp_path)
    assert arc.get_png('../secret.png') is None
    assert arc.get_png('gamedata/icontypes.lua') is None


def test_bar_icon_archive_loads_real_bar_icons():
    data_dir = discover_game_data()
    if data_dir is None:
        pytest.skip('Local BAR game data not installed')
    arc = BarIconArchive(game_data=data_dir)
    assert arc.available
    for uname, expected_human in (('armflea', 'Tick'), ('corak', 'Grunt'), ('cormex', 'Metal Extractor')):
        icon, size, human = arc.unit_info(uname)
        assert icon is not None and icon.startswith('icons/') and icon.endswith('.png')
        assert 0.3 <= size <= 4.0
        assert human == expected_human
        png = arc.get_png(icon)
        assert png is not None and png.startswith(b'\x89PNG\r\n\x1a\n')


def test_live_viewer_serves_real_bar_icon_and_enriched_defs():
    data_dir = discover_game_data()
    if data_dir is None:
        pytest.skip('Local BAR game data not installed')
    with LiveViewer(port=0, game_data=data_dir) as viewer:
        viewer.set_map(
            {
                'map': 'Red Comet Remake 1.8',
                'map_size': [6144, 4096],
                'defs': {
                    '1': {'name': 'armflea', 'can_move': True, 'has_weapon': True},
                    '2': {'name': 'corak', 'can_move': True, 'has_weapon': True},
                },
                'metal': [],
            }
        )
        with urllib.request.urlopen(f'{viewer.url}/api/map') as resp:
            mp = json.loads(resp.read().decode('utf-8'))
        assert mp['defs']['1']['human'] == 'Tick'
        assert mp['defs']['2']['human'] == 'Grunt'
        icon_path = mp['defs']['1']['icon']
        assert icon_path and icon_path.startswith('icons/')
        with urllib.request.urlopen(f'{viewer.url}/api/icon/{icon_path}') as resp:
            assert resp.headers.get('Content-Type') == 'image/png'
            body = resp.read()
            assert body.startswith(b'\x89PNG\r\n\x1a\n')
