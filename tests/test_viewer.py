"""Unit tests for bar_gym.viewer LiveViewer HTTP dashboard."""
import json
import urllib.request

from bar_gym.viewer import LiveViewer


def test_live_viewer_serves_html_map_state_and_controls():
    with LiveViewer(port=0, target_speed=0.0, episode_label='TestMatch') as viewer:
        viewer.set_map(
            {
                'map': 'Red Comet Remake 1.8',
                'map_size': [6144, 4096],
                'defs': {'1': {'name': 'corcom', 'isBuilding': False}, '2': {'name': 'cormex', 'isBuilding': True, 'extractsMetal': 1.0}},
                'metal': [[10, 10, 191.25], [10, 11, 191.25]],
                'elevation': {'w': 2, 'h': 2, 'min': 0, 'max': 100, 'data': [10, 20, 30, 40]},
            }
        )
        viewer.push(
            {
                'frame': 30,
                'units': [{'id': 10, 'def': 1, 'rel': 0, 'x': 500, 'z': 500, 'hp': 3700, 'maxhp': 3700, 'build': 1.0, 'cmd': 10, 'qlen': 1, 'p1': 700, 'p3': 700}],
                'resources': [1000, 1000, 0, 2.5, 0, 1000, 1000, 0, 25, 0],
                'wind': 7.5,
                'stats': {'dealt': 120, 'received': 30},
            },
            actions=[{'command': 10, 'units': [10], 'point': [700, 700]}],
        )

        with urllib.request.urlopen(viewer.url + '/', timeout=5) as r:
            html = r.read().decode('utf-8')
            assert 'bar-gym Live Tactical Viewer' in html

        with urllib.request.urlopen(viewer.url + '/api/map', timeout=5) as r:
            m = json.loads(r.read().decode('utf-8'))
            assert m['map'] == 'Red Comet Remake 1.8'
            assert len(m['spots']) == 1
            assert m['defs']['1']['role'] == 'commander'

        with urllib.request.urlopen(viewer.url + '/api/state', timeout=5) as r:
            s = json.loads(r.read().decode('utf-8'))
            assert s['frame'] == 30 and len(s['units']) == 1 and s['wind'] == 7.5

        req = urllib.request.Request(
            viewer.url + '/api/control',
            data=json.dumps({'paused': True, 'target_speed': 2.0}).encode('utf-8'),
            headers={'Content-Type': 'application/json'},
        )
        with urllib.request.urlopen(req, timeout=5) as r:
            assert json.loads(r.read().decode('utf-8'))['ok'] is True
