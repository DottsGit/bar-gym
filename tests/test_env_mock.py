"""Mock-engine integration tests verifying BarEnv Gymnasium API, order normalization, and VecEnv."""
import socket
import threading
from pathlib import Path
from unittest.mock import patch

from bar_gym.config import BarGymConfig, HeadlessSettings, render_start_script
from bar_gym.env import BarEnv, normalize_orders, parse_eliminated_teams
from bar_gym.protocol import recv_message, send_message
from bar_gym.vec_env import SyncBarVecEnv


def test_normalize_orders_livepolicy_and_native():
    actions = [
        {'command': -12, 'units': [101], 'point': [512.0, 768.0], 'options': 0, 'id': '1:1'},
        {'command': -25, 'units': [200], 'options': 128, 'repeat': 5, 'id': '1:2'},
        {'command': 115, 'units': [200], 'params': [1], 'options': 0, 'id': '1:3'},
        {'command': 20, 'units': [300, 301], 'target': 999, 'options': 32, 'id': '1:4'},
        {'command': -5, 'units': [101], 'point': [100.0, 200.0], 'insert': True, 'id': '1:5'},
        {'share': 1, 'share_kind': 'SHARE_METAL', 'units': [], 'metal': 100, 'energy': 0},
    ]
    orders, rules, quit_flag = normalize_orders(actions)
    assert not quit_flag
    assert rules == []
    assert len(orders) == 5
    assert orders[0]['mode'] == 'point' and orders[0]['params'] == [512.0, 0.0, 768.0]
    assert orders[1]['mode'] == 'none' and orders[1]['options'] == 128 and orders[1]['repeat'] == 5
    assert orders[2]['params'] == [1.0]
    assert orders[3]['mode'] == 'unit' and orders[3]['params'] == [999.0] and orders[3]['options'] == 32
    assert orders[4]['options'] == 1  # INSERT_AFTER


def test_headless_settings_and_start_script():
    hs = HeadlessSettings(worker_threads=2)
    txt = hs.render_cfg()
    assert 'PreloadModels=0' in txt
    assert 'TextureMemPoolSize=0' in txt
    assert 'Sound=0' in txt

    cfg = BarGymConfig(engine='spring-headless', game_data='/data', opponent='BARb:medium', speed=100.0)
    script = render_start_script(cfg, gym_port=12345, gym_token='tok99', seed=7)
    assert 'ShortName=BarGym' in script
    assert 'gym_port=12345' in script
    assert 'gym_token=tok99' in script
    assert 'profile=medium' in script
    assert 'MaxSpeed=100.0' in script


def test_parse_eliminated_teams(tmp_path: Path):
    infolog = tmp_path / 'infolog.txt'
    infolog.write_text('[t=00:05:00] Team1 (BARb easy) is no more\n', encoding='utf-8')
    assert parse_eliminated_teams(infolog) == {1}


def _make_fake_popen(frames_to_play=3, kill_team0=False, eliminate_team1_at=None, flush_infolog_on_exit=None):
    class FakeProc:
        pid = 99999

        def __init__(self, cmd, **kwargs):
            script_path = Path(cmd[-1])
            self._work_dir = script_path.parent
            script_txt = script_path.read_text(encoding='utf-8')
            import re

            port = int(re.search(r'gym_port=(\d+)', script_txt).group(1))
            token = re.search(r'gym_token=([^;]+)', script_txt).group(1)
            self._done = threading.Event()
            self._thread = threading.Thread(target=self._run, args=(port, token), daemon=True)
            self._thread.start()

        def _run(self, port, token):
            with socket.create_connection(('127.0.0.1', port), timeout=5.0) as s:
                send_message(
                    s,
                    {
                        'type': 'hello',
                        'token': token,
                        'team': 0,
                        'ally': 0,
                        'players': [{'team': 0, 'ally': 0, 'faction': 'cortex', 'x': 100, 'z': 100, 'dead': False}],
                        'map_info': {'map': 'TestMap', 'map_size': [4096, 4096], 'defs': {}, 'metal': [], 'weapons': {}},
                    },
                )
                welcome = recv_message(s)
                assert welcome['type'] == 'welcome'
                for k in range(1, frames_to_play + 1):
                    elim = [1] if (eliminate_team1_at is not None and k >= eliminate_team1_at) else []
                    send_message(
                        s,
                        {
                            'type': 'obs',
                            'seq': k,
                            'frame': k * 15,
                            'team': 0,
                            'ally': 0,
                            'map': 'TestMap',
                            'map_size': [4096, 4096],
                            'control_kind': 'praetor',
                            'resources': [1000, 1000, 0, 2, 0, 1000, 1000, 0, 25, 0],
                            'units': [{'id': 1, 'def': 1, 'team': 0, 'rel': 0, 'x': 100, 'y': 0, 'z': 100}],
                            'feedback': [],
                            'damage': [],
                            'eliminated_teams': elim,
                            'game_over': bool(elim),
                        },
                    )
                    act = recv_message(s)
                    assert act['type'] == 'act'
                    if act.get('quit'):
                        break
                if kill_team0:
                    send_message(s, {'type': 'done', 'reason': 2, 'frame': frames_to_play * 15, 'team': 0})
            if flush_infolog_on_exit:
                (self._work_dir / 'infolog.txt').write_text(flush_infolog_on_exit, encoding='utf-8')
            self._done.set()

        def poll(self):
            return 0 if self._done.is_set() else None

        def terminate(self):
            if flush_infolog_on_exit:
                (self._work_dir / 'infolog.txt').write_text(flush_infolog_on_exit, encoding='utf-8')
            self._done.set()

        def kill(self):
            self._done.set()

        def wait(self, timeout=None):
            self._done.wait(timeout=timeout)
            return 0

    return FakeProc


def test_bar_env_lifecycle_and_sync_vec(tmp_path: Path):
    fake_exe = tmp_path / 'spring-headless.exe'
    fake_exe.write_bytes(b'')
    fake_dll = tmp_path / 'SkirmishAI.dll'
    fake_dll.write_bytes(b'')

    cfg = BarGymConfig(
        engine=fake_exe,
        game_data=tmp_path,
        library=fake_dll,
        max_frames=45,
        cadence=15,
    )
    with patch('bar_gym.env.subprocess.Popen', side_effect=_make_fake_popen(frames_to_play=4)):
        with BarEnv(cfg) as env:
            obs, info = env.reset(seed=1)
            assert obs['frame'] == 15
            assert info['map_info']['map'] == 'TestMap'
            obs, rew, term, trunc, info = env.step([{'command': 10, 'units': [1], 'point': [200, 200]}])
            assert obs['frame'] == 30 and not term and not trunc
            obs, rew, term, trunc, info = env.step([])
            assert obs['frame'] == 45 and trunc and not term and info['stop'] == 'cap'

    # Test team elimination (EVENT_RELEASE reason=2 -> won=False, reward=-1.0)
    with patch('bar_gym.env.subprocess.Popen', side_effect=_make_fake_popen(frames_to_play=2, kill_team0=True)):
        with SyncBarVecEnv([BarEnv(cfg)]) as vec:
            obs_l, _ = vec.reset()
            assert obs_l[0]['frame'] == 15
            _, rews, terms, truncs, infos = vec.step([[]])
            assert not terms[0]
            _, rews, terms, truncs, infos = vec.step([[]])
            assert terms[0] and infos[0]['won'] is False and rews[0] == -1.0


def test_enemy_elimination_terminates_immediately_and_flushes_infolog(tmp_path: Path):
    fake_exe = tmp_path / 'spring-headless.exe'
    fake_exe.write_bytes(b'')
    fake_dll = tmp_path / 'SkirmishAI.dll'
    fake_dll.write_bytes(b'')
    cfg = BarGymConfig(engine=fake_exe, game_data=tmp_path, library=fake_dll, max_frames=900, cadence=15)

    # 1. C++ obs reports eliminated_teams=[1] on frame 30 -> terminates immediately with won=True, reward=+1.0
    with patch('bar_gym.env.subprocess.Popen', side_effect=_make_fake_popen(frames_to_play=20, eliminate_team1_at=2)):
        with BarEnv(cfg) as env:
            obs, _ = env.reset(seed=2)
            assert obs['frame'] == 15
            obs, rew, term, trunc, info = env.step([])
            assert term and not trunc
            assert info['stop'] == 'enemy_eliminated'
            assert info['won'] is True and rew == 1.0

    # 2. Buffered Linux infolog written only when process terminates is still read before _resolve_outcome
    cfg_cap = BarGymConfig(engine=fake_exe, game_data=tmp_path, library=fake_dll, max_frames=30, cadence=15)
    with patch(
        'bar_gym.env.subprocess.Popen',
        side_effect=_make_fake_popen(frames_to_play=5, flush_infolog_on_exit='[t=00:00:25] Team1 (BARb easy) is no more\n'),
    ):
        with BarEnv(cfg_cap) as env:
            env.reset(seed=3)
            _, rew, term, trunc, info = env.step([])
            assert trunc and not term
            assert info['won'] is True and rew == 1.0


def test_random_start_positions_sets_startpos_type_1(tmp_path):
    from bar_gym.config import render_start_script

    cfg_fixed = BarGymConfig(engine=tmp_path, game_data=tmp_path)
    assert 'StartPosType=0;' in render_start_script(cfg_fixed, gym_port=9999, gym_token='t', seed=42)

    cfg_rand = BarGymConfig(engine=tmp_path, game_data=tmp_path, random_start_positions=True)
    script = render_start_script(cfg_rand, gym_port=9999, gym_token='t', seed=42)
    assert 'StartPosType=1;' in script and 'randomseed=42;' in script


