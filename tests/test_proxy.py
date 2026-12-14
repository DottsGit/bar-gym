"""Unit & integration tests for the GPU-vectorized BAR proxy simulator in ``bar_gym.proxy``."""
from __future__ import annotations

import pytest
import torch

from bar_gym.proxy.assets import AssetTables, WEAPON_TYPE_IDS
from bar_gym.proxy.env import ProxyConfig, ProxyVecEnv
from bar_gym.proxy.eval_calibrate import evaluate_proxy, stratified_split
from bar_gym.proxy.sim import GpuProxySim, STANCE_FIGHT, STANCE_HOLD, STANCE_RUSH, SimParams


def _synthetic_assets() -> dict:
    """Compact synthetic BAR-like asset pack covering ground, riot AoE, air, AA, and commander."""
    return {
        'schema': 1,
        'meta': {
            'schema': 1,
            'game': 'Synthetic BAR',
            'map': 'FlatTest',
            'map_size': [4096, 4096],
            'armor_types': {'0': 'default', '1': 'vtol', '2': 'commanders'},
            'elevation_grid': {'n': 8, 'data': [100] * 64},
        },
        'weapons': {
            'laser_w': {
                'type': 'BeamLaser',
                'range': 220,
                'reload': 0.5,
                'salvoSize': 1,
                'projectiles': 1,
                'aoe': 6,
                'edgeEffectiveness': 0.0,
                'projectileSpeed': 30.0,
                'accuracy': 0,
                'sprayAngle': 0,
                'damages': {'default': 40, 'vtol': 40, 'commanders': 40},
            },
            'riot_aoe_w': {
                'type': 'Cannon',
                'range': 320,
                'reload': 1.5,
                'salvoSize': 1,
                'projectiles': 1,
                'aoe': 96,
                'edgeEffectiveness': 0.75,
                'projectileSpeed': 18.0,
                'accuracy': 0,
                'sprayAngle': 0,
                'damages': {'default': 180, 'vtol': 20, 'commanders': 180},
            },
            'aa_missile_w': {
                'type': 'MissileLauncher',
                'range': 700,
                'reload': 1.5,
                'salvoSize': 1,
                'projectiles': 1,
                'aoe': 24,
                'edgeEffectiveness': 0.1,
                'projectileSpeed': 28.0,
                'canAttackGround': False,
                'damages': {'default': 1, 'vtol': 150, 'commanders': 1},
            },
            'com_blast': {
                'type': 'Cannon',
                'range': 0,
                'reload': 1.0,
                'aoe': 300,
                'damages': {'default': 1500, 'vtol': 1500, 'commanders': 1500},
            },
        },
        'units': {
            'raider': {
                'health': 260,
                'armorType': 'default',
                'metalCost': 50,
                'speed': 85,
                'turnRate': 1200,
                'xsize': 2,
                'zsize': 2,
                'losRadius': 450,
                'canFly': False,
                'isBuilding': False,
                'weapons': [{'weapon': 'laser_w', 'onlyTarget': ['notsub']}],
            },
            'riot': {
                'health': 1400,
                'armorType': 'default',
                'metalCost': 220,
                'speed': 42,
                'turnRate': 600,
                'xsize': 3,
                'zsize': 3,
                'losRadius': 450,
                'canFly': False,
                'isBuilding': False,
                'weapons': [{'weapon': 'riot_aoe_w', 'onlyTarget': ['surface']}],
            },
            'gunship': {
                'health': 520,
                'armorType': 'vtol',
                'metalCost': 140,
                'speed': 180,
                'turnRate': 900,
                'xsize': 2,
                'zsize': 2,
                'losRadius': 550,
                'canFly': True,
                'hoverAttack': True,
                'isBuilding': False,
                'weapons': [{'weapon': 'laser_w', 'onlyTarget': ['surface']}],
            },
            'aa_bot': {
                'health': 600,
                'armorType': 'default',
                'metalCost': 125,
                'speed': 56,
                'turnRate': 900,
                'xsize': 2,
                'zsize': 2,
                'losRadius': 500,
                'canFly': False,
                'isBuilding': False,
                'weapons': [{'weapon': 'aa_missile_w', 'onlyTarget': ['vtol']}],
            },
            'commander': {
                'health': 300,  # low hp for fast death-blast unit test
                'autoHeal': 5.0,
                'armorType': 'commanders',
                'metalCost': 2500,
                'speed': 37,
                'turnRate': 1000,
                'xsize': 3,
                'zsize': 3,
                'losRadius': 550,
                'isCommander': True,
                'deathExplosion': 'com_blast',
                'weapons': [{'weapon': 'laser_w', 'onlyTarget': ['notsub']}],
            },
            'mex': {
                'health': 180,
                'armorType': 'default',
                'metalCost': 50,
                'extractsMetal': 2.0,
                'energyMake': 0.0,
                'speed': 0,
                'isBuilding': True,
                'weapons': [],
            },
        },
    }


def _dev() -> str:
    return 'cuda' if torch.cuda.is_available() else 'cpu'


def test_asset_tables_domain_and_armor_filtering():
    tbl = AssetTables.from_dict(_synthetic_assets(), device='cpu')
    r_id = tbl.name_to_id['raider']
    riot_id = tbl.name_to_id['riot']
    aa_id = tbl.name_to_id['aa_bot']
    gs_id = tbl.name_to_id['gunship']

    # notsub hits both ground and air
    assert bool(tbl.mount_can_ground[r_id, 0]) is True
    assert bool(tbl.mount_can_air[r_id, 0]) is True
    # surface-only riot cannot hit air
    assert bool(tbl.mount_can_ground[riot_id, 0]) is True
    assert bool(tbl.mount_can_air[riot_id, 0]) is False
    # vtol-only AA bot cannot hit ground, deals 150 to vtol armor
    assert bool(tbl.mount_can_ground[aa_id, 0]) is False
    assert bool(tbl.mount_can_air[aa_id, 0]) is True
    aa_wid = int(tbl.mount_wid[aa_id, 0])
    assert float(tbl.w_dmg_matrix[aa_wid, tbl.armor_id[gs_id]]) == pytest.approx(150.0)


def test_sim_dominant_army_wins_and_aoe_works():
    tbl = AssetTables.from_dict(_synthetic_assets(), device=_dev())
    sim = GpuProxySim(tbl, num_envs=4, max_units=32, seed=1)
    # Env 0: 8 raiders vs 2 raiders -> team 0 wins
    # Env 1: 2 raiders vs 8 raiders -> team 1 wins
    # Env 2: 3 gunships vs 2 surface-only riots -> gunships (team 0) untouchable, win 100%
    # Env 3: 4 AA bots vs 2 gunships -> AA bots (team 0) wipe gunships
    scenarios = [
        {
            'units': [
                *[{'n': 'raider', 't': 0, 'x': 1500 + i * 25, 'z': 2000, 's': 'fight', 'tx': 2500, 'tz': 2000} for i in range(8)],
                *[{'n': 'raider', 't': 1, 'x': 2000 + i * 25, 'z': 2000, 's': 'fight', 'tx': 1500, 'tz': 2000} for i in range(2)],
            ]
        },
        {
            'units': [
                *[{'n': 'raider', 't': 0, 'x': 1500 + i * 25, 'z': 2000, 's': 'fight', 'tx': 2500, 'tz': 2000} for i in range(2)],
                *[{'n': 'raider', 't': 1, 'x': 2000 + i * 25, 'z': 2000, 's': 'fight', 'tx': 1500, 'tz': 2000} for i in range(8)],
            ]
        },
        {
            'units': [
                *[{'n': 'gunship', 't': 0, 'x': 1600 + i * 30, 'z': 2000, 's': 'fight', 'tx': 2100, 'tz': 2000} for i in range(3)],
                *[{'n': 'riot', 't': 1, 'x': 2100 + i * 40, 'z': 2000, 's': 'fight', 'tx': 1600, 'tz': 2000} for i in range(2)],
            ]
        },
        {
            'units': [
                *[{'n': 'aa_bot', 't': 0, 'x': 1600 + i * 35, 'z': 2000, 's': 'fight', 'tx': 2100, 'tz': 2000} for i in range(4)],
                *[{'n': 'gunship', 't': 1, 'x': 2100 + i * 35, 'z': 2000, 's': 'fight', 'tx': 1600, 'tz': 2000} for i in range(2)],
            ]
        },
    ]
    sim.load_scenarios(scenarios)
    res = sim.run_to_completion(dt=0.2, max_time_s=90.0)
    winners = res['winner'].cpu().tolist()
    assert winners == [0, 1, 0, 0]
    # Gunships took 0 damage from surface-only riots
    assert float(res['m0'][2].item()) == pytest.approx(3 * 140.0)
    # State footprint should be tiny (< 100 KB / env)
    assert sim.state_memory_bytes() / sim.N < 100_000


def test_commander_death_blast_and_econ_tick():
    tbl = AssetTables.from_dict(_synthetic_assets(), device=_dev())
    sim = GpuProxySim(tbl, num_envs=1, max_units=16, enable_econ=True, seed=2)
    sim.load_scenarios([
        {
            'units': [
                {'n': 'commander', 't': 0, 'x': 2000, 'z': 2000, 's': 'hold', 'tx': 2000, 'tz': 2000},
                {'n': 'mex', 't': 0, 'x': 1000, 'z': 1000, 's': 'hold', 'tx': 1000, 'tz': 1000},
                # 6 enemy raiders right next to commander -> killing commander blows them all up!
                *[{'n': 'raider', 't': 1, 'x': 2060 + i * 10, 'z': 2000, 's': 'rush', 'tx': 2000, 'tz': 2000} for i in range(6)],
            ]
        }
    ])
    for _ in range(30):
        sim.step_tick(dt=0.2)
    # Metal extractor generated positive metal income for team 0
    assert float(sim.econ[0, 0, 0].item()) > 0.0
    # Commander died and its 1500-dmg AoE death blast wiped nearby 260-HP raiders
    assert int((sim.alive[0] & (sim.team[0] == 1)).sum().item()) == 0


def test_proxy_vec_env_and_dict_obs(tmp_path):
    import json

    ap = tmp_path / 'assets.json'
    ap.write_text(json.dumps(_synthetic_assets()), encoding='utf-8')
    env = ProxyVecEnv(ProxyConfig(assets_path=ap, num_envs=2, max_units=16, device='cpu', enable_econ=True))
    obs, info = env.reset_scenarios([
        {'units': [{'n': 'raider', 't': 0, 'x': 1000, 'z': 1000}, {'n': 'raider', 't': 1, 'x': 1200, 'z': 1000}]},
        {'units': [{'n': 'raider', 't': 0, 'x': 1000, 'z': 1000}, {'n': 'raider', 't': 1, 'x': 3000, 'z': 3000}]},
    ])
    assert obs['pos'].shape == (2, 16, 2)
    # Env 0 enemy is within 450 LOS (dist=200), env 1 enemy is out of LOS (dist=2828)
    assert bool(obs['valid'][0, 1]) is True
    assert bool(obs['valid'][1, 1]) is False

    obs2, rewards, term, trunc, info2 = env.step()
    assert rewards.shape == (2,)
    d_obs = env.get_dict_obs(env_idx=0, seat=0)
    assert d_obs['frame'] > 0
    assert len(d_obs['units']) >= 1


def test_evaluate_proxy_and_stratified_split():
    tbl = AssetTables.from_dict(_synthetic_assets(), device='cpu')
    recs = [
        {
            'round_id': i,
            'max_frames': 1800,
            'meta': {'scenario': f'scn_{i % 2}', 'category': 't1_land'},
            'units': [
                *[{'n': 'raider', 't': 0, 'x': 1500 + k * 25, 'z': 2000, 's': 'fight', 'tx': 2200, 'tz': 2000} for k in range(6)],
                *[{'n': 'raider', 't': 1, 'x': 2100 + k * 25, 'z': 2000, 's': 'fight', 'tx': 1500, 'tz': 2000} for k in range(2)],
            ],
            'truth': {'winner': 0, 'reason': 'elim', 'elapsed_frames': 300, 'm0': 250.0, 'm1': 0.0, 'i0': 300.0, 'i1': 100.0},
        }
        for i in range(6)
    ]
    tr, te = stratified_split(recs, train_frac=0.6, seed=1)
    assert len(tr) + len(te) == 6
    sim = GpuProxySim(tbl, num_envs=len(te), max_units=16, seed=1)
    m = evaluate_proxy(sim, te, dt=0.2)
    assert m['decisive_acc'] == 1.0
    assert m['n_fights'] == len(te)


def test_proxy_match_env_econ_and_production(tmp_path):
    import json
    from bar_gym.proxy.match import ProxyMatchConfig, ProxyMatchEnv

    raw = _synthetic_assets()
    # Add minimal armcom / armmex / armlab / armck to synthetic assets for offline match test
    raw['units']['armcom'] = dict(
        raw['units']['commander'], id=101, isBuilder=True, isCommander=True,
        buildSpeed=300, buildDistance=160, metalMake=2, energyMake=30, metalStorage=500, energyStorage=500,
        buildOptions=['armmex', 'armlab'],
    )
    raw['units']['corcom'] = dict(raw['units']['armcom'], id=102)
    raw['units']['armmex'] = dict(
        raw['units']['mex'], id=103, metalCost=50, energyCost=500, buildTime=1800, extractsMetal=0.001,
    )
    raw['units']['armlab'] = dict(
        raw['units']['mex'], id=104, metalCost=500, energyCost=950, buildTime=5000, extractsMetal=0.0,
        isFactory=True, isBuilder=True, buildSpeed=150, buildOptions=['raider'],
    )
    ap = tmp_path / 'assets.json'
    ap.write_text(json.dumps(raw), encoding='utf-8')
    env = ProxyMatchEnv(ProxyMatchConfig(assets_path=ap, opponent='NullAI', max_frames=3600, max_units=32, device='cpu'))
    obs, info = env.reset(seed=7)
    assert 'map_info' in info and len(info['map_info']['metal']) > 0
    com = next(u for u in obs['units'] if u['rel'] == 0)
    # Build mex near start, then lab, then queue raider
    obs, _, _, _, _ = env.step([{'command': -103, 'units': [com['id']], 'point': [com['x'] + 40, com['z']]}])
    for _ in range(25):
        obs, _, _, _, _ = env.step()
    assert any(u['def'] == 103 and u['build'] >= 1.0 for u in obs['units'] if u['rel'] == 0)
    obs, _, _, _, _ = env.step([{'command': -104, 'units': [com['id']], 'point': [com['x'] + 80, com['z'] + 40]}])
    for _ in range(45):
        obs, _, _, _, _ = env.step()
    lab = next(u for u in obs['units'] if u['rel'] == 0 and u['def'] == 104 and u['build'] >= 1.0)
    raider_did = env.name_to_engine_id['raider']
    obs, _, _, _, _ = env.step([{'command': -raider_did, 'units': [lab['id']], 'placement': 'none'}])
    # Live unfinished unit appears on the factory pad immediately (matching real Spring!)
    assert any(u['def'] == raider_did and u['build'] < 1.0 for u in obs['units'] if u['rel'] == 0)
    for _ in range(40):
        obs, _, _, _, _ = env.step()
    assert any(u['def'] == raider_did and u['build'] >= 1.0 for u in obs['units'] if u['rel'] == 0)


def test_proxy_match_env_bargym_protocol_and_mechanics(tmp_path):
    """Regression suite for BarGymAI protocol parity & BAR econ/queue mechanics."""
    import json
    from bar_gym.proxy.match import (
        CMD_ATTACK,
        CMD_FIGHT,
        CMD_GUARD,
        CMD_MOVE,
        CMD_REPEAT,
        ProxyMatchConfig,
        ProxyMatchEnv,
    )

    raw = _synthetic_assets()
    raw['units']['armcom'] = dict(
        raw['units']['commander'], id=101, isBuilder=True, isCommander=True, canMove=True,
        buildSpeed=300, buildDistance=145, metalMake=2, energyMake=30, metalStorage=500, energyStorage=500,
        buildOptions=['armmex', 'armsolar', 'armlab'],
    )
    raw['units']['corcom'] = dict(raw['units']['armcom'], id=102)
    raw['units']['armmex'] = dict(
        raw['units']['mex'], id=103, metalCost=50, energyCost=500, buildTime=1800, extractsMetal=0.001,
    )
    raw['units']['armsolar'] = dict(
        raw['units']['mex'], id=105, metalCost=155, energyCost=0, buildTime=2600,
        extractsMetal=0.0, energyUpkeep=-20.0, energyStorage=50.0, xsize=4, zsize=4,
    )
    raw['units']['armlab'] = dict(
        raw['units']['mex'], id=104, metalCost=500, energyCost=950, buildTime=5000, extractsMetal=0.0,
        isFactory=True, isBuilder=True, buildSpeed=150, buildOptions=['raider', 'riot'], xsize=6, zsize=6,
    )
    ap = tmp_path / 'assets.json'
    ap.write_text(json.dumps(raw), encoding='utf-8')
    maps = {
        'TestMap': {
            'map': 'TestMap',
            'map_size': [4096.0, 4096.0],
            'wind_min': 4.0,
            'wind_max': 16.0,
            'tidal': 12.0,
            'start_positions': [[600.0, 600.0], [3400.0, 3400.0]],
            'metal': [{'x': 650.0, 'z': 600.0, 'metal': 2000.0}, {'x': 3350.0, 'z': 3400.0, 'metal': 2000.0}],
        }
    }
    mp = tmp_path / 'maps.json'
    mp.write_text(json.dumps(maps), encoding='utf-8')

    env = ProxyMatchEnv(ProxyMatchConfig(
        assets_path=ap, maps_json=mp, map_name='TestMap', opponent='NullAI',
        max_frames=3600, max_units=32, device='cpu', random_start_positions=False,
    ))
    obs, info = env.reset(seed=1)

    # 1. Exact BarGymAI map_info & UnitDef schema
    mi = info['map_info']
    assert mi['gravity'] == 120.0
    assert mi['unit_stats_schema'] == 1
    assert isinstance(mi['weapons'], dict) and len(mi['weapons']) > 0
    raider_did = env.name_to_engine_id['raider']
    riot_did = env.name_to_engine_id['riot']
    assert mi['defs'][raider_did]['weapons'] is True
    assert mi['defs'][raider_did]['nominalDps'] > 0.0
    assert mi['defs'][raider_did]['weaponRange'] == pytest.approx(220.0)
    assert 'radarRadius' in mi['defs'][raider_did]
    assert mi['defs'][103]['weapons'] is False

    # 2. Real map start positions & midpoint initial wind
    com = next(u for u in obs['units'] if u['rel'] == 0)
    assert abs(com['x'] - 600.0) <= 25.0 and abs(com['z'] - 600.0) <= 25.0
    assert obs['wind'] == pytest.approx(10.0)
    assert obs['control_kind'] == 'praetor'
    assert set(('dealt', 'received', 'killed', 'died', 'frame')).issubset(obs['stats'].keys())

    # 3. Supported commands list present on own units (critical for LivePolicy legality!)
    assert CMD_MOVE in com['commands'] and CMD_FIGHT in com['commands']
    assert CMD_ATTACK in com['commands'] and CMD_GUARD in com['commands']
    assert -103 in com['commands'] and -104 in com['commands']
    assert com['los'] == 7

    # 4. Feedback status='dispatched' + INSERT_AFTER (opts=1) preserves active build!
    obs, _, _, _, _ = env.step([{'id': 'o1', 'command': -104, 'units': [com['id']], 'point': [com['x'] + 70, com['z']]}])
    assert obs['feedback'] and obs['feedback'][0]['status'] == 'dispatched'
    assert obs['dispatched'] == 1
    for _ in range(10):
        obs, _, _, _, _ = env.step()
    lab_unfin = next(u for u in obs['units'] if u['rel'] == 0 and u['def'] == 104)
    assert 0.0 < lab_unfin['build'] < 1.0
    prev_build = lab_unfin['build']

    # Unfinished factory accepts build queue (opts=0, 128 ALT priority insert, 16 RIGHT cancel)
    obs, _, _, _, _ = env.step([
        {'id': 'q1', 'command': -raider_did, 'units': [lab_unfin['id']], 'options': 0, 'placement': 'none'},
        {'id': 'q2', 'command': -riot_did, 'units': [lab_unfin['id']], 'options': 128, 'placement': 'none'},
    ])
    assert all(fb['status'] == 'dispatched' for fb in obs['feedback'])
    lab_state = env.units[lab_unfin['id']]
    assert lab_state.fac_queue == ['riot', 'raider']  # ALT=128 inserted at front!

    # INSERT_AFTER (opts=1) on commander queues solar AFTER active lab without cancelling it!
    obs, _, _, _, _ = env.step([
        {'id': 'ins', 'command': -105, 'units': [com['id']], 'options': 1, 'point': [com['x'] - 70, com['z']]}
    ])
    obs, _, _, _, _ = env.step()
    lab_now = next(u for u in obs['units'] if u['rel'] == 0 and u['def'] == 104)
    assert lab_now['build'] > prev_build  # lab kept progressing!

    # 5. Zero-energy solar builds at full metal speed even during 0-energy stall!
    env.resources[0][5] = 0.0  # empty energy bank
    for _ in range(55):
        obs, _, _, _, _ = env.step()
    assert any(u['def'] == 104 and u['build'] >= 1.0 for u in obs['units'] if u['rel'] == 0)
    assert any(u['def'] == 105 and u['build'] >= 1.0 for u in obs['units'] if u['rel'] == 0)

    # 6. Factory rally_compat reports cmd=0 when no rally set, qlen=len(fac_queue), and CMD_REPEAT supported
    lab_done = next(u for u in obs['units'] if u['rel'] == 0 and u['def'] == 104)
    assert lab_done['cmd'] == 0
    assert CMD_REPEAT in lab_done['commands']
    # Cancel head item via RIGHT (opts=16) removes unfinished unit cleanly
    obs, _, _, _, _ = env.step([{'id': 'c1', 'command': -riot_did, 'units': [lab_done['id']], 'options': 16, 'placement': 'none'}])
    assert 'riot' not in env.units[lab_done['id']].fac_queue

    # 7. Non-build commands (MOVE/FIGHT) report qlen >= 1 while active (matching BarGymAI.cpp)
    com_now = next(u for u in obs['units'] if u['id'] == com['id'])
    obs, _, _, _, _ = env.step([{'id': 'mv1', 'command': CMD_MOVE, 'units': [com_now['id']], 'point': [com_now['x'] + 400, com_now['z']]}])
    com_mv = next(u for u in obs['units'] if u['id'] == com['id'])
    assert com_mv['cmd'] == CMD_MOVE and com_mv['qlen'] == 1
