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
    for _ in range(40):
        obs, _, _, _, _ = env.step()
    assert any(u['def'] == raider_did for u in obs['units'] if u['rel'] == 0)
