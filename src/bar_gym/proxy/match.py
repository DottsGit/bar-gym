"""Tier 2 Full-Game Economy, Production, Tech-Tree & Opponent-League Proxy Engine.

Extends ``GpuProxySim`` (Tier 1 validated tactical combat) into full 1v1 BAR matches with
exact ``UnitDefs`` economy, build power, factory queues, T1 -> T2 tech progression, nano
assist, energy converters, wreck reclaim, Spring stall scaling, fog-of-war, and a 6-archetype
macro-opponent league (``proxy:rush``, ``proxy:porc``, ``proxy:arty``, ``proxy:t2boom``,
``proxy:air``, ``proxy:balanced``) plus ``NullAI`` and ``selfplay``.

Exposes a drop-in ``BarEnv``-compatible ``reset()`` / ``step()`` observation & order interface
so ``bar-bot``'s ``LivePolicy`` + ``BatchedPolicyRunner`` + ``finetune.py`` can train the
``economy`` and ``production`` MoE experts at 10x–50x faster wall-clock speed while saving
100% schema-identical training episodes and evaluating checkpoints against real ``BARb`` in
real ``spring-headless``.
"""
from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from bar_gym.env import normalize_orders
from bar_gym.proxy.assets import AssetTables, load_assets
from bar_gym.proxy.sim import (
    GpuProxySim,
    STANCE_FIGHT,
    STANCE_HOLD,
    STANCE_MOVE,
    STANCE_RUSH,
    SimParams,
)

# Spring standard command IDs used by BAR / LivePolicy / Praetor
CMD_STOP = 0
CMD_MOVE = 10
CMD_PATROL = 15
CMD_FIGHT = 16
CMD_ATTACK = 20
CMD_GUARD = 25
CMD_REPAIR = 40
CMD_RECLAIM = 90
CMD_SET_TARGET = 34923

# Converter efficiency constants matching BAR LuaRules gadget (energy_conversion.lua)
_CONVERTER_SPEC: dict[str, tuple[float, float]] = {
    'armmakr': (70.0, 1.0),
    'cormakr': (70.0, 1.0),
    'legfeconv': (70.0, 1.0),
    'armmmkr': (600.0, 10.3),
    'cormmkr': (600.0, 10.3),
    'legadveconv': (600.0, 10.3),
}

# Clean faction unit palettes for MacroOpponentAI (Armada & Cortex)
_FACTION_PALETTE: dict[str, dict[str, Any]] = {
    'armada': {
        'com': 'armcom', 'mex': 'armmex', 'moho': 'armmoho',
        'solar': 'armsolar', 'advsol': 'armadvsol', 'wind': 'armwin',
        'fus': 'armfus', 'afus': 'armafus', 'makr': 'armmakr', 'mmkr': 'armmmkr',
        'nano': 'armnanotc', 'llt': 'armllt', 'beamer': 'armbeamer', 'hlt': 'armhlt', 'rl': 'armrl',
        'botlab': 'armlab', 'vehlab': 'armvp', 'airlab': 'armap',
        't2botlab': 'armalab', 't2vehlab': 'armavp', 't2airlab': 'armaap',
        'con': 'armck', 'vcon': 'armcv', 'acon': 'armca', 't2con': 'armack', 't2vcon': 'armacv', 't2acon': 'armaca',
        'raider': ['armpw', 'armpw', 'armham'],
        'porc_army': ['armrock', 'armham', 'armwar'],
        'arty_army': ['armrock', 'armrock', 'armham', 'armpw'],
        'veh_arty': ['armart', 'armart', 'armstump', 'armflash'],
        't1_balanced': ['armpw', 'armham', 'armrock', 'armwar', 'armjeth'],
        't1_air': ['armkam', 'armkam', 'armthund', 'armfig'],
        't2_bot': ['armzeus', 'armfido', 'armmav', 'armsnipe'],
        't2_veh': ['armbull', 'armbull', 'armmart', 'armlatnk'],
        't2_air': ['armbrawl', 'armbrawl', 'armhawk'],
    },
    'cortex': {
        'com': 'corcom', 'mex': 'cormex', 'moho': 'cormoho',
        'solar': 'corsolar', 'advsol': 'coradvsol', 'wind': 'corwin',
        'fus': 'corfus', 'afus': 'corafus', 'makr': 'cormakr', 'mmkr': 'cormmkr',
        'nano': 'cornanotc', 'llt': 'corllt', 'beamer': 'corhllt', 'hlt': 'corhlt', 'rl': 'corrl',
        'botlab': 'corlab', 'vehlab': 'corvp', 'airlab': 'corap',
        't2botlab': 'coralab', 't2vehlab': 'coravp', 't2airlab': 'coraap',
        'con': 'corck', 'vcon': 'corcv', 'acon': 'corca', 't2con': 'corack', 't2vcon': 'coracv', 't2acon': 'coraca',
        'raider': ['corak', 'corak', 'corthud'],
        'porc_army': ['corstorm', 'corthud', 'corak'],
        'arty_army': ['corstorm', 'corstorm', 'corthud', 'corak'],
        'veh_arty': ['corwolv', 'corwolv', 'corraid', 'corgator'],
        't1_balanced': ['corak', 'corthud', 'corstorm', 'corcrash'],
        't1_air': ['corshad', 'corshad', 'corbw', 'corveng'],
        't2_bot': ['corcan', 'cormort', 'corpyro', 'corhrk'],
        't2_veh': ['correap', 'correap', 'cormart', 'corseal'],
        't2_air': ['corape', 'corape', 'corvamp'],
    },
}

PROXY_OPPONENT_ARCHETYPES: tuple[str, ...] = (
    'proxy:rush',
    'proxy:porc',
    'proxy:arty',
    'proxy:t2boom',
    'proxy:air',
    'proxy:balanced',
)


@dataclass
class ProxyMapData:
    """Static map geometry, metal spots, wind/tidal, and symmetric duel spawn points."""

    name: str
    map_size: tuple[float, float]
    metal: list[dict[str, float]]
    wind_min: float = 4.0
    wind_max: float = 16.0
    tidal: float = 10.0

    def start_positions(self, seed: int = 0, swapped: bool = False) -> tuple[tuple[float, float], tuple[float, float]]:
        mx, mz = self.map_size
        rng = random.Random(seed)
        if mx >= mz:
            # West vs East duel spawns
            sx0 = mx * 0.14 + rng.uniform(-120.0, 120.0)
            sz0 = mz * (0.28 + rng.uniform(-0.08, 0.08)) if (seed % 2 == 0) else mz * (0.50 + rng.uniform(-0.10, 0.10))
            sx1, sz1 = mx - sx0, mz - sz0
        else:
            # North vs South duel spawns
            sz0 = mz * 0.14 + rng.uniform(-120.0, 120.0)
            sx0 = mx * (0.50 + rng.uniform(-0.12, 0.12))
            sx1, sz1 = mx - sx0, mz - sz0
        p0 = (max(256.0, min(mx - 256.0, sx0)), max(256.0, min(mz - 256.0, sz0)))
        p1 = (max(256.0, min(mx - 256.0, sx1)), max(256.0, min(mz - 256.0, sz1)))
        return (p1, p0) if swapped else (p0, p1)

    @classmethod
    def synthetic(cls, name: str = 'Ravaged Remake v1.2', size: tuple[float, float] = (5120.0, 5120.0)) -> 'ProxyMapData':
        """Symmetric 32-spot fallback map when ``proxy_maps.json`` is unavailable."""
        mx, mz = size
        spots: list[dict[str, float]] = []
        # 3 starting cluster mexes per side + 5 mid-base + 8 contested center spots (symmetric)
        base_rel = [
            (0.10, 0.22), (0.14, 0.16), (0.18, 0.27),
            (0.08, 0.48), (0.22, 0.42), (0.26, 0.18), (0.30, 0.56), (0.16, 0.68),
            (0.38, 0.25), (0.42, 0.48), (0.36, 0.72), (0.46, 0.15),
            (0.47, 0.36), (0.45, 0.62), (0.48, 0.82), (0.32, 0.84),
        ]
        for rx, rz in base_rel:
            rich = 1950.0 if rx < 0.35 else 2100.0
            spots.append({'x': round(rx * mx, 1), 'z': round(rz * mz, 1), 'metal': rich})
            spots.append({'x': round((1.0 - rx) * mx, 1), 'z': round((1.0 - rz) * mz, 1), 'metal': rich})
        return cls(name=name, map_size=size, metal=spots, wind_min=5.0, wind_max=15.0, tidal=18.0)


def load_proxy_map(map_name: str, maps_json: str | Path | None = None) -> ProxyMapData:
    """Load exact BAR map metal spots & wind/tidal from ``proxy_maps.json`` (or synthetic fallback)."""
    if maps_json is not None:
        p = Path(maps_json)
        if p.is_file():
            data = json.loads(p.read_text(encoding='utf-8'))
            if map_name in data:
                d = data[map_name]
                return ProxyMapData(
                    name=str(d.get('map', map_name)),
                    map_size=(float(d['map_size'][0]), float(d['map_size'][1])),
                    metal=list(d['metal']),
                    wind_min=float(d.get('wind_min', 4.0)),
                    wind_max=float(d.get('wind_max', 16.0)),
                    tidal=float(d.get('tidal', 10.0)),
                )
            # Case-insensitive fallback match
            low = map_name.lower()
            for k, d in data.items():
                if k.lower() == low:
                    return ProxyMapData(
                        name=str(d.get('map', k)),
                        map_size=(float(d['map_size'][0]), float(d['map_size'][1])),
                        metal=list(d['metal']),
                        wind_min=float(d.get('wind_min', 4.0)),
                        wind_max=float(d.get('wind_max', 16.0)),
                        tidal=float(d.get('tidal', 10.0)),
                    )
    return ProxyMapData.synthetic(name=map_name)


@dataclass
class _UnitState:
    uid: int
    def_name: str
    def_id: int          # Engine UnitDef ID (matches map_info['defs'])
    asset_id: int        # AssetTables tensor index
    team: int
    x: float
    z: float
    hp: float
    max_hp: float
    build: float         # 0.01..1.0 (1.0 = completed)
    cmd: int = 0
    p1: float = 0.0
    p2: float = 0.0
    p3: float = 0.0
    stance: int = STANCE_FIGHT
    order_x: float = 0.0
    order_z: float = 0.0
    spot_idx: int = -1   # index into map_data.metal if mex/moho
    # Constructor order queue: list of (cmd, def_name, x, z, target_uid)
    con_queue: list[tuple[int, str, float, float, int]] = field(default_factory=list)
    active_proj_uid: int = -1  # building UID currently being built/repaired
    # Factory production queue: list of def_name + current progress [0..1]
    fac_queue: list[str] = field(default_factory=list)
    fac_prog: float = 0.0
    fac_repeat: bool = False
    rally_x: float = 0.0
    rally_z: float = 0.0


@dataclass
class _Wreck:
    x: float
    z: float
    metal: float


class MacroOpponentAI:
    """Fast rule-based BAR macro opponent (6 archetypes) obeying identical rules & resources."""

    def __init__(self, team: int, faction: str, archetype: str, map_data: ProxyMapData, seed: int = 0) -> None:
        self.team = int(team)
        self.faction = 'armada' if str(faction).lower().startswith('arm') else 'cortex'
        self.pal = _FACTION_PALETTE[self.faction]
        self.archetype = str(archetype).lower().replace('proxy:', '')
        self.map_data = map_data
        self.rng = random.Random(seed)
        self._last_step_frame = -999
        self._prod_idx = 0
        self._attack_wave_min = {'rush': 4, 'porc': 14, 'arty': 9, 't2boom': 7, 'air': 5, 'balanced': 8}.get(self.archetype, 8)

    def choose_orders(self, env: 'ProxyMatchEnv') -> list[dict[str, Any]]:
        if self.archetype in ('null', 'nullai', 'none'):
            return []
        frame = env.frame
        if frame - self._last_step_frame < 30:  # act at 1 Hz (plenty fast for macro)
            return []
        self._last_step_frame = frame

        pal = self.pal
        t = self.team
        own = [u for u in env.units.values() if u.team == t]
        if not own:
            return []
        enemies = [u for u in env.units.values() if u.team != t]
        mx, mz = self.map_data.map_size
        start_x, start_z = env.start_pos[t]
        enemy_x, enemy_z = env.start_pos[1 - t]
        mid_x, mid_z = mx * 0.5, mz * 0.5
        dir_x = 1.0 if enemy_x >= start_x else -1.0
        dir_z = 1.0 if enemy_z >= start_z else -1.0

        m_cur, m_stor, m_pull, m_inc, _, e_cur, e_stor, e_pull, e_inc, _ = env.resources[t]
        mins = frame / 1800.0

        counts: dict[str, int] = {}
        completed: dict[str, int] = {}
        for u in own:
            counts[u.def_name] = counts.get(u.def_name, 0) + 1
            if u.build >= 1.0:
                completed[u.def_name] = completed.get(u.def_name, 0) + 1

        orders: list[dict[str, Any]] = []
        n2did = env.name_to_engine_id

        def _build(unit_ids: list[int], def_name: str, x: float, z: float) -> None:
            did = n2did.get(def_name)
            if did and unit_ids:
                orders.append({'command': -did, 'units': unit_ids, 'point': [float(x), float(z)], 'placement': 'auto'})

        def _queue(fac_uid: int, def_name: str) -> None:
            did = n2did.get(def_name)
            if did:
                orders.append({'command': -did, 'units': [fac_uid], 'placement': 'none'})

        # Owned vs free metal spots sorted by distance from own start
        owned_spots = {u.spot_idx for u in own if u.spot_idx >= 0}
        enemy_spots = {u.spot_idx for u in enemies if u.spot_idx >= 0}
        free_spots = [
            (math.hypot(sp['x'] - start_x, sp['z'] - start_z), idx, sp)
            for idx, sp in enumerate(self.map_data.metal)
            if idx not in owned_spots and idx not in enemy_spots
        ]
        free_spots.sort(key=lambda x: x[0])

        t1_lab_name = pal['airlab'] if self.archetype == 'air' else (
            pal['vehlab'] if self.archetype in ('t2boom', 'arty') else pal['botlab']
        )
        # Keep consistent lab line once started, and match T2 lab to T1 constructor's actual tech tree!
        for cand in (pal['botlab'], pal['vehlab'], pal['airlab']):
            if counts.get(cand, 0) > 0:
                t1_lab_name = cand
                break
        t2_by_t1 = {pal['botlab']: pal['t2botlab'], pal['vehlab']: pal['t2vehlab'], pal['airlab']: pal['t2airlab']}
        t2_lab_name = t2_by_t1.get(t1_lab_name, pal['t2botlab'])
        for cand in (pal['t2botlab'], pal['t2vehlab'], pal['t2airlab']):
            if counts.get(cand, 0) > 0:
                t2_lab_name = cand
                break

        has_t1_lab = counts.get(t1_lab_name, 0) > 0
        has_t2_lab = counts.get(t2_lab_name, 0) > 0
        n_mex = counts.get(pal['mex'], 0) + counts.get(pal['moho'], 0)
        n_moho = counts.get(pal['moho'], 0)
        n_wind = counts.get(pal['wind'], 0)
        n_solar = counts.get(pal['solar'], 0) + counts.get(pal['advsol'], 0)
        n_nano = counts.get(pal['nano'], 0)
        n_fus = counts.get(pal['fus'], 0)
        n_makr = counts.get(pal['makr'], 0) + counts.get(pal['mmkr'], 0)
        avg_wind = 0.5 * (self.map_data.wind_min + self.map_data.wind_max)
        use_wind = avg_wind >= 7.5

        # Target T2 transition threshold per archetype
        t2_m_inc_req = {'rush': 20.0, 'porc': 13.0, 'arty': 14.0, 't2boom': 8.5, 'air': 14.0, 'balanced': 14.0}.get(self.archetype, 14.0)
        t2_min_req = {'rush': 8.5, 'porc': 5.5, 'arty': 6.5, 't2boom': 3.5, 'air': 6.5, 'balanced': 6.0}.get(self.archetype, 6.0)

        def _base_spot(rad: float = 220.0) -> tuple[float, float]:
            ang = self.rng.uniform(0, math.pi * 2)
            r = self.rng.uniform(80.0, rad)
            bx = max(160.0, min(mx - 160.0, start_x + math.cos(ang) * r))
            bz = max(160.0, min(mz - 160.0, start_z + math.sin(ang) * r))
            return bx, bz

        # 1. Idle Constructors & Commander eco/tech orders
        cons = [u for u in own if u.build >= 1.0 and env.unit_is_mobile_builder(u.def_name)]
        t1_facs = [u for u in own if u.build >= 1.0 and u.def_name in (pal['botlab'], pal['vehlab'], pal['airlab'])]
        t2_facs = [u for u in own if u.build >= 1.0 and u.def_name in (pal['t2botlab'], pal['t2vehlab'], pal['t2airlab'])]

        for c in cons:
            if c.con_queue or c.active_proj_uid >= 0:
                continue
            is_com = (c.def_name == pal['com'])
            is_t2_con = c.def_name in (pal['t2con'], pal['t2vcon'], pal['t2acon'])
            build_opts = env.build_options_of(c.def_name)

            # T2 constructor priorities: T2 mex upgrades -> T2 fusion -> T2 converters -> T2 nano
            if is_t2_con:
                t1_mex_units = [u for u in own if u.def_name == pal['mex'] and u.build >= 1.0 and u.spot_idx >= 0]
                if e_inc < 450.0 and pal['fus'] in build_opts and (m_inc >= 20.0 or n_moho >= 3):
                    bx, bz = _base_spot(280.0)
                    _build([c.uid], pal['fus'], bx, bz)
                    continue
                if t1_mex_units and pal['moho'] in build_opts and e_inc >= 120.0:
                    target_mex = min(t1_mex_units, key=lambda u: math.hypot(u.x - c.x, u.z - c.z))
                    _build([c.uid], pal['moho'], target_mex.x, target_mex.z)
                    continue
                if e_inc > 750.0 and n_makr < 4 and pal['mmkr'] in build_opts:
                    bx, bz = _base_spot(260.0)
                    _build([c.uid], pal['mmkr'], bx, bz)
                    continue
                if pal['fus'] in build_opts and n_fus < 3 and e_inc < 1800.0:
                    bx, bz = _base_spot(320.0)
                    _build([c.uid], pal['fus'], bx, bz)
                    continue
                if t2_facs:
                    orders.append({'command': CMD_GUARD, 'units': [c.uid], 'target': t2_facs[0].uid})
                    continue

            # Opening sequence: 3 nearby mexes -> energy -> T1 lab
            if n_mex < 3 and free_spots and pal['mex'] in build_opts:
                _, sidx, sp = free_spots.pop(0)
                _build([c.uid], pal['mex'], sp['x'], sp['z'])
                n_mex += 1
                continue
            if not has_t1_lab and (n_wind + n_solar) < 2:
                e_def = pal['wind'] if (use_wind and pal['wind'] in build_opts) else pal['solar']
                bx, bz = _base_spot(180.0)
                _build([c.uid], e_def, bx, bz)
                continue
            if not has_t1_lab and t1_lab_name in build_opts:
                lx = max(240.0, min(mx - 240.0, start_x + dir_x * 160.0))
                lz = max(240.0, min(mz - 240.0, start_z + dir_z * 90.0))
                _build([c.uid], t1_lab_name, lx, lz)
                has_t1_lab = True
                continue

            # Energy safety: prevent stalls (don't overbuild energy when already > 350 e/s on T1)
            e_cap_t1 = 360.0 if not has_t2_lab else 1200.0
            e_target = min(e_cap_t1, max(90.0, e_pull * 1.15 + (140.0 if has_t2_lab else 35.0)))
            if (e_inc < e_target or e_cur < 0.20 * e_stor) and e_inc < e_cap_t1:
                if mins >= 4.0 and pal['advsol'] in build_opts and m_inc >= 10.0 and not use_wind:
                    e_def = pal['advsol']
                else:
                    e_def = pal['wind'] if (use_wind and pal['wind'] in build_opts) else pal['solar']
                bx, bz = _base_spot(260.0)
                _build([c.uid], e_def, bx, bz)
                continue

            # Assist unfinished T2 lab immediately so T2 transitions don't stall
            unfin_t2 = [u for u in own if u.build < 1.0 and u.def_name in (pal['t2botlab'], pal['t2vehlab'], pal['t2airlab'])]
            if unfin_t2:
                orders.append({'command': CMD_GUARD, 'units': [c.uid], 'target': unfin_t2[0].uid})
                continue

            # T2 Lab transition!
            if (not has_t2_lab) and mins >= t2_min_req and m_inc >= t2_m_inc_req and e_inc >= 160.0 and t2_lab_name in build_opts:
                lx = max(260.0, min(mx - 260.0, start_x + dir_x * 240.0))
                lz = max(260.0, min(mz - 260.0, start_z + dir_z * 140.0))
                _build([c.uid], t2_lab_name, lx, lz)
                has_t2_lab = True
                continue

            # Static defense for porc / t2boom / balanced
            n_def = counts.get(pal['llt'], 0) + counts.get(pal['beamer'], 0) + counts.get(pal['hlt'], 0)
            def_cap = {'porc': 10, 't2boom': 4, 'balanced': 3, 'arty': 2, 'rush': 0, 'air': 2}.get(self.archetype, 2)
            if n_def < def_cap and mins >= 1.5:
                d_def = pal['hlt'] if (self.archetype == 'porc' and n_def >= 4 and m_inc >= 12.0 and pal['hlt'] in build_opts) else (
                    pal['beamer'] if (n_def >= 2 and pal['beamer'] in build_opts) else pal['llt']
                )
                if d_def in build_opts:
                    fx = max(220.0, min(mx - 220.0, start_x + (mid_x - start_x) * self.rng.uniform(0.45, 0.72)))
                    fz = max(220.0, min(mz - 220.0, start_z + (mid_z - start_z) * self.rng.uniform(0.35, 0.75) + self.rng.uniform(-220, 220)))
                    _build([c.uid], d_def, fx, fz)
                    continue

            # Nano turret scaling near main lab
            nano_cap = min(5, max(1, int(m_inc / 7.0)))
            if (t1_facs or t2_facs) and n_nano < nano_cap and pal['nano'] in build_opts and not is_com and mins >= 2.5:
                ref = t2_facs[0] if t2_facs else t1_facs[0]
                _build([c.uid], pal['nano'], ref.x - dir_x * 110.0 + self.rng.uniform(-60, 60), ref.z + self.rng.uniform(-90, 90))
                n_nano += 1
                continue

            # Expand to nearest unclaimed metal spots in own half (or up to 62% of map)
            max_mex_d = math.hypot(mx, mz) * (0.42 if is_com else 0.62)
            if free_spots and free_spots[0][0] <= max_mex_d and pal['mex'] in build_opts:
                _, _, sp = free_spots.pop(0)
                _build([c.uid], pal['mex'], sp['x'], sp['z'])
                n_mex += 1
                continue

            # Energy converter if floating energy
            if e_cur > 0.85 * e_stor and n_makr < 6 and pal['makr'] in build_opts and not is_com:
                bx, bz = _base_spot(260.0)
                _build([c.uid], pal['makr'], bx, bz)
                continue

            # Otherwise assist T2 or T1 factory
            if t2_facs:
                orders.append({'command': CMD_GUARD, 'units': [c.uid], 'target': t2_facs[0].uid})
            elif t1_facs:
                orders.append({'command': CMD_GUARD, 'units': [c.uid], 'target': t1_facs[0].uid})

        # 2. Factory Production Queues
        n_t1_con = counts.get(pal['con'], 0) + counts.get(pal['vcon'], 0) + counts.get(pal['acon'], 0)
        n_t2_con = counts.get(pal['t2con'], 0) + counts.get(pal['t2vcon'], 0) + counts.get(pal['t2acon'], 0)
        for fac in t1_facs:
            if len(fac.fac_queue) >= 3:
                continue
            opts = env.build_options_of(fac.def_name)
            # Pause T1 factory briefly when building T2 lab under tight metal (t2boom)
            if self.archetype == 't2boom' and has_t2_lab and not t2_facs and m_cur < 250.0:
                continue
            con_def = pal['acon'] if fac.def_name == pal['airlab'] else (pal['vcon'] if fac.def_name == pal['vehlab'] else pal['con'])
            con_cap = 3 if self.archetype in ('t2boom', 'porc', 'balanced') else 2
            if n_t1_con < con_cap and con_def in opts:
                _queue(fac.uid, con_def)
                n_t1_con += 1
                continue
            if fac.def_name == pal['airlab']:
                pool = pal['t1_air']
            elif fac.def_name == pal['vehlab']:
                pool = pal['veh_arty']
            elif self.archetype == 'rush':
                pool = pal['raider']
            elif self.archetype == 'porc':
                pool = pal['porc_army']
            elif self.archetype == 'arty':
                pool = pal['arty_army']
            else:
                pool = pal['t1_balanced']
            valid_pool = [u for u in pool if u in opts]
            if valid_pool:
                choice = valid_pool[self._prod_idx % len(valid_pool)]
                self._prod_idx += 1
                _queue(fac.uid, choice)

        for fac in t2_facs:
            if len(fac.fac_queue) >= 3:
                continue
            opts = env.build_options_of(fac.def_name)
            t2c = pal['t2acon'] if fac.def_name == pal['t2airlab'] else (pal['t2vcon'] if fac.def_name == pal['t2vehlab'] else pal['t2con'])
            if n_t2_con < 2 and t2c in opts:
                _queue(fac.uid, t2c)
                n_t2_con += 1
                continue
            pool = pal['t2_air'] if fac.def_name == pal['t2airlab'] else (
                pal['t2_veh'] if fac.def_name == pal['t2vehlab'] else pal['t2_bot']
            )
            valid_pool = [u for u in pool if u in opts]
            if valid_pool:
                choice = valid_pool[self._prod_idx % len(valid_pool)]
                self._prod_idx += 1
                _queue(fac.uid, choice)

        # 3. Army Rally & Wave Attacks (every 5s)
        if frame % 150 == 0:
            combat_units = [u for u in own if u.build >= 1.0 and env.unit_is_combat_mobile(u.def_name)]
            if len(combat_units) >= self._attack_wave_min:
                # Attack nearest enemy unit or enemy base
                if enemies:
                    tgt = min(enemies, key=lambda e: math.hypot(e.x - mid_x, e.z - mid_z))
                    ax, az = tgt.x, tgt.z
                else:
                    ax, az = enemy_x, enemy_z
                cmd = CMD_FIGHT
                orders.append({'command': cmd, 'units': [u.uid for u in combat_units], 'point': [ax, az]})
            elif combat_units:
                # Stage defensively between own base and center
                sx = start_x + (mid_x - start_x) * 0.65
                sz = start_z + (mid_z - start_z) * 0.65
                idle_c = [u.uid for u in combat_units if math.hypot(u.x - start_x, u.z - start_z) < 420.0]
                if idle_c:
                    orders.append({'command': CMD_FIGHT, 'units': idle_c, 'point': [sx, sz]})

        return orders


@dataclass
class ProxyMatchConfig:
    """Configuration for a full-game Tier 2 ``ProxyMatchEnv`` duel."""

    assets_path: str | Path
    maps_json: str | Path | None = None
    map_name: str = 'Ravaged Remake v1.2'
    sides: tuple[str, str] = ('Cortex', 'Armada')
    opponent: str = 'proxy:balanced'   # proxy:rush|porc|arty|t2boom|air|balanced | NullAI | selfplay
    max_frames: int = 36000            # 20 game-minutes default (30 fps)
    cadence: int = 15                  # 2 Hz decision cadence (0.5s/step)
    sim_dt: float = 0.50               # 2 Hz combat tick for fast full-game macro training (~10x faster than 4 Hz at N=1)
    max_units: int = 192               # max simultaneous units across both teams
    device: str = 'cpu'                # 'cpu' is fastest for N=1; 'cuda' for batched
    seed: int = 42
    random_start_positions: bool = True
    game_override: str | None = None   # e.g. 'Beyond All Reason test-32189-2da8472' for descriptor parity
    params: SimParams | None = None


class ProxyMatchEnv:
    """Full-game Tier 2 Eco + Production + Tactical BAR proxy with ``BarEnv``-compatible API."""

    def __init__(
        self,
        config: ProxyMatchConfig,
        *,
        raw_assets: dict[str, Any] | None = None,
        assets_tables: AssetTables | None = None,
    ) -> None:
        self.cfg = config
        self.raw_assets = raw_assets if raw_assets is not None else load_assets(config.assets_path)
        self.assets = assets_tables if assets_tables is not None else AssetTables.from_dict(self.raw_assets, device=config.device)
        self.map_data = load_proxy_map(config.map_name, config.maps_json)
        self.selfplay = str(config.opponent).lower() in ('selfplay', 'self') or str(config.opponent).startswith('praetor:')

        # Build engine-style unit def tables matching LivePolicy.configure_map(map_info)
        self.raw_units: dict[str, dict[str, Any]] = self.raw_assets['units']
        self.name_to_engine_id: dict[str, int] = {}
        self.engine_id_to_name: dict[int, str] = {}
        self.defs_map: dict[int, dict[str, Any]] = {}
        self._build_opts_cache: dict[str, set[str]] = {}
        self._build_defs_table()

        self.sim = GpuProxySim(
            self.assets,
            num_envs=1,
            max_units=int(config.max_units),
            params=config.params or SimParams(),
            enable_econ=False,  # Tier 2 MatchEnv manages full BAR economy/stalls/converters/queues
            seed=int(config.seed),
        )
        # Override sim map size to match current map
        self.sim.map_w, self.sim.map_h = self.map_data.map_size

        self.rng = random.Random(int(config.seed))
        self.frame: int = 0
        self.next_uid: int = 1
        self.units: dict[int, _UnitState] = {}
        self.wrecks: list[_Wreck] = []
        self.resources: list[list[float]] = [
            [1000.0, 1000.0, 0.0, 0.0, 0.0, 1000.0, 1000.0, 0.0, 0.0, 0.0],
            [1000.0, 1000.0, 0.0, 0.0, 0.0, 1000.0, 1000.0, 0.0, 0.0, 0.0],
        ]
        self.wind: float = 0.5 * (self.map_data.wind_min + self.map_data.wind_max)
        self.start_pos: list[tuple[float, float]] = [(512.0, 512.0), (4608.0, 4608.0)]
        self.stats: list[dict[str, float]] = [
            {'damage_dealt': 0.0, 'damage_received': 0.0, 'units_killed': 0.0, 'units_lost': 0.0},
            {'damage_dealt': 0.0, 'damage_received': 0.0, 'units_killed': 0.0, 'units_lost': 0.0},
        ]
        self.feedback: list[list[dict[str, Any]]] = [[], []]
        self.opp_ai: MacroOpponentAI | None = None
        self.done: bool = False
        self.winner: int | None = None
        self.stop_reason: str = 'cap'
        self._last_los = (set(), set())
        self._last_rad = (set(), set())
        self._uid_to_slot: dict[int, int] = {}
        self._free_slots: list[int] = list(range(int(config.max_units) - 1, -1, -1))
        self._stats_dirty: bool = True

    def _build_defs_table(self) -> None:
        raw_weapons = self.raw_assets.get('weapons', {})
        # Pass 1: assign deterministic engine IDs for every unit before resolving buildOptions
        next_fallback_id = 1
        for uname, ud in self.raw_units.items():
            did = int(ud.get('id') or 0)
            if did <= 0:
                while next_fallback_id in self.engine_id_to_name:
                    next_fallback_id += 1
                did = next_fallback_id
                next_fallback_id += 1
            self.name_to_engine_id[uname] = did
            self.engine_id_to_name[did] = uname
            self._build_opts_cache[uname] = set(ud.get('buildOptions') or ())

        # Pass 2: build LivePolicy-compatible UnitDef dict
        for uname, ud in self.raw_units.items():
            did = self.name_to_engine_id[uname]
            # Compute summary weapon list for LivePolicy / threat stats
            max_rng = 0.0
            dps_sum = 0.0
            for m in ud.get('weapons') or ():
                wd = raw_weapons.get(m.get('weapon', ''), {})
                if wd.get('bogus') or wd.get('isShield') or str(wd.get('type', '')).lower() == 'dgun':
                    continue
                r = float(wd.get('range', 0.0))
                max_rng = max(max_rng, r)
                d = float((wd.get('damages') or {}).get('default', 0.0))
                sal = max(1.0, float(wd.get('salvoSize', 1)))
                rel = max(0.05, float(wd.get('reload', 1.0)) + (sal - 1.0) * float(wd.get('salvoDelay', 0.0)))
                dps_sum += d * sal * max(1.0, float(wd.get('projectiles', 1))) / rel
            self.defs_map[did] = {
                'id': did,
                'name': uname,
                'humanName': ud.get('humanName', uname),
                'metalCost': float(ud.get('metalCost', 0.0)),
                'energyCost': float(ud.get('energyCost', 0.0)),
                'buildTime': float(ud.get('buildTime', 1.0)),
                'buildSpeed': float(ud.get('buildSpeed', 0.0)),
                'buildDistance': float(ud.get('buildDistance', 0.0)),
                'health': float(ud.get('health', 1.0)),
                'speed': float(ud.get('speed', 0.0)),
                'xsize': int(ud.get('xsize', 2)),
                'zsize': int(ud.get('zsize', 2)),
                'isBuilding': bool(ud.get('isBuilding', False)),
                'isFactory': bool(ud.get('isFactory', False)),
                'isBuilder': bool(ud.get('isBuilder', False)),
                'isCommander': bool(ud.get('isCommander', False)),
                'canMove': bool(ud.get('canMove', False)),
                'canFly': bool(ud.get('canFly', False)),
                'extractsMetal': float(ud.get('extractsMetal', 0.0)),
                'energyMake': float(ud.get('energyMake', 0.0)),
                'energyUpkeep': float(ud.get('energyUpkeep', 0.0)),
                'windGenerator': float(ud.get('windGenerator', 0.0)),
                'tidalGenerator': float(ud.get('tidalGenerator', 0.0)),
                'metalStorage': float(ud.get('metalStorage', 0.0)),
                'energyStorage': float(ud.get('energyStorage', 0.0)),
                'sightDistance': float(ud.get('losRadius', 400.0)),
                'radarDistance': float(ud.get('radarRadius', 0.0)),
                'techLevel': int(ud.get('techLevel', 1)),
                'maxWeaponRange': max_rng,
                'dps': dps_sum,
                'buildOptions': [
                    int(self.name_to_engine_id[bn])
                    for bn in (ud.get('buildOptions') or ())
                    if bn in self.name_to_engine_id
                ],
            }

    def build_options_of(self, def_name: str) -> set[str]:
        return self._build_opts_cache.get(def_name, set())

    def unit_is_mobile_builder(self, def_name: str) -> bool:
        ud = self.raw_units.get(def_name, {})
        return bool(ud.get('isBuilder') and not ud.get('isFactory') and not ud.get('isBuilding'))

    def unit_is_combat_mobile(self, def_name: str) -> bool:
        ud = self.raw_units.get(def_name, {})
        if ud.get('isBuilding') or ud.get('isCommander') or ud.get('isBuilder'):
            return False
        return bool(ud.get('weapons'))

    def _map_info_dict(self) -> dict[str, Any]:
        meta = self.raw_assets.get('meta', {})
        if self.cfg.game_override:
            g_str = self.cfg.game_override
            if ' test-' in g_str:
                g_name, _, g_ver = g_str.partition(' test-')
                g_ver = 'test-' + g_ver
            else:
                g_name, g_ver = g_str, ''
        else:
            g_name = str(meta.get('game', 'Beyond All Reason'))
            g_ver = str(meta.get('game_version', ''))
        # BarGym / LivePolicy metal_spots() expects 16-elmo metal-map grid cells [ix, iz, richness]
        metal_cells = [
            [int(round((float(sp['x']) - 8.0) / 16.0)), int(round((float(sp['z']) - 8.0) / 16.0)), float(sp['metal'])]
            for sp in self.map_data.metal
        ]
        return {
            'game': g_name,
            'game_version': g_ver,
            'map': self.map_data.name,
            'map_size': list(self.map_data.map_size),
            'defs': self.defs_map,
            'metal': metal_cells,
            'wind_min': self.map_data.wind_min,
            'wind_max': self.map_data.wind_max,
            'tidal': self.map_data.tidal,
        }

    def _spawn_unit(
        self,
        def_name: str,
        team: int,
        x: float,
        z: float,
        *,
        build: float = 1.0,
        spot_idx: int = -1,
    ) -> _UnitState | None:
        if def_name not in self.raw_units or not self._free_slots:
            return None
        ud = self.raw_units[def_name]
        mx, mz = self.map_data.map_size
        x = max(48.0, min(mx - 48.0, float(x)))
        z = max(48.0, min(mz - 48.0, float(z)))
        max_hp = max(1.0, float(ud.get('health', 100.0)))
        hp = max_hp if build >= 1.0 else max(1.0, max_hp * max(0.05, build))
        uid = self.next_uid
        self.next_uid += 1
        slot = self._free_slots.pop()
        self._uid_to_slot[uid] = slot
        self._stats_dirty = True
        st = STANCE_HOLD if ud.get('isBuilding') else STANCE_FIGHT
        ex, ez = self.start_pos[1 - team]
        u = _UnitState(
            uid=uid,
            def_name=def_name,
            def_id=self.name_to_engine_id[def_name],
            asset_id=self.assets.name_to_id.get(def_name, 0),
            team=team,
            x=x,
            z=z,
            hp=hp,
            max_hp=max_hp,
            build=float(build),
            stance=st,
            order_x=x,
            order_z=z,
            spot_idx=spot_idx,
            rally_x=0.5 * (x + ex),
            rally_z=0.5 * (z + ez),
        )
        self.units[uid] = u
        self.sim.def_id[0, slot] = u.asset_id
        self.sim.team[0, slot] = team
        self.sim.alive[0, slot] = True
        self.sim.pos[0, slot, 0] = x
        self.sim.pos[0, slot, 1] = z
        self.sim.vel[0, slot, :] = 0.0
        self.sim.hp[0, slot] = hp
        self.sim.max_hp[0, slot] = max_hp
        self.sim.reload_cd[0, slot, :] = 0.0
        self.sim.pending_dmg[0, :, slot] = 0.0
        self.sim.pending_para[0, :, slot] = 0.0
        return u

    def _remove_unit(self, uid: int) -> None:
        if uid in self.units:
            del self.units[uid]
        slot = self._uid_to_slot.pop(uid, None)
        if slot is not None:
            self.sim.alive[0, slot] = False
            self.sim.def_id[0, slot] = 0
            self.sim.pending_dmg[0, :, slot] = 0.0
            self._free_slots.append(slot)
            self._stats_dirty = True

    def _nearest_spot(self, x: float, z: float, max_dist: float = 150.0) -> tuple[int, float, float]:
        best_i, best_d = -1, max_dist
        bx, bz = x, z
        for i, sp in enumerate(self.map_data.metal):
            d = math.hypot(sp['x'] - x, sp['z'] - z)
            if d < best_d:
                best_d, best_i, bx, bz = d, i, float(sp['x']), float(sp['z'])
        return best_i, bx, bz

    def _apply_team_orders(self, team: int, action: Any) -> None:
        orders, _, quit_flag = normalize_orders(action)
        if quit_flag:
            self.done = True
            self.stop_reason = 'quit'
            return
        fb_list = self.feedback[team]
        fb_list.clear()
        for o in orders:
            oid = o.get('id', '-')
            cmd = int(o['command'])
            opts = int(o.get('options', 0))
            rep = max(1, int(o.get('repeat', 1)))
            params = o.get('params') or []
            mode = o.get('mode', 'none')
            ok_any = False

            for uid in o['units']:
                u = self.units.get(int(uid))
                if u is None or u.team != team or u.build < 1.0:
                    continue
                ud = self.raw_units[u.def_name]
                if cmd < 0:
                    bname = self.engine_id_to_name.get(-cmd)
                    if not bname or bname not in self._build_opts_cache.get(u.def_name, ()):
                        continue
                    if ud.get('isFactory'):
                        # Cancel/remove when right-click/cancel options set (16, 48, 128, 160)
                        if opts & (16 | 128):
                            for _ in range(rep):
                                if bname in u.fac_queue:
                                    idx_r = len(u.fac_queue) - 1 - u.fac_queue[::-1].index(bname)
                                    u.fac_queue.pop(idx_r)
                                    if idx_r == 0:
                                        u.fac_prog = 0.0
                        else:
                            for _ in range(min(rep, 20)):
                                if len(u.fac_queue) < 40:
                                    if opts & 1:  # INSERT_AFTER / priority front
                                        u.fac_queue.insert(0, bname)
                                    else:
                                        u.fac_queue.append(bname)
                        ok_any = True
                    elif ud.get('isBuilder') and len(params) >= 2:
                        tx = float(params[0])
                        tz = float(params[2] if len(params) >= 3 else params[1])
                        if not (opts & 32):  # non-shift replaces current build queue
                            u.con_queue.clear()
                            u.active_proj_uid = -1
                        if opts & 1:
                            u.con_queue.insert(0, (cmd, bname, tx, tz, -1))
                        else:
                            u.con_queue.append((cmd, bname, tx, tz, -1))
                        u.cmd, u.p1, u.p2, u.p3 = cmd, tx, 0.0, tz
                        u.stance, u.order_x, u.order_z = STANCE_MOVE, tx, tz
                        ok_any = True
                elif cmd == CMD_STOP:
                    u.con_queue.clear()
                    u.active_proj_uid = -1
                    u.cmd = 0
                    u.stance = STANCE_HOLD
                    u.order_x, u.order_z = u.x, u.z
                    ok_any = True
                elif cmd in (CMD_MOVE, CMD_FIGHT, CMD_PATROL, CMD_ATTACK):
                    if ud.get('isFactory') and len(params) >= 2:
                        u.rally_x = float(params[0])
                        u.rally_z = float(params[2] if len(params) >= 3 else params[1])
                        ok_any = True
                        continue
                    if not ud.get('isBuilding'):
                        u.con_queue.clear()
                        u.active_proj_uid = -1
                        if mode == 'unit' and params:
                            tgt = self.units.get(int(params[0]))
                            if tgt is not None:
                                tx, tz = tgt.x, tgt.z
                                u.cmd, u.p1, u.p2, u.p3 = cmd, float(tgt.uid), 0.0, 0.0
                                u.stance = STANCE_FIGHT if cmd != CMD_MOVE else STANCE_MOVE
                                u.order_x, u.order_z = tx, tz
                                ok_any = True
                        elif len(params) >= 2:
                            tx = float(params[0])
                            tz = float(params[2] if len(params) >= 3 else params[1])
                            u.cmd, u.p1, u.p2, u.p3 = cmd, tx, 0.0, tz
                            u.stance = STANCE_MOVE if cmd == CMD_MOVE else STANCE_FIGHT
                            u.order_x, u.order_z = tx, tz
                            ok_any = True
                elif cmd in (CMD_GUARD, CMD_REPAIR) and params:
                    tgt = self.units.get(int(params[0]))
                    if tgt is not None and tgt.team == team:
                        u.con_queue.clear()
                        u.active_proj_uid = -1
                        u.con_queue.append((cmd, '', tgt.x, tgt.z, tgt.uid))
                        u.cmd, u.p1 = cmd, float(tgt.uid)
                        u.stance, u.order_x, u.order_z = STANCE_MOVE, tgt.x, tgt.z
                        ok_any = True
                elif cmd == CMD_RECLAIM:
                    tx = float(params[0]) if len(params) >= 2 else u.x
                    tz = float(params[2] if len(params) >= 3 else (params[1] if len(params) >= 2 else u.z))
                    u.con_queue.clear()
                    u.con_queue.append((CMD_RECLAIM, '', tx, tz, -1))
                    u.cmd, u.p1, u.p3 = CMD_RECLAIM, tx, tz
                    u.stance, u.order_x, u.order_z = STANCE_MOVE, tx, tz
                    ok_any = True
                elif cmd == CMD_SET_TARGET and params:
                    tgt = self.units.get(int(params[0]))
                    if tgt is not None:
                        u.cmd, u.p1 = cmd, float(tgt.uid)
                        ok_any = True

            fb_list.append({'id': oid, 'status': 'ok' if ok_any else 'rejected', 'reason': '' if ok_any else 'invalid'})

    def _step_economy_and_production(self, dt: float) -> None:
        """Advance exact BAR resource generation, construction, nano assist, factory queues, and stall math."""
        # Smooth wind drift within [wind_min, wind_max]
        w_lo, w_hi = self.map_data.wind_min, self.map_data.wind_max
        if w_hi > w_lo:
            self.wind = max(w_lo, min(w_hi, self.wind + self.rng.uniform(-0.35, 0.35) * dt))

        # Index buildings & units by team
        by_team: list[list[_UnitState]] = [[], []]
        for u in self.units.values():
            by_team[u.team].append(u)

        for t in (0, 1):
            t_units = by_team[t]
            m_stor = 500.0
            e_stor = 500.0
            m_inc = 0.0
            e_inc = 0.0
            e_upkeep_fixed = 0.0
            conv_cap: list[tuple[float, float]] = []

            for u in t_units:
                if u.build < 1.0:
                    continue
                ud = self.raw_units[u.def_name]
                m_stor += float(ud.get('metalStorage', 0.0))
                e_stor += float(ud.get('energyStorage', 0.0))
                m_inc += float(ud.get('metalMake', 0.0))
                emk = float(ud.get('energyMake', 0.0))
                eup = float(ud.get('energyUpkeep', 0.0))
                if eup < 0.0:
                    e_inc += -eup
                else:
                    e_upkeep_fixed += eup
                e_inc += emk
                wg = float(ud.get('windGenerator', 0.0))
                if wg > 0.0:
                    e_inc += min(wg, self.wind)
                tg = float(ud.get('tidalGenerator', 0.0))
                if tg > 0.0:
                    e_inc += tg * self.map_data.tidal
                xm = float(ud.get('extractsMetal', 0.0))
                if xm > 0.0 and 0 <= u.spot_idx < len(self.map_data.metal):
                    m_inc += xm * float(self.map_data.metal[u.spot_idx]['metal'])
                if u.def_name in _CONVERTER_SPEC:
                    conv_cap.append(_CONVERTER_SPEC[u.def_name])

            m_cur = self.resources[t][0]
            e_cur = self.resources[t][5]

            # Energy converters run automatically when energy > 65% of storage
            conv_e_used = 0.0
            conv_m_made = 0.0
            if conv_cap and e_cur > 0.65 * e_stor:
                avail_e = max(0.0, (e_cur - 0.65 * e_stor) / max(dt, 0.05) + max(0.0, e_inc - e_upkeep_fixed))
                for e_req, m_out in conv_cap:
                    if avail_e >= e_req:
                        avail_e -= e_req
                        conv_e_used += e_req
                        conv_m_made += m_out
            m_inc += conv_m_made

            # Gather build power contributions onto (a) unfinished buildings, (b) active factories
            bldg_bp: dict[int, float] = {}   # target building uid -> total buildSpeed
            fac_bp: dict[int, float] = {}    # target factory uid -> total buildSpeed
            reclaim_m = 0.0

            unfinished = [u for u in t_units if u.build < 1.0]
            factories_active = [u for u in t_units if u.build >= 1.0 and self.raw_units[u.def_name].get('isFactory') and u.fac_queue]

            for f in factories_active:
                fac_bp[f.uid] = fac_bp.get(f.uid, 0.0) + max(1.0, float(self.raw_units[f.def_name].get('buildSpeed', 150.0)))

            # Nano turrets (stationary builders) automatically assist unfinished buildings, then active factories
            for u in t_units:
                if u.build < 1.0:
                    continue
                ud = self.raw_units[u.def_name]
                if not ud.get('isBuilder') or ud.get('isFactory'):
                    continue
                bp = float(ud.get('buildSpeed', 0.0))
                if bp <= 0.0:
                    continue
                bdist = max(160.0, float(ud.get('buildDistance', 160.0)))

                if ud.get('isBuilding'):  # Nano turret
                    assisted = False
                    for proj in unfinished:
                        if math.hypot(proj.x - u.x, proj.z - u.z) <= bdist + 40.0:
                            bldg_bp[proj.uid] = bldg_bp.get(proj.uid, 0.0) + bp
                            assisted = True
                            break
                    if not assisted:
                        for f in factories_active:
                            if math.hypot(f.x - u.x, f.z - u.z) <= bdist + 80.0:
                                fac_bp[f.uid] = fac_bp.get(f.uid, 0.0) + bp
                                assisted = True
                                break
                    continue

                # Mobile constructor / commander
                # 1) Continue active building project if still unfinished
                if u.active_proj_uid >= 0:
                    proj = self.units.get(u.active_proj_uid)
                    if proj is None or proj.build >= 1.0 or proj.team != t:
                        u.active_proj_uid = -1
                    else:
                        d_p = math.hypot(proj.x - u.x, proj.z - u.z)
                        if d_p <= bdist + 48.0:
                            u.stance = STANCE_HOLD
                            bldg_bp[proj.uid] = bldg_bp.get(proj.uid, 0.0) + bp
                            continue
                        else:
                            u.stance, u.order_x, u.order_z = STANCE_MOVE, proj.x, proj.z
                            continue

                # 2) Process head of constructor queue
                if u.con_queue:
                    qcmd, bname, tx, tz, tuid = u.con_queue[0]
                    if qcmd < 0:
                        # Snap mex/moho onto nearest metal spot
                        spot_idx = -1
                        if float(self.raw_units.get(bname, {}).get('extractsMetal', 0.0)) > 0.0:
                            spot_idx, sx, sz = self._nearest_spot(tx, tz, max_dist=150.0)
                            if spot_idx >= 0:
                                tx, tz = sx, sz
                            # Check if spot already occupied by same-or-higher tier extractor
                            occ = [o for o in self.units.values() if o.spot_idx == spot_idx] if spot_idx >= 0 else []
                            if occ:
                                is_moho = 'moho' in bname
                                if any(o.team != t or (not is_moho) or ('moho' in o.def_name) for o in occ):
                                    u.con_queue.pop(0)
                                    continue
                                # Upgrading T1 mex -> T2 moho: reclaim/remove T1 mex once in build range
                        d_t = math.hypot(tx - u.x, tz - u.z)
                        if d_t <= bdist + 48.0:
                            if spot_idx >= 0 and 'moho' in bname:
                                for old_uid in [o.uid for o in self.units.values() if o.spot_idx == spot_idx and o.team == t and 'moho' not in o.def_name]:
                                    self._remove_unit(old_uid)
                            proj = self._spawn_unit(bname, t, tx, tz, build=0.01, spot_idx=spot_idx)
                            u.con_queue.pop(0)
                            if proj is not None:
                                u.active_proj_uid = proj.uid
                                u.stance = STANCE_HOLD
                                bldg_bp[proj.uid] = bldg_bp.get(proj.uid, 0.0) + bp
                        else:
                            u.stance, u.order_x, u.order_z = STANCE_MOVE, tx, tz
                    elif qcmd in (CMD_GUARD, CMD_REPAIR):
                        tgt = self.units.get(tuid)
                        if tgt is None or tgt.team != t:
                            u.con_queue.pop(0)
                        else:
                            d_t = math.hypot(tgt.x - u.x, tgt.z - u.z)
                            if d_t <= bdist + 64.0:
                                u.stance = STANCE_HOLD
                                if tgt.build < 1.0:
                                    bldg_bp[tgt.uid] = bldg_bp.get(tgt.uid, 0.0) + bp
                                elif tgt.uid in fac_bp:
                                    fac_bp[tgt.uid] += bp
                                elif tgt.active_proj_uid >= 0 and tgt.active_proj_uid in self.units:
                                    bldg_bp[tgt.active_proj_uid] = bldg_bp.get(tgt.active_proj_uid, 0.0) + bp
                                elif tgt.hp < tgt.max_hp:
                                    tgt.hp = min(tgt.max_hp, tgt.hp + bp * 0.4 * dt)
                            else:
                                u.stance, u.order_x, u.order_z = STANCE_MOVE, tgt.x, tgt.z
                    elif qcmd == CMD_RECLAIM:
                        # Reclaim nearest wreck within range
                        if self.wrecks:
                            w = min(self.wrecks, key=lambda wk: math.hypot(wk.x - u.x, wk.z - u.z))
                            if math.hypot(w.x - u.x, w.z - u.z) <= bdist + 60.0:
                                take = min(w.metal, (bp / 10.0) * dt)
                                w.metal -= take
                                reclaim_m += take
                                u.stance = STANCE_HOLD
                                if w.metal <= 1.0:
                                    self.wrecks.remove(w)
                            else:
                                u.stance, u.order_x, u.order_z = STANCE_MOVE, w.x, w.z
                        else:
                            u.con_queue.pop(0)

            # Compute total metal & energy pull across all active projects (exact Spring formula)
            m_pull = 0.0
            e_pull = e_upkeep_fixed + conv_e_used
            bldg_pulls: list[tuple[_UnitState, float, float, float]] = []
            for puid, bp in bldg_bp.items():
                proj = self.units.get(puid)
                if proj is None or proj.build >= 1.0:
                    continue
                pud = self.raw_units[proj.def_name]
                bt = max(1.0, float(pud.get('buildTime', 100.0)))
                rate = bp / bt
                mp = float(pud.get('metalCost', 0.0)) * rate
                ep = float(pud.get('energyCost', 0.0)) * rate
                m_pull += mp
                e_pull += ep
                bldg_pulls.append((proj, rate, mp, ep))

            fac_pulls: list[tuple[_UnitState, str, float, float, float]] = []
            for fuid, bp in fac_bp.items():
                fac = self.units.get(fuid)
                if fac is None or not fac.fac_queue:
                    continue
                bname = fac.fac_queue[0]
                bud = self.raw_units.get(bname)
                if not bud:
                    fac.fac_queue.pop(0)
                    continue
                bt = max(1.0, float(bud.get('buildTime', 100.0)))
                rate = bp / bt
                mp = float(bud.get('metalCost', 0.0)) * rate
                ep = float(bud.get('energyCost', 0.0)) * rate
                m_pull += mp
                e_pull += ep
                fac_pulls.append((fac, bname, rate, mp, ep))

            # Exact Spring stall scaling
            m_avail = m_cur + m_inc * dt + reclaim_m
            e_avail = e_cur + e_inc * dt - (e_upkeep_fixed + conv_e_used) * dt
            build_e_pull = max(0.0, e_pull - (e_upkeep_fixed + conv_e_used))
            m_scale = min(1.0, max(0.0, m_avail) / max(1e-6, m_pull * dt)) if m_pull > 0.0 else 1.0
            e_scale = min(1.0, max(0.0, e_avail) / max(1e-6, build_e_pull * dt)) if build_e_pull > 0.0 else 1.0
            stall = min(m_scale, e_scale)

            # Advance building construction
            for proj, rate, mp, ep in bldg_pulls:
                dprog = rate * dt * stall
                proj.build = min(1.0, proj.build + dprog)
                proj.hp = min(proj.max_hp, proj.hp + proj.max_hp * dprog)

            # Advance factory production
            for fac, bname, rate, mp, ep in fac_pulls:
                fac.fac_prog += rate * dt * stall
                if fac.fac_prog >= 1.0:
                    fac.fac_prog = 0.0
                    built_name = fac.fac_queue.pop(0)
                    if fac.fac_repeat:
                        fac.fac_queue.append(built_name)
                    ang = self.rng.uniform(-0.8, 0.8) + math.atan2(fac.rally_z - fac.z, fac.rally_x - fac.x)
                    sx = fac.x + math.cos(ang) * 72.0
                    sz = fac.z + math.sin(ang) * 72.0
                    child = self._spawn_unit(built_name, t, sx, sz, build=1.0)
                    if child is not None and not self.raw_units[built_name].get('isBuilder'):
                        child.stance = STANCE_FIGHT
                        child.order_x, child.order_z = fac.rally_x, fac.rally_z

            # Update resource banks & telemetry
            m_exp = m_pull * stall
            e_exp = e_upkeep_fixed + conv_e_used + build_e_pull * stall
            m_cur = max(0.0, min(m_stor, m_cur + (m_inc - m_exp) * dt + reclaim_m))
            e_cur = max(0.0, min(e_stor, e_cur + (e_inc - e_exp) * dt))
            self.resources[t] = [m_cur, m_stor, m_pull, m_inc + reclaim_m / max(dt, 0.05), m_exp, e_cur, e_stor, e_pull, e_inc, e_exp]

    def _step_combat(self, dt: float) -> None:
        """Step persistent-slot ``GpuProxySim`` for 1 validated combat+movement tick (preserves reload_cd & pending_dmg)."""
        if not self.units:
            return
        if self._stats_dirty:
            self.sim._refresh_cached_stats()
            self._stats_dirty = False

        # Push mutable stance/order_pos/hp/unfinished-stun into persistent slots
        for u in self.units.values():
            sl = self._uid_to_slot[u.uid]
            self.sim.hp[0, sl] = u.hp
            self.sim.stance[0, sl] = u.stance if u.build >= 1.0 else STANCE_HOLD
            self.sim.order_pos[0, sl, 0] = u.order_x
            self.sim.order_pos[0, sl, 1] = u.order_z
            if u.build < 1.0:
                self.sim.para_hp[0, sl] = u.max_hp * 1.15

        self.sim.done.zero_()
        self.sim.dmg_dealt.zero_()
        self.sim.step_tick(dt=dt, max_time_s=99999.0, stalemate_s=99999.0)

        new_pos = self.sim.pos[0].cpu().numpy()
        new_hp = self.sim.hp[0].cpu().numpy()
        new_alive = self.sim.alive[0].cpu().numpy()
        d0 = float(self.sim.dmg_dealt[0, 0].item())
        d1 = float(self.sim.dmg_dealt[0, 1].item())
        self.stats[0]['damage_dealt'] += d0
        self.stats[1]['damage_received'] += d0
        self.stats[1]['damage_dealt'] += d1
        self.stats[0]['damage_received'] += d1

        in_los, in_rad = self.sim.fog_of_war_masks()
        los0 = in_los[0, 0].cpu().numpy()
        los1 = in_los[0, 1].cpu().numpy()
        rad0 = in_rad[0, 0].cpu().numpy()
        rad1 = in_rad[0, 1].cpu().numpy()

        los_sets: tuple[set[int], set[int]] = (set(), set())
        rad_sets: tuple[set[int], set[int]] = (set(), set())
        dead_uids: list[int] = []

        for u in self.units.values():
            sl = self._uid_to_slot[u.uid]
            if not new_alive[sl]:
                dead_uids.append(u.uid)
            else:
                if not self.raw_units[u.def_name].get('isBuilding'):
                    u.x = float(new_pos[sl, 0])
                    u.z = float(new_pos[sl, 1])
                u.hp = float(new_hp[sl])
                if los0[sl]:
                    los_sets[0].add(u.uid)
                if los1[sl]:
                    los_sets[1].add(u.uid)
                if rad0[sl]:
                    rad_sets[0].add(u.uid)
                if rad1[sl]:
                    rad_sets[1].add(u.uid)

        for uid in dead_uids:
            u = self.units[uid]
            self.stats[u.team]['units_lost'] += 1.0
            self.stats[1 - u.team]['units_killed'] += 1.0
            wm = float(self.raw_units[u.def_name].get('wreckMetal', 0.0))
            if wm > 5.0 and len(self.wrecks) < 256:
                self.wrecks.append(_Wreck(u.x, u.z, wm))
            self._remove_unit(uid)
        self._last_los = los_sets
        self._last_rad = rad_sets

    def _build_obs(self, seat: int) -> dict[str, Any]:
        mx, mz = self.map_data.map_size
        los_set = self._last_los[seat]
        rad_set = self._last_rad[seat]
        units_out: list[dict[str, Any]] = []
        for u in self.units.values():
            if u.team == seat:
                rel, los_bits = 0, 1
            elif u.uid in los_set:
                rel, los_bits = 2, 1
            elif u.uid in rad_set:
                rel, los_bits = 3, 2
            else:
                continue
            qlen = len(u.fac_queue) if self.raw_units[u.def_name].get('isFactory') else len(u.con_queue)
            units_out.append({
                'id': u.uid,
                'def': u.def_id if rel != 3 else 0,
                'team': u.team,
                'x': round(u.x, 1),
                'z': round(u.z, 1),
                'y': 0.0,
                'heading': 0,
                'vx': 0.0,
                'vz': 0.0,
                'hp': int(round(u.hp)) if rel != 3 else -1,
                'maxhp': int(round(u.max_hp)) if rel != 3 else -1,
                'build': round(u.build, 3),
                'para': 0,
                'cmd': u.cmd if rel == 0 else 0,
                'p1': int(round(u.p1)) if rel == 0 else 0,
                'p2': int(round(u.p2)) if rel == 0 else 0,
                'p3': int(round(u.p3)) if rel == 0 else 0,
                'qlen': qlen if rel == 0 else 0,
                'rel': rel,
                'los': los_bits,
            })
        return {
            'frame': self.frame,
            'map': self.map_data.name,
            'map_size': [mx, mz],
            'team': seat,
            'ally': seat,
            'players': [
                {'team': 0, 'ally': 0, 'x': self.start_pos[0][0], 'z': self.start_pos[0][1], 'faction': self.cfg.sides[0]},
                {'team': 1, 'ally': 1, 'x': self.start_pos[1][0], 'z': self.start_pos[1][1], 'faction': self.cfg.sides[1]},
            ],
            'wind': round(self.wind, 2),
            'resources': [round(v, 2) for v in self.resources[seat]],
            'units': units_out,
            'stats': dict(self.stats[seat]),
            'feedback': list(self.feedback[seat]),
            'paused': False,
            'spectator': False,
        }

    def reset(self, *, seed: int | None = None) -> tuple[Any, dict[str, Any]]:
        s = int(seed) if seed is not None else int(self.cfg.seed)
        self.rng = random.Random(s)
        self.frame = 0
        self.next_uid = 1
        self.units.clear()
        self.wrecks.clear()
        self._uid_to_slot.clear()
        self._free_slots = list(range(int(self.cfg.max_units) - 1, -1, -1))
        self._stats_dirty = True
        self.sim.alive.zero_()
        self.sim.def_id.zero_()
        self.sim.para_hp.zero_()
        self.sim.pending_dmg.zero_()
        self.sim.pending_para.zero_()
        self.sim.pending_team_dmg.zero_()
        self.sim._step_counter = 0
        self.resources = [
            [1000.0, 1000.0, 0.0, 0.0, 0.0, 1000.0, 1000.0, 0.0, 0.0, 0.0],
            [1000.0, 1000.0, 0.0, 0.0, 0.0, 1000.0, 1000.0, 0.0, 0.0, 0.0],
        ]
        self.wind = self.rng.uniform(self.map_data.wind_min, self.map_data.wind_max)
        self.stats = [
            {'damage_dealt': 0.0, 'damage_received': 0.0, 'units_killed': 0.0, 'units_lost': 0.0},
            {'damage_dealt': 0.0, 'damage_received': 0.0, 'units_killed': 0.0, 'units_lost': 0.0},
        ]
        self.feedback = [[], []]
        self.done = False
        self.winner = None
        self.stop_reason = 'cap'

        swapped = bool(self.cfg.random_start_positions and (s % 2 == 1))
        p0, p1 = self.map_data.start_positions(seed=s, swapped=swapped)
        self.start_pos = [p0, p1]
        for t in (0, 1):
            fac = self.cfg.sides[t].lower()
            com_name = 'armcom' if fac.startswith('arm') else ('legcom' if fac.startswith('leg') else 'corcom')
            self._spawn_unit(com_name, t, self.start_pos[t][0], self.start_pos[t][1], build=1.0)

        if not self.selfplay:
            self.opp_ai = MacroOpponentAI(1, self.cfg.sides[1], self.cfg.opponent, self.map_data, seed=s + 13)
        else:
            self.opp_ai = None

        self._last_los = ({u.uid for u in self.units.values() if u.team == 0}, {u.uid for u in self.units.values() if u.team == 1})
        self._last_rad = (set(), set())

        info = {'map_info': self._map_info_dict(), 'frame': 0, 'won': None, 'stop': None}
        obs: Any = {0: self._build_obs(0), 1: self._build_obs(1)} if self.selfplay else self._build_obs(0)
        return obs, info

    def step(self, action: Any = None) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        if self.done:
            obs: Any = {0: self._build_obs(0), 1: self._build_obs(1)} if self.selfplay else self._build_obs(0)
            return obs, 0.0, True, False, {'frame': self.frame, 'won': self.winner == 0 if self.winner is not None else None, 'stop': self.stop_reason}

        if self.selfplay and isinstance(action, dict) and (0 in action or 1 in action):
            self._apply_team_orders(0, action.get(0))
            self._apply_team_orders(1, action.get(1))
        else:
            self._apply_team_orders(0, action)
            if self.opp_ai is not None and not self.done:
                self._apply_team_orders(1, self.opp_ai.choose_orders(self))

        # Advance 1 decision step (cadence frames = 0.5s at 2 Hz)
        step_s = self.cfg.cadence / 30.0
        n_ticks = max(1, int(round(step_s / self.cfg.sim_dt)))
        dt = step_s / n_ticks
        for _ in range(n_ticks):
            if self.done:
                break
            self._step_economy_and_production(dt)
            self._step_combat(dt)
        self.frame += int(self.cfg.cadence)

        # Check BAR elimination / commander-dead win condition (matches deathmode=com / elim)
        c0 = sum(1 for u in self.units.values() if u.team == 0)
        c1 = sum(1 for u in self.units.values() if u.team == 1)
        com0 = any(u.team == 0 and self.raw_units[u.def_name].get('isCommander') for u in self.units.values())
        com1 = any(u.team == 1 and self.raw_units[u.def_name].get('isCommander') for u in self.units.values())

        terminated = False
        truncated = False
        if self.done:
            terminated = True
        elif (not com0 or c0 == 0) and (not com1 or c1 == 0):
            self.done, terminated, self.winner, self.stop_reason = True, True, None, 'mutual'
        elif not com1 or c1 == 0:
            self.done, terminated, self.winner, self.stop_reason = True, True, 0, 'enemy_eliminated'
        elif not com0 or c0 == 0:
            self.done, terminated, self.winner, self.stop_reason = True, True, 1, 'team_eliminated'
        elif self.frame >= self.cfg.max_frames:
            self.done, truncated, self.winner, self.stop_reason = True, True, None, 'cap'

        won = None if self.winner is None else (self.winner == 0)
        rew = 1.0 if won is True else (-1.0 if won is False else 0.0)
        info = {'frame': self.frame, 'won': won, 'stop': self.stop_reason}
        obs = {0: self._build_obs(0), 1: self._build_obs(1)} if self.selfplay else self._build_obs(0)
        return obs, rew, terminated, truncated, info

    def close(self) -> None:
        pass

    def __enter__(self) -> 'ProxyMatchEnv':
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()
