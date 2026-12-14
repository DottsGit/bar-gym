"""GPU-vectorized Beyond All Reason (BAR) proxy simulator in pure PyTorch.

Simulates ``N`` parallel games (each up to ``M`` active units) simultaneously on CUDA (or CPU)
using ~15–80 KB of state memory per game — a ~50,000x–300,000x memory reduction vs
``spring-headless`` — while modeling the core BAR mechanics that govern unit matchups,
tactics, positioning, target prioritization, and economy:

  1. Exact post-``unitdefs_post.lua`` multi-weapon mounts (up to 3/unit) and armor-class
     damage matrices + ``onlyTargetCategory`` domain filtering (ground / air / sub).
  2. Soft footprint collision separation so armies spread into realistic firing concaves.
  3. Terrain elevation & slope speed penalties plus ``heightMod`` high-ground range bonus.
  4. Analytical projectile travel-time & lateral-velocity dodge model (beams instant-hit;
     plasma/artillery miss fast perpendicular raiders; guided missiles track).
  5. Vectorized Spring-style linear AoE splash falloff (``areaOfEffect`` + ``edgeEffectiveness``)
     via zero-extra-distance ``dmat.gather``.
  6. Discrete per-weapon reload timers, burst/salvo damage, auto-heal, and Commander death blasts.
  7. Optional full-game economy (metal extractors, solar/wind/tidal, stall scaling) and
     LOS/radar fog-of-war observation extraction.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Sequence

import numpy as np
import torch

from bar_gym.proxy.assets import AssetTables, MAX_WEAPON_MOUNTS, WEAPON_TYPE_IDS

STANCE_HOLD = 0
STANCE_FIGHT = 1
STANCE_RUSH = 2
STANCE_MOVE = 3

STANCE_FROM_NAME: dict[str, int] = {
    'hold': STANCE_HOLD,
    'fight': STANCE_FIGHT,
    'rush': STANCE_RUSH,
    'move': STANCE_MOVE,
}


@dataclass
class SimParams:
    """Interpretable physical calibration parameters for the GPU proxy simulator."""

    arty_dodge_k: float = 0.55         # miss factor for high-arc / long-range artillery vs moving targets
    rocket_dodge_k: float = 0.29       # miss factor for unguided slow rockets (Storm, Rocko)
    cannon_dodge_k: float = 0.25       # miss factor for direct-fire plasma/tank cannons (Hammer, Stumpy, Bull)
    laser_dodge_k: float = 0.044       # miss factor for fast laser bolts / EMG
    missile_dodge_k: float = 0.12      # miss factor for guided homing missiles (AA, Fighters)
    accuracy_k: float = 0.377          # multiplier on WeaponDef accuracy + sprayAngle spread
    aoe_scale: float = 1.202           # effective AoE splash radius scale
    aoe_fpr_k: float = 1.00            # fraction of victim footprint subtracted for splash surface distance
    sep_strength: float = 1.6          # soft footprint repulsion strength (elmos/s per elmo overlap)
    fight_standoff: float = 0.884      # fraction of weapon range where FIGHT units stop advancing
    rush_standoff: float = 0.30        # fraction of weapon range where RUSH units stop advancing
    fight_leash_k: float = 1.11        # Spring movestate=1 maneuver leash multiplier on weapon range
    turn_lag_k: float = 0.20           # turn-rate speed/engagement damping on sharp turns
    air_uptime: float = 0.664          # firing duty cycle for fixed-wing aircraft (fighters/bombers)
    nose_cone_eff: float = 0.540       # extra uptime multiplier for narrow forward nose-gun aircraft (maxAngleDif > 0.5)
    gunship_uptime: float = 0.95       # firing duty cycle for hoverAttack gunships
    high_ground_k: float = 1.0         # multiplier on ballistic elevation range boost
    building_eff: float = 1.05         # static defense engagement efficiency (no movement jostle)
    focus_noise: float = 0.081         # fractional distance jitter for realistic target spread
    radar_hit_scale: float = 0.58      # hit-rate multiplier when firing at radar-only targets outside LOS
    cluster_eff: float = 0.70          # effective capture fraction for cluster submunitions
    napalm_eff: float = 0.45           # effective burn-time fraction for area-on-hit napalm/acid DoT
    crowd_block_k: float = 0.15        # line-of-fire blocking damping from dense close allies (avoidFriendly)
    flight_delay_k: float = 1.0        # multiplier on in-flight projectile travel delay (1.0 = exact Spring t_flight)
    tme_k: float = 0.70                # multiplier on Spring targetMoveError aim lag vs fast targets (e.g. corbw)
    commander_dgun_dps: float = 0.0    # optional auto-dgun bonus (0 for pure auto-attack truth)

    def to_dict(self) -> dict[str, float]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> 'SimParams':
        valid = {k: float(v) for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


class GpuProxySim:
    """Batched GPU/CPU RTS simulator running ``N`` BAR matches in lockstep."""

    def __init__(
        self,
        assets: AssetTables,
        *,
        num_envs: int,
        max_units: int = 128,
        params: SimParams | None = None,
        enable_econ: bool = False,
        seed: int = 42,
    ) -> None:
        self.assets = assets
        self.device = assets.device
        self.N = int(num_envs)
        self.M = int(max_units)
        self.params = params or SimParams()
        self.enable_econ = bool(enable_econ)
        self.map_w, self.map_h = assets.map_size
        self.rng = torch.Generator(device=self.device)
        self.rng.manual_seed(int(seed))

        self._alloc_state()

    def _alloc_state(self) -> None:
        dev = self.device
        N, M, K = self.N, self.M, MAX_WEAPON_MOUNTS

        self.def_id = torch.zeros((N, M), dtype=torch.long, device=dev)
        self.team = torch.zeros((N, M), dtype=torch.int8, device=dev)
        self.alive = torch.zeros((N, M), dtype=torch.bool, device=dev)
        self.pos = torch.zeros((N, M, 2), dtype=torch.float32, device=dev)
        self.vel = torch.zeros((N, M, 2), dtype=torch.float32, device=dev)
        self.heading = torch.zeros((N, M), dtype=torch.float32, device=dev)
        self.hp = torch.zeros((N, M), dtype=torch.float32, device=dev)
        self.max_hp = torch.ones((N, M), dtype=torch.float32, device=dev)
        self.para_hp = torch.zeros((N, M), dtype=torch.float32, device=dev)
        self.build = torch.ones((N, M), dtype=torch.float32, device=dev)
        self.stance = torch.full((N, M), STANCE_FIGHT, dtype=torch.int8, device=dev)
        self.order_pos = torch.zeros((N, M, 2), dtype=torch.float32, device=dev)
        self.reload_cd = torch.zeros((N, M, K), dtype=torch.float32, device=dev)

        # Cached per-unit static properties (populated on load/spawn -> zero gather overhead per tick)
        self.u_speed = torch.zeros((N, M), dtype=torch.float32, device=dev)
        self.u_turn_rate = torch.full((N, M), 3.0, dtype=torch.float32, device=dev)
        self.u_fpr = torch.full((N, M), 16.0, dtype=torch.float32, device=dev)
        self.u_armor = torch.zeros((N, M), dtype=torch.long, device=dev)
        self.u_cost = torch.zeros((N, M), dtype=torch.float32, device=dev)
        self.u_auto_heal = torch.zeros((N, M), dtype=torch.float32, device=dev)
        self.u_can_fly = torch.zeros((N, M), dtype=torch.bool, device=dev)
        self.u_hover_atk = torch.zeros((N, M), dtype=torch.bool, device=dev)
        self.u_is_bldg = torch.zeros((N, M), dtype=torch.bool, device=dev)
        self.u_can_sub = torch.zeros((N, M), dtype=torch.bool, device=dev)
        self.u_max_slope = torch.full((N, M), 0.5, dtype=torch.float32, device=dev)
        self.u_los = torch.full((N, M), 400.0, dtype=torch.float32, device=dev)
        self.u_radar = torch.zeros((N, M), dtype=torch.float32, device=dev)
        self.u_max_rng = torch.zeros((N, M), dtype=torch.float32, device=dev)
        self.u_death_dmg = torch.zeros((N, M), dtype=torch.float32, device=dev)
        self.u_death_aoe = torch.zeros((N, M), dtype=torch.float32, device=dev)
        self.u_mex = torch.zeros((N, M), dtype=torch.float32, device=dev)
        self.u_emake = torch.zeros((N, M), dtype=torch.float32, device=dev)
        self.u_wind = torch.zeros((N, M), dtype=torch.float32, device=dev)
        self.u_can_hit_gnd = torch.zeros((N, M), dtype=torch.bool, device=dev)
        self.u_can_hit_air = torch.zeros((N, M), dtype=torch.bool, device=dev)

        # Cached per-mount weapon stats [N, M, K]
        self.m_wid = torch.zeros((N, M, K), dtype=torch.long, device=dev)
        self.m_wtype = torch.zeros((N, M, K), dtype=torch.long, device=dev)
        self.m_rng = torch.zeros((N, M, K), dtype=torch.float32, device=dev)
        self.m_rel = torch.ones((N, M, K), dtype=torch.float32, device=dev)
        self.m_salvo = torch.ones((N, M, K), dtype=torch.float32, device=dev)
        self.m_proj = torch.ones((N, M, K), dtype=torch.float32, device=dev)
        self.m_aoe = torch.zeros((N, M, K), dtype=torch.float32, device=dev)
        self.m_edge = torch.zeros((N, M, K), dtype=torch.float32, device=dev)
        self.m_pspd = torch.full((N, M, K), 500.0, dtype=torch.float32, device=dev)
        self.m_acc = torch.zeros((N, M, K), dtype=torch.float32, device=dev)
        self.m_hmod = torch.full((N, M, K), 0.2, dtype=torch.float32, device=dev)
        self.m_can_gnd = torch.zeros((N, M, K), dtype=torch.bool, device=dev)
        self.m_can_air = torch.zeros((N, M, K), dtype=torch.bool, device=dev)
        self.m_can_sub = torch.zeros((N, M, K), dtype=torch.bool, device=dev)
        self.m_max_angle = torch.full((N, M, K), -1.0, dtype=torch.float32, device=dev)
        self.m_paralyzer = torch.zeros((N, M, K), dtype=torch.bool, device=dev)
        self.m_para_time = torch.full((N, M, K), 10.0, dtype=torch.float32, device=dev)
        self.m_tme = torch.zeros((N, M, K), dtype=torch.float32, device=dev)
        self.m_tracks = torch.zeros((N, M, K), dtype=torch.bool, device=dev)
        self.m_high_traj = torch.zeros((N, M, K), dtype=torch.bool, device=dev)
        self.m_fork_dmg = torch.zeros((N, M, K), dtype=torch.float32, device=dev)
        self.m_pierce = torch.zeros((N, M, K), dtype=torch.bool, device=dev)
        self.m_dyn_exp = torch.zeros((N, M, K), dtype=torch.float32, device=dev)
        self.m_dyn_min = torch.zeros((N, M, K), dtype=torch.float32, device=dev)
        self.m_dyn_rng = torch.ones((N, M, K), dtype=torch.float32, device=dev)
        self.m_dyn_inv = torch.zeros((N, M, K), dtype=torch.bool, device=dev)

        # Deterministic per-unit target-spread hash [N, M]
        self._unit_jitter = torch.rand((N, M), generator=self.rng, device=dev)

        # Per-game economy, damage, clock, termination
        # econ[:, team, :] = [m_cur, m_stor, m_inc, e_cur, e_stor, e_inc]
        self.econ = torch.zeros((N, 2, 6), dtype=torch.float32, device=dev)
        self.econ[:, :, 1] = 1000.0
        self.econ[:, :, 3] = 8000.0
        self.econ[:, :, 4] = 10000.0
        self.wind = torch.full((N,), 12.0, dtype=torch.float32, device=dev)
        self.dmg_dealt = torch.zeros((N, 2), dtype=torch.float32, device=dev)
        self.init_metal = torch.zeros((N, 2), dtype=torch.float32, device=dev)
        self.elapsed_s = torch.zeros((N,), dtype=torch.float32, device=dev)
        self.last_dmg_s = torch.zeros((N,), dtype=torch.float32, device=dev)
        self.done = torch.zeros((N,), dtype=torch.bool, device=dev)
        self.winner = torch.full((N,), -1, dtype=torch.int8, device=dev)

        # Diagonal eye mask & unit index row cached on device (zero per-tick alloc)
        self._eye = torch.eye(M, dtype=torch.bool, device=dev).unsqueeze(0)
        self._arange_m = torch.arange(M, device=dev)[None, None, :]

        # Circular ring buffer for in-flight projectile travel time & authentic mid-air overkill
        self._delay_slots = 24
        self._step_counter = 0
        self.pending_dmg = torch.zeros((N, self._delay_slots, M), dtype=torch.float32, device=dev)
        self.pending_para = torch.zeros((N, self._delay_slots, M), dtype=torch.float32, device=dev)
        self.pending_team_dmg = torch.zeros((N, self._delay_slots, 2), dtype=torch.float32, device=dev)

        # Static batch flags refreshed once in load_scenarios() to avoid per-tick CUDA host syncs
        self._has_fixed_wing = True
        self._has_para = True
        self._has_dyn = True
        self._has_blasters = True
        self._active_mounts = MAX_WEAPON_MOUNTS
        self._mount_has_aoe = [True] * MAX_WEAPON_MOUNTS

    def _refresh_cached_stats(self) -> None:
        """Populate cached per-unit and per-mount static tensors from ``self.def_id``."""
        a = self.assets
        did = self.def_id
        self.u_speed.copy_(a.speed[did])
        self.u_turn_rate.copy_(a.turn_rate[did])
        self.u_fpr.copy_(a.footprint_r[did])
        self.u_armor.copy_(a.armor_id[did])
        self.u_cost.copy_(a.metal_cost[did])
        self.u_auto_heal.copy_(a.auto_heal[did])
        self.u_can_fly.copy_(a.can_fly[did])
        self.u_hover_atk.copy_(a.hover_attack[did])
        self.u_is_bldg.copy_(a.is_building[did])
        self.u_can_sub.copy_(a.can_submerge[did])
        self.u_max_slope.copy_(a.max_slope[did])
        self.u_los.copy_(a.los_radius[did])
        self.u_radar.copy_(a.radar_radius[did])
        self.u_max_rng.copy_(a.max_weapon_range[did])
        self.u_death_dmg.copy_(a.death_dmg[did])
        self.u_death_aoe.copy_(a.death_aoe[did])
        self.u_mex.copy_(a.extracts_metal[did])
        self.u_emake.copy_(a.energy_make[did])
        self.u_wind.copy_(a.wind_gen[did])

        wid = a.mount_wid[did]  # [N, M, K]
        self.m_wid.copy_(wid)
        self.m_wtype.copy_(a.w_type[wid])
        self.m_rng.copy_(a.w_range[wid])
        self.m_rel.copy_(a.w_reload[wid])
        self.m_salvo.copy_(a.w_salvo[wid])
        self.m_proj.copy_(a.w_projectiles[wid])
        self.m_aoe.copy_(a.w_aoe[wid])
        self.m_edge.copy_(a.w_edge_eff[wid])
        self.m_pspd.copy_(a.w_proj_speed[wid])
        self.m_acc.copy_(a.w_accuracy[wid])
        self.m_hmod.copy_(a.w_height_mod[wid])
        self.m_can_gnd.copy_(a.mount_can_ground[did])
        self.m_can_air.copy_(a.mount_can_air[did])
        self.m_can_sub.copy_(a.mount_can_sub[did])
        self.m_max_angle.copy_(a.mount_max_angle[did])
        self.m_paralyzer.copy_(a.w_paralyzer[wid])
        self.m_para_time.copy_(a.w_para_time[wid])
        self.m_tme.copy_(a.w_tme[wid])
        self.m_tracks.copy_(a.w_tracks[wid])
        self.m_high_traj.copy_(a.w_high_traj[wid])
        self.m_fork_dmg.copy_(a.w_fork_dmg[wid])
        self.m_pierce.copy_(a.w_pierce[wid])
        self.m_dyn_exp.copy_(a.w_dyn_exp[wid])
        self.m_dyn_min.copy_(a.w_dyn_min[wid])
        self.m_dyn_rng.copy_(a.w_dyn_rng[wid].clamp(min=1.0))
        self.m_dyn_inv.copy_(a.w_dyn_inv[wid])

        has_w = wid > 0
        self.u_can_hit_gnd.copy_((has_w & self.m_can_gnd).any(dim=-1))
        self.u_can_hit_air.copy_((has_w & self.m_can_air).any(dim=-1))

        # Precompute static batch feature flags once (eliminates per-tick CUDA sync stalls!)
        al = self.alive
        self._has_fixed_wing = bool((al & self.u_can_fly & ~self.u_hover_atk).any().item())
        self._has_para = bool((al[:, :, None] & self.m_paralyzer).any().item())
        self._has_dyn = bool((al[:, :, None] & (self.m_dyn_exp > 0.0)).any().item())
        self._has_blasters = bool((al & (self.u_death_dmg > 200.0) & (self.u_death_aoe > 40.0)).any().item())
        act_m = 1
        for k in range(MAX_WEAPON_MOUNTS - 1, 0, -1):
            if bool((al & (wid[:, :, k] > 0) & (self.m_can_gnd[:, :, k] | self.m_can_air[:, :, k])).any().item()):
                act_m = k + 1
                break
        self._active_mounts = act_m
        wt_fl = WEAPON_TYPE_IDS['flame']
        self._mount_has_aoe = [
            bool((al & (wid[:, :, k] > 0) & (~self.m_paralyzer[:, :, k]) & (self.m_wtype[:, :, k] != wt_fl)
                  & ((self.m_aoe[:, :, k] > 15.0) | (self.m_proj[:, :, k] >= 3.0) | (self.m_fork_dmg[:, :, k] > 0.0) | self.m_pierce[:, :, k])).any().item())
            for k in range(MAX_WEAPON_MOUNTS)
        ]

    def load_scenarios(self, scenarios: Sequence[dict[str, Any]]) -> None:
        """Load ``len(scenarios) <= N`` exact initial unit states onto GPU."""
        assert len(scenarios) <= self.N, f'Got {len(scenarios)} scenarios > num_envs={self.N}'
        B = len(scenarios)
        M = self.M
        n2i = self.assets.name_to_id

        def_id = np.zeros((self.N, M), np.int64)
        team = np.zeros((self.N, M), np.int8)
        alive = np.zeros((self.N, M), np.bool_)
        pos = np.zeros((self.N, M, 2), np.float32)
        hp = np.zeros((self.N, M), np.float32)
        max_hp = np.ones((self.N, M), np.float32)
        stance = np.full((self.N, M), STANCE_FIGHT, np.int8)
        order_pos = np.zeros((self.N, M, 2), np.float32)
        init_m = np.zeros((self.N, 2), np.float32)

        for bi, rec in enumerate(scenarios):
            units = rec['units']
            for ui, u in enumerate(units[:M]):
                uid = n2i.get(u['n'], 0)
                if uid == 0:
                    continue
                t = int(u['t'])
                def_id[bi, ui] = uid
                team[bi, ui] = t
                alive[bi, ui] = True
                # Tiny deterministic golden-angle micro-offset breaks exact (0, 0) spawn overlaps
                # (matching Recoil's frame-1 collision un-stacking so separation never sees diff == 0)
                ang_j = ui * 2.39996323
                r_j = 0.0 if bool(self.assets.is_building[uid].item()) else (1.5 + 0.05 * (ui % 16))
                pos[bi, ui, 0] = float(u['x']) + math.cos(ang_j) * r_j
                pos[bi, ui, 1] = float(u['z']) + math.sin(ang_j) * r_j
                uhp = float(u.get('hp', 0.0))
                if uhp <= 0.0:
                    uhp = float(self.assets.health[uid].item())
                hp[bi, ui] = uhp
                max_hp[bi, ui] = uhp
                stance[bi, ui] = STANCE_FROM_NAME.get(str(u.get('s', 'fight')).lower(), STANCE_FIGHT)
                order_pos[bi, ui, 0] = float(u.get('tx', u['x']))
                order_pos[bi, ui, 1] = float(u.get('tz', u['z']))
                cost = float(u.get('m', 0.0))
                if cost <= 0.0:
                    cost = float(self.assets.metal_cost[uid].item())
                if t in (0, 1):
                    init_m[bi, t] += cost

        dev = self.device
        self.def_id.copy_(torch.from_numpy(def_id).to(dev))
        self.team.copy_(torch.from_numpy(team).to(dev))
        self.alive.copy_(torch.from_numpy(alive).to(dev))
        self.pos.copy_(torch.from_numpy(pos).to(dev))
        self.vel.zero_()
        self.hp.copy_(torch.from_numpy(hp).to(dev))
        self.max_hp.copy_(torch.from_numpy(max_hp).to(dev))
        self.para_hp.zero_()
        self.build.fill_(1.0)
        self.stance.copy_(torch.from_numpy(stance).to(dev))
        self.order_pos.copy_(torch.from_numpy(order_pos).to(dev))
        # Initialize heading toward order_pos (or map center)
        dx = self.order_pos[..., 0] - self.pos[..., 0]
        dz = self.order_pos[..., 1] - self.pos[..., 1]
        self.heading.copy_(torch.atan2(dz, dx))

        self._refresh_cached_stats()
        # Small staggered initial cooldown [0, 0.25*reload] matches Recoil turret aim startup
        self.reload_cd.copy_(
            torch.rand((self.N, M, MAX_WEAPON_MOUNTS), generator=self.rng, device=dev) * 0.25 * self.m_rel
        )
        self.init_metal.copy_(torch.from_numpy(init_m).to(dev))
        self.dmg_dealt.zero_()
        self.pending_dmg.zero_()
        self.pending_para.zero_()
        self.pending_team_dmg.zero_()
        self._step_counter = 0
        self.elapsed_s.zero_()
        self.last_dmg_s.zero_()
        self.done.zero_()
        if B < self.N:
            self.done[B:] = True
        self.winner.fill_(-1)
        self.econ[:, :, 0] = 0.0
        self.econ[:, :, 3] = 8000.0

    def _sample_terrain(self, pos: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Fast bilinear/nearest elevation & slope lookup from ``assets.elevation`` / ``assets.slope``."""
        eg = self.assets.elevation
        sg = self.assets.slope
        gn = eg.shape[0]
        ix = (pos[..., 0] / self.map_w * (gn - 1)).long().clamp(0, gn - 1)
        iz = (pos[..., 1] / self.map_h * (gn - 1)).long().clamp(0, gn - 1)
        return eg[iz, ix], sg[iz, ix]

    def _state_env_tensors(self) -> list[torch.Tensor]:
        """All per-environment tensors whose dim 0 has size ``N`` (used for active-env compaction)."""
        return [
            self.def_id, self.team, self.alive, self.pos, self.vel, self.heading,
            self.hp, self.max_hp, self.para_hp, self.build, self.stance, self.order_pos,
            self.reload_cd, self.u_speed, self.u_turn_rate, self.u_fpr, self.u_armor,
            self.u_cost, self.u_auto_heal, self.u_can_fly, self.u_hover_atk, self.u_is_bldg,
            self.u_can_sub, self.u_max_slope, self.u_los, self.u_radar, self.u_max_rng,
            self.u_death_dmg, self.u_death_aoe, self.u_mex, self.u_emake, self.u_wind,
            self.u_can_hit_gnd, self.u_can_hit_air, self.m_wid, self.m_wtype, self.m_rng,
            self.m_rel, self.m_salvo, self.m_proj, self.m_aoe, self.m_edge, self.m_pspd,
            self.m_acc, self.m_hmod, self.m_can_gnd, self.m_can_air, self.m_can_sub,
            self.m_max_angle, self.m_paralyzer, self.m_para_time, self.m_tme,
            self.m_tracks, self.m_high_traj, self.m_fork_dmg, self.m_pierce, self.m_dyn_exp,
            self.m_dyn_min, self.m_dyn_rng, self.m_dyn_inv, self._unit_jitter,
            self.econ, self.wind, self.dmg_dealt, self.init_metal, self.elapsed_s,
            self.last_dmg_s, self.done, self.winner,
            self.pending_dmg, self.pending_para, self.pending_team_dmg,
        ]

    @torch.inference_mode()
    def _compact_prefix(self, cur_n: int, orig_idx: torch.Tensor) -> int:
        """Move unfinished envs in ``0..cur_n-1`` to the front so ``step_tick`` skips finished games."""
        act_local = (~self.done[:cur_n]).nonzero(as_tuple=False).squeeze(-1)
        new_n = int(act_local.numel())
        if new_n == 0 or new_n >= cur_n:
            return new_n
        done_local = self.done[:cur_n].nonzero(as_tuple=False).squeeze(-1)
        perm = torch.cat([act_local, done_local], dim=0)
        for t in self._state_env_tensors():
            t[:cur_n].copy_(t[:cur_n].index_select(0, perm))
        orig_idx[:cur_n].copy_(orig_idx[:cur_n].index_select(0, perm))
        return new_n

    @torch.inference_mode()
    def step_tick(
        self,
        dt: float = 0.2,
        max_time_s: float = 150.0,
        stalemate_s: float = 15.0,
        n_active: int | None = None,
    ) -> None:
        """Advance all (or the first ``n_active``) parallel games by one physics+combat+econ tick."""
        p = self.params
        N = self.N if n_active is None else int(n_active)
        if N <= 0:
            return
        M = self.M
        s = slice(0, N)

        done_s = self.done[s]
        active_env = ~done_s
        alive_s = self.alive[s]
        team_s = self.team[s]
        pos_s = self.pos[s]
        vel_s = self.vel[s]
        heading_s = self.heading[s]
        hp_s = self.hp[s]
        max_hp_s = self.max_hp[s]
        para_hp_s = self.para_hp[s]
        stance_s = self.stance[s]
        order_pos_s = self.order_pos[s]
        reload_cd_s = self.reload_cd[s]
        u_speed_s = self.u_speed[s]
        u_turn_s = self.u_turn_rate[s]
        u_fpr_s = self.u_fpr[s]
        u_armor_s = self.u_armor[s]
        u_cost_s = self.u_cost[s]
        u_heal_s = self.u_auto_heal[s]
        u_fly_s = self.u_can_fly[s]
        u_hover_s = self.u_hover_atk[s]
        u_bldg_s = self.u_is_bldg[s]
        u_max_slope_s = self.u_max_slope[s]
        u_los_s = self.u_los[s]
        u_max_rng_s = self.u_max_rng[s]
        u_ddmg_s = self.u_death_dmg[s]
        u_daoe_s = self.u_death_aoe[s]
        u_hgnd_s = self.u_can_hit_gnd[s]
        u_hair_s = self.u_can_hit_air[s]
        jitter_s = self._unit_jitter[s]

        active_mask = active_env[:, None] & alive_s  # [N, M]

        # 1. Pairwise displacement & distance matrix [N, M, M]
        diff = pos_s[:, None, :, :] - pos_s[:, :, None, :]
        dmat = torch.linalg.norm(diff, dim=-1)  # [N, M, M]

        # 2. Terrain lookup at unit positions
        elev, slope = self._sample_terrain(pos_s)

        # 3. Enemy, LOS fog-of-war, & domain eligibility masks [N, M, M]
        both_alive = active_mask[:, :, None] & active_mask[:, None, :]
        is_enemy = (team_s[:, :, None] != team_s[:, None, :]) & both_alive
        j_air = u_fly_s[:, None, :]  # [N, 1, M]
        can_engage = is_enemy & (
            (u_hair_s[:, :, None] & j_air) | (u_hgnd_s[:, :, None] & ~j_air)
        )

        t0_m = active_mask & (team_s == 0)
        t1_m = active_mask & (team_s == 1)
        los_from_t0 = ((dmat <= u_los_s[:, :, None]) & t0_m[:, :, None]).any(dim=1)
        los_from_t1 = ((dmat <= u_los_s[:, :, None]) & t1_m[:, :, None]).any(dim=1)
        team_los_j = torch.where((team_s == 0)[:, :, None], los_from_t0[:, None, :], los_from_t1[:, None, :])

        eng_d = torch.where(can_engage, dmat, 1e9)
        near_d, near_j = eng_d.min(dim=-1)
        has_enemy = near_d < 1e8

        eng_los_d = torch.where(can_engage & team_los_j, dmat, 1e9)
        near_los_d, eng_los_j = eng_los_d.min(dim=-1)
        has_los_enemy = near_los_d < 1e8

        # 4. Desired movement vector & speed
        near_pos = pos_s.gather(1, near_j[:, :, None].expand(-1, -1, 2))
        to_enemy = near_pos - pos_s
        to_order = order_pos_s - pos_s

        # Mobile units on HOLD still defend locally around their anchor (matching BAR default movestate=1)
        anchor_enemy_d = torch.linalg.norm(near_pos - order_pos_s, dim=-1)
        mobile_defend = (stance_s == STANCE_HOLD) & (~u_bldg_s) & has_los_enemy & (anchor_enemy_d <= 550.0)
        is_hold = ((stance_s == STANCE_HOLD) & ~mobile_defend) | u_bldg_s
        is_rush = stance_s == STANCE_RUSH
        is_move = stance_s == STANCE_MOVE

        standoff_frac = torch.where(is_rush, p.rush_standoff, p.fight_standoff)
        stop_dist = u_max_rng_s * standoff_frac
        fixed_wing = u_fly_s & ~u_hover_s
        should_stop = has_los_enemy & (near_los_d <= stop_dist) & ~fixed_wing & ~is_move

        stunned = para_hp_s >= max_hp_s
        can_act = active_mask & ~stunned
        para_hp_s.sub_(max_hp_s * (dt / 40.0)).clamp_(min=0.0)

        # Spring CMD_FIGHT + default movestate=1 (Maneuver):
        # 1) While marching to (tx, tz), units only divert for enemies near their own weapon range
        #    (not 600 elmos sideways in another lane).
        # 2) Once at (tx, tz), CMD_FIGHT finishes and idle movestate=1 units only engage within
        #    a local maneuver leash around their waypoint (never marching 570 elmos north across lanes).
        own_aggro_r = (u_max_rng_s * p.fight_leash_k).clamp(min=220.0)
        in_own_aggro = can_engage & team_los_j & (dmat <= own_aggro_r[:, :, None])
        own_aggro_d = torch.where(in_own_aggro, dmat, 1e9)
        near_own_d, near_own_j = own_aggro_d.min(dim=-1)
        has_own_aggro = near_own_d < 1e8

        wp_dist = torch.linalg.norm(to_order, dim=-1)
        at_wp = wp_dist < 100.0
        # Fixed-wing aircraft continue orbiting/engaging air targets across the arena
        wp_leash = torch.where(
            u_fly_s,
            1800.0,
            (u_max_rng_s * (p.fight_leash_k + 0.10)).clamp(min=260.0),
        )
        eng_los_pos = pos_s.gather(1, eng_los_j[:, :, None].expand(-1, -1, 2))
        wp_enemy_d = torch.linalg.norm(eng_los_pos - order_pos_s, dim=-1)
        near_wp_aggro = has_los_enemy & ((near_los_d <= wp_leash) | (wp_enemy_d <= wp_leash))
        eng_own_pos = pos_s.gather(1, near_own_j[:, :, None].expand(-1, -1, 2))

        steer_own = has_own_aggro & ~is_move & ~is_hold
        steer_wp_local = (~has_own_aggro) & at_wp & near_wp_aggro & ~is_move & ~is_hold
        # Air units always pursue remaining valid targets (aircraft fly across the whole arena)
        steer_air_all = u_fly_s & (~has_own_aggro) & at_wp & has_enemy & ~is_move & ~is_hold
        goal_vec = torch.where(
            steer_own[:, :, None],
            eng_own_pos - pos_s,
            torch.where(
                steer_wp_local[:, :, None],
                eng_los_pos - pos_s,
                torch.where(steer_air_all[:, :, None], to_enemy, to_order),
            ),
        )
        goal_dist = torch.linalg.norm(goal_vec, dim=-1).clamp(min=1e-4)
        at_goal = (goal_dist < 24.0) & ~(steer_own | steer_wp_local | steer_air_all)
        wants_move = can_act & ~is_hold & ~should_stop & ~at_goal & (u_speed_s > 0.0)

        desired_ang = torch.atan2(goal_vec[..., 1], goal_vec[..., 0])
        ang_diff = torch.atan2(torch.sin(desired_ang - heading_s), torch.cos(desired_ang - heading_s))
        max_turn = u_turn_s * dt
        new_heading = heading_s + ang_diff.clamp(-max_turn, max_turn)
        heading_s.copy_(torch.where(wants_move, new_heading, heading_s))

        turn_factor = 1.0 - p.turn_lag_k * (1.0 - torch.cos(ang_diff).clamp(min=0.0))
        slope_factor = torch.where(
            u_fly_s,
            1.0,
            1.0 / (1.0 + 1.4 * (slope / u_max_slope_s.clamp(min=0.15)).clamp(max=2.5)),
        )
        move_spd = torch.where(wants_move, u_speed_s * turn_factor * slope_factor, 0.0)
        move_dir = goal_vec / goal_dist[:, :, None]

        if self._has_fixed_wing:
            perp_dir = torch.stack([-move_dir[..., 1], move_dir[..., 0]], dim=-1)
            orbit_mask = fixed_wing & has_enemy & (near_d < u_max_rng_s * 0.9)
            move_dir = torch.where(orbit_mask[:, :, None], 0.35 * move_dir + 0.94 * perp_dir, move_dir)
            move_spd = torch.where(fixed_wing & active_mask, u_speed_s, move_spd)

        # 5. Soft footprint collision separation (ground-to-ground AND air-to-air so air never stacks onto 1 pixel!)
        fpr_sum = u_fpr_s[:, :, None] + u_fpr_s[:, None, :]
        if p.sep_strength > 0.0:
            gnd_alive = active_mask & ~u_fly_s
            air_alive = active_mask & u_fly_s
            gnd_pair = gnd_alive[:, :, None] & gnd_alive[:, None, :] & ~self._eye
            air_pair = air_alive[:, :, None] & air_alive[:, None, :] & ~self._eye
            overlap = (
                (fpr_sum - dmat).clamp(min=0.0) * gnd_pair.float()
                + (fpr_sum.clamp(min=56.0) - dmat).clamp(min=0.0) * air_pair.float()
            )
            inv_d = 1.0 / dmat.clamp(min=2.0)
            push = -(diff * (overlap * inv_d)[:, :, :, None]).sum(dim=2) * p.sep_strength
            push_mag = torch.linalg.norm(push, dim=-1, keepdim=True).clamp(min=1e-4)
            max_push = (u_speed_s * 0.55).unsqueeze(-1)
            push = push * (max_push / push_mag).clamp(max=1.0)
            push = torch.where((active_mask & ~u_bldg_s)[:, :, None], push, 0.0)
        else:
            push = torch.zeros_like(vel_s)

        new_vel = move_dir * move_spd[:, :, None] + push
        vel_s.copy_(torch.where(active_mask[:, :, None], new_vel, 0.0))
        pos_s.add_(vel_s * dt)
        pos_s[..., 0].clamp_(32.0, self.map_w - 32.0)
        pos_s[..., 1].clamp_(32.0, self.map_h - 32.0)

        # 6. Combat across all weapon mounts (K = 3) with in-flight projectile delay ring buffer
        reload_cd_s.sub_(dt)
        elev_diff = elev[:, :, None] - elev[:, None, :]
        Q = self._delay_slots
        cur_slot = self._step_counter % Q
        pending_dmg_s = self.pending_dmg[s]
        pending_para_s = self.pending_para[s]
        pending_team_s = self.pending_team_dmg[s]

        # Prefer shooting armed threats over unarmed eco targets (e.g. mexes);
        # keep EMP drones (corbw) targetable so they screen allies just like in real Recoil
        j_has_weapon = u_max_rng_s > 0.0
        j_armed_pen = torch.where(j_has_weapon[:, None, :], 1.0, 1.8)
        if p.focus_noise > 0.0:
            jitter_mul = j_armed_pen * (1.0 + p.focus_noise * (
                (jitter_s[:, :, None] + jitter_s[:, None, :]) % 1.0 - 0.5
            ))
        else:
            jitter_mul = j_armed_pen

        # Local ground ally crowding density (models Spring avoidFriendly line-of-fire blocking
        # when huge short-range swarms clump tightly behind their front row)
        if p.crowd_block_k > 0.0:
            ally_gnd = (team_s[:, :, None] == team_s[:, None, :]) & both_alive & (~self._eye) & (~u_fly_s[:, :, None]) & (~u_fly_s[:, None, :])
            n_close_allies = (ally_gnd & (dmat < fpr_sum * 1.65)).float().sum(dim=2)
            crowd_eff = 1.0 / (1.0 + p.crowd_block_k * (n_close_allies - 1.5).clamp(min=0.0))
        else:
            crowd_eff = torch.ones_like(u_speed_s)

        unit_eff = torch.where(
            u_bldg_s,
            p.building_eff,
            torch.where(
                fixed_wing,
                p.air_uptime,
                torch.where(u_fly_s & u_hover_s, p.gunship_uptime, 1.0),
            ),
        )
        # Deprioritize targets that already have lethal in-flight damage queued (matches BAR anti-overkill)
        in_flight_dmg = pending_dmg_s.sum(dim=1)  # [N, M]
        j_doomed_pen = torch.where((hp_s - in_flight_dmg) <= 0.0, 2.5, 1.0)[:, None, :]
        dmat_jit = dmat * (jitter_mul * j_doomed_pen)
        jitter_s.add_(0.3719).remainder_(1.0)

        wt_beam = WEAPON_TYPE_IDS['beamlaser']
        wt_light = WEAPON_TYPE_IDS['lightningcannon']
        wt_cannon = WEAPON_TYPE_IDS['cannon']
        wt_bomb = WEAPON_TYPE_IDS['aircraftbomb']
        wt_missile = WEAPON_TYPE_IDS['missilelauncher']
        wt_star = WEAPON_TYPE_IDS['starburstlauncher']
        wt_flame = WEAPON_TYPE_IDS['flame']

        dmg_table = self.assets.w_dmg_matrix
        cluster_table = self.assets.w_cluster_dmg
        dot_table = self.assets.w_dot_dmg

        for k in range(self._active_mounts):
            wid = self.m_wid[s, :, k]
            cd_k = reload_cd_s[:, :, k]
            ready = can_act & (wid > 0) & (cd_k <= 0.0)

            base_rng = self.m_rng[s, :, k][:, :, None]
            is_cannon_k = (self.m_wtype[s, :, k] == wt_cannon)[:, :, None]
            dy_scaled = self.m_hmod[s, :, k][:, :, None] * elev_diff
            eff_rng_cannon = (base_rng + 0.35 * p.high_ground_k * elev_diff).clamp(min=32.0)
            eff_rng_direct = torch.sqrt((base_rng * base_rng - (dy_scaled * dy_scaled)).clamp(min=32.0 * 32.0))
            eff_rng = torch.where(is_cannon_k, eff_rng_cannon, eff_rng_direct)
            dom_ok = (self.m_can_air[s, :, k][:, :, None] & j_air) | (self.m_can_gnd[s, :, k][:, :, None] & ~j_air)
            in_rng = is_enemy & dom_ok & (dmat <= eff_rng) & ready[:, :, None]

            score_d = torch.where(in_rng, dmat_jit, 1e9)
            min_d, tgt_idx = score_d.min(dim=-1)
            fires = ready & (min_d < 1e8)

            rel_k = self.m_rel[s, :, k].clamp(min=0.05)
            shots = torch.where(fires, torch.floor((-cd_k) / rel_k) + 1.0, 0.0).clamp(max=8.0)
            cd_k.copy_(torch.where(fires, cd_k + shots * rel_k, cd_k.clamp(min=0.0)))

            tgt_armor = u_armor_s.gather(1, tgt_idx)
            base_dmg_one = (
                dmg_table[wid, tgt_armor]
                + p.cluster_eff * cluster_table[wid, tgt_armor]
                + p.napalm_eff * dot_table[wid, tgt_armor]
            )

            tgt_vel = vel_s.gather(1, tgt_idx[:, :, None].expand(-1, -1, 2))
            tgt_pos = pos_s.gather(1, tgt_idx[:, :, None].expand(-1, -1, 2))
            los_vec = tgt_pos - pos_s
            los_dist = torch.linalg.norm(los_vec, dim=-1).clamp(min=1.0)

            if self._has_dyn:
                d_exp = self.m_dyn_exp[s, :, k]
                d_rng = self.m_dyn_rng[s, :, k].clamp(min=1.0)
                frac = (los_dist / d_rng).clamp(0.0, 1.0)
                fall = torch.where(self.m_dyn_inv[s, :, k], frac.pow(d_exp.clamp(min=1e-4)), (1.0 - frac.pow(d_exp.clamp(min=1e-4))))
                dyn_dmg = (base_dmg_one * fall).clamp(min=self.m_dyn_min[s, :, k])
                base_dmg_one = torch.where(d_exp > 0.0, dyn_dmg, base_dmg_one)

            raw_salvo = base_dmg_one * self.m_salvo[s, :, k] * shots.clamp(min=1.0)

            los_dir = los_vec / los_dist[:, :, None]
            v_dot = (tgt_vel * los_dir).sum(dim=-1, keepdim=True)
            v_perp = torch.linalg.norm(tgt_vel - v_dot * los_dir, dim=-1)
            v_full = torch.linalg.norm(tgt_vel, dim=-1)

            pspd = self.m_pspd[s, :, k].clamp(min=60.0)
            wtype = self.m_wtype[s, :, k]
            is_guided = self.m_tracks[s, :, k]
            is_star_unguided = (wtype == wt_star) & (~is_guided)
            is_high_arty = (
                self.m_high_traj[s, :, k]
                | ((wtype == wt_cannon) & (self.m_rng[s, :, k] >= 650.0) & (pspd < 1500.0))
                | is_star_unguided
            )
            # StarburstLauncher (corhrk) launches vertically for ~2s before turning down onto target
            arc_mul = torch.where(is_star_unguided, 2.50, torch.where(is_high_arty, 1.65, 1.0))
            t_flight = (los_dist / pspd) * arc_mul

            is_instant = (wtype == wt_beam) | (wtype == wt_light)
            is_unguided_rocket = (~is_instant) & (~is_guided) & (wtype == wt_missile)
            is_direct_cannon = (~is_instant) & (~is_high_arty) & ((wtype == wt_cannon) | (wtype == wt_bomb) | (wtype == wt_flame))

            v_eff = torch.where(is_high_arty | is_unguided_rocket, v_full, 0.35 * v_full + 0.65 * v_perp)
            # Long-range siege artillery (rng >= 900, e.g. legamcluster/corhrk) suffers higher dodge vs moving tanks
            siege_arty_k = torch.where(self.m_rng[s, :, k] >= 900.0, p.arty_dodge_k * 1.45, p.arty_dodge_k)
            k_dodge = torch.where(
                is_instant,
                0.0,
                torch.where(
                    is_high_arty,
                    siege_arty_k,
                    torch.where(
                        is_unguided_rocket,
                        p.rocket_dodge_k,
                        torch.where(
                            is_direct_cannon,
                            p.cannon_dodge_k,
                            torch.where(is_guided, p.missile_dodge_k, p.laser_dodge_k),
                        ),
                    ),
                ),
            )

            tgt_fpr = u_fpr_s.gather(1, tgt_idx)
            aoe = self.m_aoe[s, :, k]
            pellets = self.m_proj[s, :, k]
            is_shotgun = pellets >= 3.0
            # Spring targetMoveError adds aim-lead lag vs fast targets even for BeamLasers (e.g. corbw vs armfig)
            tme_disp = p.tme_k * self.m_tme[s, :, k] * v_full
            dodge_disp = k_dodge * v_eff * t_flight + tme_disp
            spread_mul = torch.where(is_shotgun, 0.20, 0.50)
            spread_disp = p.accuracy_k * spread_mul * self.m_acc[s, :, k] * los_dist
            eff_target_r = tgt_fpr + 0.45 * aoe + 10.0
            miss_r = ((dodge_disp + spread_disp) / eff_target_r - 0.30).clamp(min=0.0)
            p_hit = 1.0 / (1.0 + miss_r * miss_r)

            tgt_in_los = team_los_j.gather(2, tgt_idx[:, :, None]).squeeze(-1)
            p_hit = torch.where(tgt_in_los, p_hit, p_hit * p.radar_hit_scale)

            is_para = self.m_paralyzer[s, :, k]
            # Aircraft with narrow forward nose cones (legfig maxAngleDif=0.985, corbw 0.707) have lower dogfight uptime than 360° missile turrets
            narrow_air = u_fly_s & (self.m_max_angle[s, :, k] > 0.5)
            mount_eff = torch.where(narrow_air, unit_eff * p.nose_cone_eff, unit_eff)
            # Apply avoidFriendly local ally blocking only to direct-fire mobile ground units (not arcing artillery, air, or towers)
            direct_gnd_mobile = (~u_fly_s) & (~u_bldg_s) & (~is_high_arty)
            mount_eff = torch.where(direct_gnd_mobile, mount_eff * crowd_eff, mount_eff)

            primary_frac = torch.where(is_shotgun, 0.50, 1.0)
            direct_amt = torch.where(fires, raw_salvo * p_hit * mount_eff * primary_frac, 0.0)
            direct_dmg = torch.where(is_para, 0.0, direct_amt)
            direct_para = torch.where(is_para, direct_amt, 0.0)

            # Schedule damage into the projectile arrival tick slot (instant for beams/lightning)
            if p.flight_delay_k > 0.0:
                delay_k = torch.where(
                    is_instant,
                    0.0,
                    (t_flight * p.flight_delay_k / dt).round(),
                ).long().clamp(0, Q - 1)
                arr_slot = (cur_slot + delay_k) % Q  # [N, M]
            else:
                arr_slot = torch.full((N, M), cur_slot, dtype=torch.long, device=self.device)

            flat_idx = arr_slot * M + tgt_idx  # [N, M] into [N, Q*M]
            pending_dmg_s.view(N, Q * M).scatter_add_(1, flat_idx, direct_dmg)
            if self._has_para:
                # Exact Spring paralyzedamagetime cap: a paralyzer weapon cannot push target para_hp past max_hp * (1 + T/40)
                tgt_mhp = max_hp_s.gather(1, tgt_idx)
                para_cap = tgt_mhp * (1.0 + self.m_para_time[s, :, k] / 40.0)
                direct_para = torch.minimum(direct_para, para_cap)
                pending_para_s.view(N, Q * M).scatter_add_(1, flat_idx, direct_para)

            t0_f = (team_s == 0).float()
            pending_team_s[:, :, 0].scatter_add_(1, arr_slot, direct_dmg * t0_f)
            pending_team_s[:, :, 1].scatter_add_(1, arr_slot, direct_dmg * (1.0 - t0_f))

            # Flame particles don't explode with full radial AoE splash onto surrounding units
            if p.aoe_scale > 0.0 and self._mount_has_aoe[k]:
                fork_k = self.m_fork_dmg[s, :, k]
                is_fork = fork_k > 0.0
                is_pierce = self.m_pierce[s, :, k]
                has_aoe = fires & (~is_para) & (wtype != wt_flame) & ((aoe > 15.0) | is_shotgun | is_fork | is_pierce)
                eff_aoe = torch.where(
                    is_shotgun,
                    85.0,
                    torch.where(is_fork, 95.0, torch.where(is_pierce, 110.0, aoe * p.aoe_scale)),
                )[:, :, None]
                d_impact = dmat.gather(1, tgt_idx[:, :, None].expand(-1, -1, M))
                d_surf = (d_impact - p.aoe_fpr_k * u_fpr_s[:, None, :]).clamp(min=0.0)
                not_primary = self._arange_m != tgt_idx[:, :, None]
                splash_mask = has_aoe[:, :, None] & is_enemy & dom_ok & not_primary & (d_surf < eff_aoe)
                edge = torch.where(
                    is_shotgun,
                    0.75,
                    torch.where(is_fork, 1.0, torch.where(is_pierce, 0.70, self.m_edge[s, :, k])),
                )[:, :, None]
                falloff = (1.0 - (1.0 - edge) * (d_surf / eff_aoe.clamp(min=1.0))).clamp(min=0.0)
                n_in_cone = splash_mask.float().sum(dim=2, keepdim=True).clamp(min=1.0)
                # Capped secondary hits: shotgun spreads 50% cone, chain-lightning forks to <=1.5 neighbors, railgun pierces <=1 behind
                splash_scale = torch.where(
                    is_shotgun[:, :, None],
                    0.50 / n_in_cone,
                    torch.where(
                        is_fork[:, :, None],
                        (1.5 / n_in_cone).clamp(max=1.0) * fork_k[:, :, None],
                        torch.where(is_pierce[:, :, None], (1.0 / n_in_cone).clamp(max=1.0) * 0.70, 1.0),
                    ),
                )
                splash_dmg = torch.where(
                    splash_mask,
                    (raw_salvo * p_hit * mount_eff)[:, :, None] * falloff * splash_scale,
                    0.0,
                )
                pending_dmg_s.scatter_add_(1, arr_slot[:, :, None].expand(-1, -1, M), splash_dmg)
                splash_by_src = splash_dmg.sum(dim=2)  # [N, M]
                pending_team_s[:, :, 0].scatter_add_(1, arr_slot, splash_by_src * t0_f)
                pending_team_s[:, :, 1].scatter_add_(1, arr_slot, splash_by_src * (1.0 - t0_f))

        # 7. Pop arriving projectiles for current tick; damage to already-dead units is real mid-air overkill
        total_dmg_step = pending_dmg_s[:, cur_slot, :] * active_mask.float()
        total_para_step = pending_para_s[:, cur_slot, :] * active_mask.float()
        team_dmg_step = pending_team_s[:, cur_slot, :].clone()
        pending_dmg_s[:, cur_slot, :].zero_()
        pending_para_s[:, cur_slot, :].zero_()
        pending_team_s[:, cur_slot, :].zero_()
        self._step_counter += 1

        hp_s.sub_(total_dmg_step)
        # Spring EMP cap: cap para_hp at 1.25 * max_hp (~10s max stun instead of 40s permanent lock)
        para_hp_s.add_(total_para_step).clamp_(max=max_hp_s * 1.25)
        self.dmg_dealt[s].add_(team_dmg_step)
        any_dmg = ((total_dmg_step.sum(dim=1) > 0.0) | (total_para_step.sum(dim=1) > 0.0)) & active_env
        elapsed_s = self.elapsed_s[s]
        last_dmg_s = self.last_dmg_s[s]
        elapsed_s.copy_(torch.where(active_env, elapsed_s + dt, elapsed_s))
        last_dmg_s.copy_(torch.where(any_dmg, elapsed_s, last_dmg_s))

        just_died = active_mask & (hp_s <= 0.0)
        if self._has_blasters:
            blasters = just_died & (u_ddmg_s > 200.0) & (u_daoe_s > 40.0)
            baoe = u_daoe_s[:, :, None].clamp(min=1.0)
            in_blast = blasters[:, :, None] & both_alive & ~self._eye & (dmat < baoe)
            bfall = (1.0 - dmat / baoe).clamp(min=0.0)
            bdmg = torch.where(in_blast, u_ddmg_s[:, :, None] * bfall, 0.0)
            hp_s.sub_(bdmg.sum(dim=1))

        alive_s.logical_and_(hp_s > 0.0)
        heal_mask = active_env[:, None] & alive_s & (u_heal_s > 0.0)
        hp_s.copy_(torch.where(heal_mask, (hp_s + u_heal_s * dt).clamp(max=max_hp_s), hp_s))

        # 8. Optional economy tick
        if self.enable_econ:
            econ_s = self.econ[s]
            wind_s = self.wind[s]
            t0_alive = (active_env[:, None] & alive_s & (team_s == 0)).float()
            t1_alive = (active_env[:, None] & alive_s & (team_s == 1)).float()
            m0 = (self.u_mex[s] * t0_alive).sum(dim=1)
            m1 = (self.u_mex[s] * t1_alive).sum(dim=1)
            e0 = ((self.u_emake[s] + self.u_wind[s] * wind_s[:, None]) * t0_alive).sum(dim=1)
            e1 = ((self.u_emake[s] + self.u_wind[s] * wind_s[:, None]) * t1_alive).sum(dim=1)
            econ_s[:, 0, 2] = m0
            econ_s[:, 1, 2] = m1
            econ_s[:, 0, 5] = e0
            econ_s[:, 1, 5] = e1
            econ_s[:, 0, 0] = (econ_s[:, 0, 0] + m0 * dt).clamp(min=0.0).minimum(econ_s[:, 0, 1])
            econ_s[:, 1, 0] = (econ_s[:, 1, 0] + m1 * dt).clamp(min=0.0).minimum(econ_s[:, 1, 1])
            econ_s[:, 0, 3] = (econ_s[:, 0, 3] + e0 * dt).clamp(min=0.0).minimum(econ_s[:, 0, 4])
            econ_s[:, 1, 3] = (econ_s[:, 1, 3] + e1 * dt).clamp(min=0.0).minimum(econ_s[:, 1, 4])

        # 9. Termination check
        c0 = (alive_s & (team_s == 0)).sum(dim=1)
        c1 = (alive_s & (team_s == 1)).sum(dim=1)
        m0_rem = (u_cost_s * (alive_s & (team_s == 0)).float()).sum(dim=1)
        m1_rem = (u_cost_s * (alive_s & (team_s == 1)).float()).sum(dim=1)

        elim_both = (c0 == 0) & (c1 == 0)
        elim_1 = (c1 == 0) & (c0 > 0)
        elim_0 = (c0 == 0) & (c1 > 0)
        timed_out = elapsed_s >= max_time_s
        stalled = (elapsed_s >= 30.0) & ((elapsed_s - last_dmg_s) >= stalemate_s)
        newly_done = active_env & (elim_both | elim_1 | elim_0 | timed_out | stalled)

        win_s = self.winner[s]
        cap_w = torch.where(
            m0_rem > m1_rem * 1.15,
            torch.zeros_like(win_s),
            torch.where(m1_rem > m0_rem * 1.15, torch.ones_like(win_s), torch.full_like(win_s, -1)),
        )
        w = torch.where(
            elim_1,
            torch.zeros_like(win_s),
            torch.where(elim_0, torch.ones_like(win_s), torch.where(elim_both, torch.full_like(win_s, -1), cap_w)),
        )
        win_s.copy_(torch.where(newly_done, w, win_s))
        done_s.logical_or_(newly_done)

    @torch.inference_mode()
    def run_to_completion(
        self,
        *,
        dt: float = 0.2,
        max_time_s: float = 150.0,
        stalemate_s: float = 15.0,
    ) -> dict[str, torch.Tensor]:
        """Run all loaded scenarios in parallel on GPU with automatic active-env compaction."""
        max_steps = int(math.ceil(max_time_s / dt)) + 2
        orig_idx = torch.arange(self.N, dtype=torch.long, device=self.device)
        cur_n = self._compact_prefix(self.N, orig_idx)
        for step in range(max_steps):
            if cur_n <= 0:
                break
            self.step_tick(dt=dt, max_time_s=max_time_s, stalemate_s=stalemate_s, n_active=cur_n)
            if (step + 1) % 15 == 0:
                n_rem = int((~self.done[:cur_n]).sum().item())
                if n_rem == 0:
                    break
                if n_rem < int(cur_n * 0.78):
                    cur_n = self._compact_prefix(cur_n, orig_idx)

        # Un-permute results back to the caller's original scenario indices
        inv = torch.argsort(orig_idx)
        m0 = (self.u_cost * (self.alive & (self.team == 0)).float()).sum(dim=1)[inv]
        m1 = (self.u_cost * (self.alive & (self.team == 1)).float()).sum(dim=1)[inv]
        c0 = (self.alive & (self.team == 0)).sum(dim=1)[inv]
        c1 = (self.alive & (self.team == 1)).sum(dim=1)[inv]
        return {
            'winner': self.winner[inv].clone(),
            'elapsed_frames': (self.elapsed_s[inv] * 30.0).round().to(torch.int32),
            'c0': c0,
            'c1': c1,
            'm0': m0,
            'm1': m1,
            'i0': self.init_metal[inv, 0].clone(),
            'i1': self.init_metal[inv, 1].clone(),
            'd0': self.dmg_dealt[inv, 0].clone(),
            'd1': self.dmg_dealt[inv, 1].clone(),
        }

    @torch.inference_mode()
    def fog_of_war_masks(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(in_los [N, 2, M], in_radar [N, 2, M])`` visibility masks for both seats."""
        dmat = torch.cdist(self.pos, self.pos)  # [N, M, M]
        in_los = torch.zeros((self.N, 2, self.M), dtype=torch.bool, device=self.device)
        in_rad = torch.zeros((self.N, 2, self.M), dtype=torch.bool, device=self.device)
        for t in (0, 1):
            own = self.alive & (self.team == t)
            los_hit = (dmat <= self.u_los[:, :, None]) & own[:, :, None]
            rad_hit = (dmat <= self.u_radar[:, :, None]) & own[:, :, None]
            in_los[:, t, :] = (los_hit.any(dim=1) | own) & self.alive
            in_rad[:, t, :] = rad_hit.any(dim=1) & self.alive & ~in_los[:, t, :]
        return in_los, in_rad

    @torch.inference_mode()
    def apply_orders(
        self,
        env_idx: torch.Tensor,
        unit_mask: torch.Tensor,
        stance: int | torch.Tensor,
        target_xy: torch.Tensor,
    ) -> None:
        """Apply batched GPU orders to selected units without CPU round-trips."""
        sel = self.alive[env_idx] & unit_mask
        if isinstance(stance, int):
            self.stance[env_idx] = torch.where(sel, torch.full_like(self.stance[env_idx], stance), self.stance[env_idx])
        else:
            self.stance[env_idx] = torch.where(sel, stance.to(torch.int8), self.stance[env_idx])
        self.order_pos[env_idx] = torch.where(sel[:, :, None], target_xy, self.order_pos[env_idx])

    def state_memory_bytes(self) -> int:
        """Exact VRAM/RAM bytes allocated by simulator state tensors."""
        total = 0
        for v in self.__dict__.values():
            if torch.is_tensor(v):
                total += v.numel() * v.element_size()
        return total
