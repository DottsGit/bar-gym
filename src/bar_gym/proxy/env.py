"""Gymnasium-style batched GPU/CPU proxy environment running alongside ``bar_gym.BarEnv``.

Provides a zero-Spring, hyper-parallelizable ``ProxyVecEnv`` that mirrors ``bar_gym``'s
conceptual interface (reset, step, reward, fog-of-war observations, order dispatch) while
running hundreds to thousands of games simultaneously in GPU VRAM (~15–80 KB/game).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import torch

from bar_gym.proxy.assets import AssetTables, load_assets
from bar_gym.proxy.sim import GpuProxySim, STANCE_FIGHT, SimParams


@dataclass
class ProxyConfig:
    """Configuration for ``ProxyVecEnv``."""

    assets_path: str | Path
    num_envs: int = 256
    max_units: int = 128
    device: str = 'auto'
    sim_dt: float = 0.2            # 5 Hz internal physics tick (6 Recoil frames/tick)
    decision_hz: float = 2.0       # 2 Hz decision cadence (0.5s/step; matches BarEnv cadence=15)
    max_time_s: float = 600.0      # 10 game-minutes
    enable_econ: bool = True
    seed: int = 42
    params: SimParams | None = None


class ProxyVecEnv:
    """Hyper-parallelizable GPU/CPU vectorized BAR proxy environment.

    Exposes both:
      * **Zero-copy GPU tensor observations** (``get_tensor_obs()``) for maximum RL throughput
        with ``Policy4`` or lightweight PyTorch policies (no JSON, no CPU round-trip).
      * **Optional dict observation adapter** (``get_dict_obs(env_idx)``) compatible with
        ``bar_gym.LiveViewer`` and legacy policy wrappers.
    """

    def __init__(self, config: ProxyConfig) -> None:
        self.config = config
        if config.device == 'auto':
            dev = 'cuda' if torch.cuda.is_available() else 'cpu'
        else:
            dev = config.device
        self.device = torch.device(dev)
        raw_assets = load_assets(config.assets_path)
        self.assets = AssetTables.from_dict(raw_assets, device=self.device)
        self.sim = GpuProxySim(
            self.assets,
            num_envs=config.num_envs,
            max_units=config.max_units,
            params=config.params,
            enable_econ=config.enable_econ,
            seed=config.seed,
        )
        self.ticks_per_step = max(1, int(round((1.0 / config.decision_hz) / config.sim_dt)))
        self.step_dt = (1.0 / config.decision_hz) / self.ticks_per_step

    @property
    def num_envs(self) -> int:
        return self.sim.N

    @property
    def max_units(self) -> int:
        return self.sim.M

    def reset_scenarios(self, scenarios: Sequence[dict[str, Any]]) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
        """Reset all ``num_envs`` environments from a list of initial unit scenario dicts."""
        self.sim.load_scenarios(scenarios)
        return self.get_tensor_obs(seat=0), {'frame': self.sim.elapsed_s * 30.0}

    @torch.inference_mode()
    def step(
        self,
        orders: dict[str, torch.Tensor] | None = None,
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
        """Apply optional batched GPU orders and advance ``ticks_per_step`` simulation ticks.

        ``orders`` (optional dict of GPU tensors):
          - ``env_idx``: ``[K]`` int64 env indices
          - ``unit_mask``: ``[K, M]`` bool selected unit mask
          - ``stance``: ``int`` or ``[K, M]`` int8 stance (0=HOLD, 1=FIGHT, 2=RUSH, 3=MOVE)
          - ``target_xy``: ``[K, M, 2]`` float32 target coordinates
        """
        prev_done = self.sim.done.clone()
        if orders is not None and len(orders) > 0:
            self.sim.apply_orders(
                orders['env_idx'],
                orders['unit_mask'],
                orders.get('stance', STANCE_FIGHT),
                orders['target_xy'],
            )
        for _ in range(self.ticks_per_step):
            self.sim.step_tick(dt=self.step_dt, max_time_s=self.config.max_time_s)

        newly_done = self.sim.done & ~prev_done
        rewards = torch.zeros((self.sim.N,), dtype=torch.float32, device=self.device)
        rewards = torch.where(newly_done & (self.sim.winner == 0), torch.ones_like(rewards), rewards)
        rewards = torch.where(newly_done & (self.sim.winner == 1), -torch.ones_like(rewards), rewards)

        truncated = self.sim.done & (self.sim.elapsed_s >= self.config.max_time_s)
        terminated = self.sim.done & ~truncated
        obs = self.get_tensor_obs(seat=0)
        info = {
            'frame': (self.sim.elapsed_s * 30.0).round().to(torch.int32),
            'winner': self.sim.winner,
            'dmg_dealt': self.sim.dmg_dealt,
        }
        return obs, rewards, terminated, truncated, info

    @torch.inference_mode()
    def get_tensor_obs(self, seat: int = 0) -> dict[str, torch.Tensor]:
        """Zero-copy fog-of-war GPU tensor observation for ``seat`` (0 or 1)."""
        in_los, in_rad = self.sim.fog_of_war_masks()
        vis_los = in_los[:, seat, :]
        vis_rad = in_rad[:, seat, :]
        visible = vis_los | vis_rad
        own = self.sim.alive & (self.sim.team == seat)
        # rel: 0=own, 2=visible enemy, 3=radar blip
        rel = torch.where(own, torch.zeros_like(self.sim.team), torch.where(vis_los, torch.full_like(self.sim.team, 2), torch.full_like(self.sim.team, 3)))
        hp_obs = torch.where(vis_los, self.sim.hp, torch.full_like(self.sim.hp, -1.0))
        def_obs = torch.where(vis_los, self.sim.def_id, torch.zeros_like(self.sim.def_id))
        return {
            'def_id': def_obs,
            'rel': rel,
            'pos': self.sim.pos,
            'vel': torch.where(vis_los[:, :, None], self.sim.vel, torch.zeros_like(self.sim.vel)),
            'hp': hp_obs,
            'max_hp': torch.where(vis_los, self.sim.max_hp, torch.full_like(self.sim.max_hp, -1.0)),
            'valid': visible,
            'econ': self.sim.econ[:, seat, :],
            'elapsed_s': self.sim.elapsed_s,
        }

    def get_dict_obs(self, env_idx: int = 0, seat: int = 0) -> dict[str, Any]:
        """Convert one environment's GPU state to a ``BarEnv``-compatible Python observation dict."""
        obs_t = self.get_tensor_obs(seat=seat)
        valid = obs_t['valid'][env_idx].cpu().numpy()
        def_id = obs_t['def_id'][env_idx].cpu().numpy()
        rel = obs_t['rel'][env_idx].cpu().numpy()
        pos = obs_t['pos'][env_idx].cpu().numpy()
        vel = obs_t['vel'][env_idx].cpu().numpy()
        hp = obs_t['hp'][env_idx].cpu().numpy()
        max_hp = obs_t['max_hp'][env_idx].cpu().numpy()
        team = self.sim.team[env_idx].cpu().numpy()
        econ = obs_t['econ'][env_idx].cpu().numpy()
        frame = int(round(float(obs_t['elapsed_s'][env_idx].item()) * 30.0))

        units: list[dict[str, Any]] = []
        for i in range(self.sim.M):
            if not valid[i]:
                continue
            units.append({
                'id': i + 1,
                'def': int(def_id[i]),
                'team': int(team[i]),
                'x': float(pos[i, 0]),
                'y': 0.0,
                'z': float(pos[i, 1]),
                'vx': float(vel[i, 0]),
                'vz': float(vel[i, 1]),
                'rel': int(rel[i]),
                'hp': float(hp[i]),
                'maxhp': float(max_hp[i]),
                'build': 1.0,
            })
        return {
            'frame': frame,
            'team': seat,
            'units': units,
            'resources': {
                'metal': {'cur': float(econ[0]), 'stor': float(econ[1]), 'inc': float(econ[2])},
                'energy': {'cur': float(econ[3]), 'stor': float(econ[4]), 'inc': float(econ[5])},
            },
        }
