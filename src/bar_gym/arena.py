"""In-place multi-round arena helper for zero-restart tactical training inside one Recoil engine."""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Callable, Sequence

from bar_gym.config import BarGymConfig
from bar_gym.env import BarEnv


@dataclass
class ArenaRoundSpec:
    """One tactical round specification inside a persistent ``neverend`` Recoil session."""

    round_id: int
    seed: int
    reset_command: str
    max_frames: int = 9000
    metadata: dict[str, Any] = field(default_factory=dict)


class ArenaSession:
    """Runs multiple tactical rounds inside a single Recoil engine without restarting between rounds.

    Requires a synced LuaRules gadget in the game/scenario that handles ``reset_command`` messages
    sent via ``COMMAND_CALL_LUA_RULES`` (removing existing units, spawning the next round's forces,
    and resetting resources) with ``deathmode=neverend``.
    """

    def __init__(self, base_config: BarGymConfig, reward_fn: Callable[..., float] | None = None) -> None:
        cfg = replace(base_config, in_place_reset=True)
        cfg.modoptions = dict(cfg.modoptions, deathmode='neverend')
        self.env = BarEnv(cfg, reward_fn=reward_fn)

    def run_rounds(
        self,
        rounds: Sequence[ArenaRoundSpec],
        policy_fn: Callable[[dict[str, Any], dict[str, Any]], Any],
    ) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        for idx, spec in enumerate(rounds):
            self.env.config.max_frames = spec.max_frames
            obs, info = self.env.reset(
                seed=spec.seed,
                options={'reset_lua_rules_msg': spec.reset_command, 'force_restart': idx == 0},
            )
            total_reward = 0.0
            steps = 0
            terminated = truncated = False
            while not (terminated or truncated):
                action = policy_fn(obs, info)
                obs, reward, terminated, truncated, info = self.env.step(action)
                total_reward += reward
                steps += 1
            results.append(
                {
                    'round_id': spec.round_id,
                    'seed': spec.seed,
                    'steps': steps,
                    'reward': total_reward,
                    'terminated': terminated,
                    'truncated': truncated,
                    'info': info,
                    'metadata': spec.metadata,
                }
            )
        return results

    def close(self) -> None:
        self.env.close()

    def __enter__(self) -> 'ArenaSession':
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()
