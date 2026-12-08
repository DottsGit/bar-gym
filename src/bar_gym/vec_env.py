"""Vectorized parallel environments for running N headless Recoil engines concurrently."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from typing import Any, Callable, Sequence

from bar_gym.config import BarGymConfig
from bar_gym.env import BarEnv


class SyncBarVecEnv:
    """Sequential vector wrapper over N ``BarEnv`` instances (useful for debugging/unit tests)."""

    def __init__(self, envs: Sequence[BarEnv], auto_reset: bool = False) -> None:
        self.envs = list(envs)
        self.num_envs = len(self.envs)
        self.auto_reset = bool(auto_reset)

    def reset(
        self,
        *,
        seeds: Sequence[int | None] | None = None,
        options: Sequence[dict[str, Any] | None] | None = None,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        obs_list, info_list = [], []
        for i, env in enumerate(self.envs):
            s = seeds[i] if seeds is not None else None
            o = options[i] if options is not None else None
            obs, info = env.reset(seed=s, options=o)
            obs_list.append(obs)
            info_list.append(info)
        return obs_list, info_list

    def step(
        self,
        actions: Sequence[Any],
    ) -> tuple[list[dict[str, Any]], list[float], list[bool], list[bool], list[dict[str, Any]]]:
        if len(actions) != self.num_envs:
            raise ValueError(f'Expected {self.num_envs} actions, got {len(actions)}')
        obs_list, rew_list, term_list, trunc_list, info_list = [], [], [], [], []
        for env, act in zip(self.envs, actions):
            obs, rew, term, trunc, info = env.step(act)
            if self.auto_reset and (term or trunc):
                info['final_observation'] = obs
                obs, reset_info = env.reset()
                info['reset_info'] = reset_info
            obs_list.append(obs)
            rew_list.append(rew)
            term_list.append(term)
            trunc_list.append(trunc)
            info_list.append(info)
        return obs_list, rew_list, term_list, trunc_list, info_list

    def close(self) -> None:
        for env in self.envs:
            env.close()

    def __enter__(self) -> 'SyncBarVecEnv':
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()


class AsyncBarVecEnv:
    """Thread-parallel vector wrapper running N headless Recoil engine subprocesses simultaneously.

    Because every Recoil engine is its own native OS process communicating over a lightweight TCP
    socket, a thread pool in Python releases the GIL during all engine simulation and socket waits,
    giving full multi-core scaling with ~0 Python worker RAM overhead (unlike multiprocessing).
    """

    def __init__(
        self,
        configs: Sequence[BarGymConfig],
        reward_fn: Callable[[dict[str, Any], dict[str, Any] | None, dict[str, Any]], float] | None = None,
        widget_config_fn: Callable[[Any], None] | None = None,
        auto_reset: bool = False,
    ) -> None:
        self.envs = [BarEnv(cfg, reward_fn=reward_fn, widget_config_fn=widget_config_fn) for cfg in configs]
        self.num_envs = len(self.envs)
        self.auto_reset = bool(auto_reset)
        self._pool = ThreadPoolExecutor(max_workers=max(1, self.num_envs), thread_name_prefix='bar-gym-env')

    @classmethod
    def from_base_config(
        cls,
        base_config: BarGymConfig,
        num_envs: int,
        cpu_sets: Sequence[Sequence[int]] | None = None,
        **kwargs: Any,
    ) -> 'AsyncBarVecEnv':
        configs: list[BarGymConfig] = []
        for i in range(int(num_envs)):
            cpus = cpu_sets[i % len(cpu_sets)] if cpu_sets else base_config.cpus
            work_dir = (
                f'{base_config.work_dir}-{i}' if base_config.work_dir is not None else None
            )
            configs.append(replace(base_config, cpus=cpus, work_dir=work_dir))
        return cls(configs, **kwargs)

    def reset(
        self,
        *,
        seeds: Sequence[int | None] | None = None,
        options: Sequence[dict[str, Any] | None] | None = None,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        futs = [
            self._pool.submit(
                env.reset,
                seed=(seeds[i] if seeds is not None else None),
                options=(options[i] if options is not None else None),
            )
            for i, env in enumerate(self.envs)
        ]
        results = [f.result() for f in futs]
        return [r[0] for r in results], [r[1] for r in results]

    def _step_one(self, env: BarEnv, act: Any) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        obs, rew, term, trunc, info = env.step(act)
        if self.auto_reset and (term or trunc):
            info['final_observation'] = obs
            obs, reset_info = env.reset()
            info['reset_info'] = reset_info
        return obs, rew, term, trunc, info

    def step(
        self,
        actions: Sequence[Any],
    ) -> tuple[list[dict[str, Any]], list[float], list[bool], list[bool], list[dict[str, Any]]]:
        if len(actions) != self.num_envs:
            raise ValueError(f'Expected {self.num_envs} actions, got {len(actions)}')
        futs = [self._pool.submit(self._step_one, env, act) for env, act in zip(self.envs, actions)]
        results = [f.result() for f in futs]
        return (
            [r[0] for r in results],
            [r[1] for r in results],
            [r[2] for r in results],
            [r[3] for r in results],
            [r[4] for r in results],
        )

    def close(self) -> None:
        futs = [self._pool.submit(env.close) for env in self.envs]
        for f in futs:
            try:
                f.result()
            except Exception:
                pass
        self._pool.shutdown(wait=True)

    def __enter__(self) -> 'AsyncBarVecEnv':
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()
