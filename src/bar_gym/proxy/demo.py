"""Runnable GPU proxy simulator demo: live side-by-side twin comparison & throughput showcase.

Example:
    python -m bar_gym.proxy.demo \\
        --assets E:/Programming/bar-bot/proxy-eval/bar_assets_32235.json \\
        --dataset E:/Programming/bar-bot/proxy-eval/tier1_ground_truth.json \\
        --params E:/Programming/bar-bot/proxy-eval/tier1_report.json
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Sequence

import torch

from bar_gym.proxy.assets import AssetTables, load_assets
from bar_gym.proxy.env import ProxyConfig, ProxyVecEnv
from bar_gym.proxy.eval_calibrate import evaluate_proxy
from bar_gym.proxy.sim import GpuProxySim, STANCE_RUSH, SimParams


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description='Showcase GPU BAR proxy speed and real-Recoil twin accuracy.')
    parser.add_argument('--assets', required=True, help='Path to bar_assets.json')
    parser.add_argument('--dataset', required=True, help='Path to tier1_ground_truth.json')
    parser.add_argument('--params', default=None, help='Optional JSON report containing calibrated_params')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--batch', type=int, default=1024, help='Parallel GPU games for speed demo')
    parser.add_argument('--dt', type=float, default=0.2, help='Physics tick dt (s)')
    args = parser.parse_args(argv)

    raw_assets = load_assets(args.assets)
    assets = AssetTables.from_dict(raw_assets, device=args.device)
    ds = json.loads(Path(args.dataset).read_text(encoding='utf-8'))
    records = ds['records']

    params = SimParams()
    if args.params and Path(args.params).is_file():
        rep = json.loads(Path(args.params).read_text(encoding='utf-8'))
        if 'calibrated_params' in rep:
            params = SimParams.from_dict(rep['calibrated_params'])

    max_u = max(len(r['units']) for r in records)
    max_units = ((max_u + 15) // 16) * 16

    # 1. Side-by-side examples vs real Spring/Recoil ground truth
    print(f"=== 1. Exact Side-by-Side Examples: Real Spring/Recoil vs GPU Proxy ({assets.device}) ===")
    sim = GpuProxySim(assets, num_envs=len(records), max_units=max_units, params=params, seed=42)
    sim.load_scenarios(records)
    res = sim.run_to_completion(dt=args.dt, max_time_s=150.0, stalemate_s=15.0)
    if assets.device.type == 'cuda':
        torch.cuda.synchronize()

    shown_cats: set[str] = set()
    print(f"{'Scenario':24s} {'Cat':9s} | {'Real W':6s} {'Proxy W':7s} | {'Real Adv':8s} {'Proxy Adv':9s} | {'Real s':6s} {'Proxy s':7s} | Match")
    print('-' * 98)
    for i, rec in enumerate(records):
        cat = rec['meta']['category']
        scn = rec['meta']['scenario']
        rw = int(rec['truth']['winner'])
        if rw < 0:
            continue
        ri0, ri1 = max(1.0, float(rec['truth']['i0'])), max(1.0, float(rec['truth']['i1']))
        r_adv = float(rec['truth']['m0']) / ri0 - float(rec['truth']['m1']) / ri1
        if abs(r_adv) < 0.12:
            continue
        if len(shown_cats) < 6 and cat in shown_cats and i < len(records) - 10:
            continue
        shown_cats.add(cat)
        pm0, pm1 = float(res['m0'][i].item()), float(res['m1'][i].item())
        pi0, pi1 = max(1.0, float(res['i0'][i].item())), max(1.0, float(res['i1'][i].item()))
        p_adv = pm0 / pi0 - pm1 / pi1
        pw = int(res['winner'][i].item())
        if pw < 0:
            pw = 0 if p_adv >= 0 else 1
        rf_s = float(rec['truth']['elapsed_frames']) / 30.0
        pf_s = float(res['elapsed_frames'][i].item()) / 30.0
        ok = 'OK' if pw == rw else 'MISS'
        print(
            f"{scn:24s} {cat:9s} | T{rw:<5d} T{pw:<6d} | {r_adv:+8.2f} {p_adv:+9.2f} | {rf_s:6.1f} {pf_s:7.1f} | {ok}"
        )
        if len(shown_cats) >= 6 and i >= 12:
            break

    metrics = evaluate_proxy(sim, records, dt=args.dt)
    print(
        f"\nFull Dataset ({metrics['n_fights']} fights): decisive_acc={metrics['decisive_acc']*100:.1f}% "
        f"({metrics['n_decisive']} decisive), adv_R={metrics['adv_r']:.3f}, adv_MAE={metrics['adv_mae']:.3f}"
    )

    # 2. Hyper-parallel GPU throughput demo
    N = int(args.batch)
    tiled = [records[i % len(records)] for i in range(N)]
    print(f"\n=== 2. Hyper-Parallel GPU Demo: N={N} simultaneous fights (M={max_units}) ===")
    if assets.device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    big_sim = GpuProxySim(assets, num_envs=N, max_units=max_units, params=params, seed=42)
    big_sim.load_scenarios(tiled)
    # Warmup
    for _ in range(3):
        big_sim.step_tick(dt=args.dt)
    if assets.device.type == 'cuda':
        torch.cuda.synchronize()

    big_sim.load_scenarios(tiled)
    t0 = time.perf_counter()
    out = big_sim.run_to_completion(dt=args.dt, max_time_s=150.0, stalemate_s=15.0)
    if assets.device.type == 'cuda':
        torch.cuda.synchronize()
    wall_s = time.perf_counter() - t0
    avg_s = float(out['elapsed_frames'].float().mean().item()) / 30.0
    fights_per_min = N / (wall_s / 60.0)
    ten_min_per_min = (N * avg_s / 60.0) / (wall_s / 60.0) / 10.0
    kb_per_game = big_sim.state_memory_bytes() / N / 1024.0
    vram_gb = torch.cuda.max_memory_allocated() / 1e9 if assets.device.type == 'cuda' else 0.0
    print(
        f"Simulated {N} complete fights in {wall_s:.2f}s -> {fights_per_min:,.0f} fights/min "
        f"({ten_min_per_min:,.0f} equiv 10-min games/min) | {kb_per_game:.1f} KB/game | peak VRAM {vram_gb:.2f} GB"
    )

    # 3. Interactive ProxyVecEnv step demo (2 Hz RL loop)
    print("\n=== 3. ProxyVecEnv (2 Hz RL Step Loop with GPU Orders + Fog-of-War) ===")
    env = ProxyVecEnv(ProxyConfig(assets_path=args.assets, num_envs=64, max_units=max_units, device=args.device, params=params))
    obs, _ = env.reset_scenarios(tiled[:64])
    env_idx = torch.arange(64, device=env.device)
    own_mask = obs['rel'] == 0
    center = torch.full((64, max_units, 2), 2048.0, device=env.device)
    t0 = time.perf_counter()
    for _ in range(20):
        obs, rew, term, trunc, info = env.step({'env_idx': env_idx, 'unit_mask': own_mask, 'stance': STANCE_RUSH, 'target_xy': center})
    if assets.device.type == 'cuda':
        torch.cuda.synchronize()
    dt_rl = time.perf_counter() - t0
    print(
        f"64 parallel envs x 20 decision steps (10 game-sec) in {dt_rl*1000:.1f} ms "
        f"({64 * 20 / dt_rl:,.0f} env-steps/s) | sample dict obs units={len(env.get_dict_obs(0)['units'])}"
    )


if __name__ == '__main__':
    main()
