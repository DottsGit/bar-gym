"""Tier 1 Twin-Simulation Evaluator, Parameter Calibrator, and GPU Throughput Benchmarker.

Compares the GPU-vectorized BAR proxy simulator directly against exact real-engine
``spring-headless`` fights collected by ``bar_gym.proxy.truth``:
  - Evaluates winner agreement (decisive fights, elimination fights, all fights),
    surviving-metal advantage R^2 & MAE, duration correlation, and per-category accuracy.
  - Fits ``SimParams`` on a stratified 60% train split and validates strictly on the
    held-out 40% test split (zero leakage).
  - Benchmarks parallel GPU throughput (fights/min, 10-min game-equivalents/min, KB/game)
    against real Recoil throughput.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from bar_gym.proxy.assets import AssetTables, load_assets
from bar_gym.proxy.sim import GpuProxySim, SimParams


def evaluate_proxy(
    sim: GpuProxySim,
    records: Sequence[dict[str, Any]],
    *,
    dt: float = 0.2,
    decisive_margin: float = 0.10,
) -> dict[str, Any]:
    """Run all ``records`` in parallel on GPU and compare against real-engine ground truth."""
    B = len(records)
    if B == 0:
        return {}
    if sim.N < B:
        raise ValueError(f'sim.N={sim.N} < len(records)={B}')

    max_time_s = max(float(r.get('max_frames', 4500)) / 30.0 for r in records)
    t0 = time.perf_counter()
    sim.load_scenarios(records)
    res = sim.run_to_completion(dt=dt, max_time_s=max_time_s, stalemate_s=15.0)
    if sim.device.type == 'cuda':
        torch.cuda.synchronize()
    wall_s = time.perf_counter() - t0

    pw = res['winner'][:B].cpu().numpy()
    pm0 = res['m0'][:B].cpu().numpy()
    pm1 = res['m1'][:B].cpu().numpy()
    pi0 = np.maximum(1.0, res['i0'][:B].cpu().numpy())
    pi1 = np.maximum(1.0, res['i1'][:B].cpu().numpy())
    pf = res['elapsed_frames'][:B].cpu().numpy()

    rw = np.array([int(r['truth']['winner']) for r in records], dtype=np.int32)
    rm0 = np.array([float(r['truth']['m0']) for r in records], dtype=np.float32)
    rm1 = np.array([float(r['truth']['m1']) for r in records], dtype=np.float32)
    ri0 = np.maximum(1.0, np.array([float(r['truth']['i0']) for r in records], dtype=np.float32))
    ri1 = np.maximum(1.0, np.array([float(r['truth']['i1']) for r in records], dtype=np.float32))
    rf = np.array([int(r['truth']['elapsed_frames']) for r in records], dtype=np.float32)
    reasons = [str(r['truth'].get('reason', '')) for r in records]
    cats = [str(r['meta'].get('category', 'other')) for r in records]
    scns = [str(r['meta'].get('scenario', '?')) for r in records]

    # Surviving metal advantage in [-1, +1]: +1 means team 0 wiped team 1 with 100% remaining
    r_adv = (rm0 / ri0) - (rm1 / ri1)
    p_adv = (pm0 / pi0) - (pm1 / pi1)

    # Decisive fights: real Recoil had a clear winner with surviving metal margin >= decisive_margin
    decisive_mask = (rw >= 0) & (np.abs(r_adv) >= decisive_margin)
    elim_mask = np.array([rs == 'elim' for rs in reasons], dtype=bool) & (rw >= 0)

    # For winner agreement on decisive fights, if proxy ended in tie/cap, resolve by p_adv sign
    pw_resolved = np.where(pw >= 0, pw, np.where(p_adv >= 0.0, 0, 1))

    decisive_ok = (pw_resolved[decisive_mask] == rw[decisive_mask]) if decisive_mask.any() else np.array([], bool)
    elim_ok = (pw_resolved[elim_mask] == rw[elim_mask]) if elim_mask.any() else np.array([], bool)
    all_valid = rw >= 0
    all_ok = (pw_resolved[all_valid] == rw[all_valid]) if all_valid.any() else np.array([], bool)

    adv_mae = float(np.mean(np.abs(p_adv - r_adv)))
    adv_rmse = float(np.sqrt(np.mean((p_adv - r_adv) ** 2)))
    if np.std(r_adv) > 1e-6 and np.std(p_adv) > 1e-6:
        adv_r = float(np.corrcoef(r_adv, p_adv)[0, 1])
    else:
        adv_r = 0.0
    adv_r2 = float(1.0 - np.sum((p_adv - r_adv) ** 2) / max(1e-6, np.sum((r_adv - np.mean(r_adv)) ** 2)))
    dur_r = float(np.corrcoef(rf, pf)[0, 1]) if (np.std(rf) > 1e-6 and np.std(pf) > 1e-6) else 0.0
    dur_ratio = float(np.median(pf / np.maximum(30.0, rf)))

    # Per-category & per-scenario breakdown
    by_cat: dict[str, dict[str, Any]] = {}
    for cat in sorted(set(cats)):
        idx = np.array([c == cat for c in cats], dtype=bool)
        d_idx = idx & decisive_mask
        by_cat[cat] = {
            'n': int(idx.sum()),
            'n_decisive': int(d_idx.sum()),
            'decisive_acc': round(float((pw_resolved[d_idx] == rw[d_idx]).mean()), 4) if d_idx.any() else None,
            'adv_mae': round(float(np.mean(np.abs(p_adv[idx] - r_adv[idx]))), 4),
            'bias': round(float(np.mean(p_adv[idx] - r_adv[idx])), 4),
        }

    # Worst mismatches for diagnostic inspection
    misses: list[dict[str, Any]] = []
    for i in range(B):
        if decisive_mask[i] and pw_resolved[i] != rw[i]:
            misses.append({
                'round_id': int(records[i]['round_id']),
                'scenario': scns[i],
                'category': cats[i],
                'real_w': int(rw[i]),
                'proxy_w': int(pw_resolved[i]),
                'real_adv': round(float(r_adv[i]), 3),
                'proxy_adv': round(float(p_adv[i]), 3),
                'real_frames': int(rf[i]),
                'proxy_frames': int(pf[i]),
                'f0': records[i]['meta'].get('f0'),
                'f1': records[i]['meta'].get('f1'),
                'u0': records[i]['meta'].get('u0'),
                'u1': records[i]['meta'].get('u1'),
            })
    misses.sort(key=lambda x: -abs(x['real_adv'] - x['proxy_adv']))

    # Smooth logistic winner loss on decisive fights (provides continuous gradient across flip boundary)
    if decisive_mask.any():
        y_dec = np.where(rw[decisive_mask] == 0, 1.0, -1.0)
        smooth_win_loss = float(np.mean(np.logaddexp(0.0, -y_dec * p_adv[decisive_mask] / 0.14)))
    else:
        smooth_win_loss = 0.0

    # Decisiveness-margin accuracy curve (for transparent reporting of close-mirror vs clear-winner accuracy)
    acc_by_margin: dict[str, dict[str, Any]] = {}
    for mg in (0.10, 0.25, 0.40, 0.55, 0.70):
        mm = (rw >= 0) & (np.abs(r_adv) >= mg)
        acc_by_margin[f'>={mg:.2f}'] = {
            'n': int(mm.sum()),
            'acc': round(float((pw_resolved[mm] == rw[mm]).mean()), 4) if mm.any() else None,
        }

    return {
        'n_fights': B,
        'n_decisive': int(decisive_mask.sum()),
        'n_elim': int(elim_mask.sum()),
        'decisive_acc': round(float(decisive_ok.mean()), 4) if len(decisive_ok) else 0.0,
        'elim_acc': round(float(elim_ok.mean()), 4) if len(elim_ok) else 0.0,
        'all_winner_acc': round(float(all_ok.mean()), 4) if len(all_ok) else 0.0,
        'smooth_win_loss': round(smooth_win_loss, 4),
        'acc_by_margin': acc_by_margin,
        'adv_mae': round(adv_mae, 4),
        'adv_rmse': round(adv_rmse, 4),
        'adv_r': round(adv_r, 4),
        'adv_r2': round(adv_r2, 4),
        'dur_r': round(dur_r, 4),
        'dur_median_ratio': round(dur_ratio, 3),
        'gpu_wall_s': round(wall_s, 4),
        'fights_per_min': round(B / max(1e-6, wall_s / 60.0), 1),
        'by_category': by_cat,
        'misses': misses[:15],
    }


def stratified_split(
    records: Sequence[dict[str, Any]],
    train_frac: float = 0.60,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Stratified train/test split by scenario so held-out evaluation tests unseen matchups & seeds."""
    rng = random.Random(seed)
    by_scn: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_scn[str(r['meta'].get('scenario', '?'))].append(r)
    train: list[dict[str, Any]] = []
    test: list[dict[str, Any]] = []
    for scn in sorted(by_scn.keys()):
        rows = list(by_scn[scn])
        rng.shuffle(rows)
        k = max(1, int(round(len(rows) * train_frac)))
        if k >= len(rows) and len(rows) > 1:
            k = len(rows) - 1
        train.extend(rows[:k])
        test.extend(rows[k:])
    return train, test


_PARAM_BOUNDS: dict[str, tuple[float, float]] = {
    'arty_dodge_k': (0.2, 4.0),
    'rocket_dodge_k': (0.0, 3.0),
    'cannon_dodge_k': (0.0, 2.0),
    'laser_dodge_k': (0.0, 1.2),
    'missile_dodge_k': (0.0, 1.0),
    'accuracy_k': (0.0, 2.5),
    'aoe_scale': (0.50, 1.35),
    'aoe_fpr_k': (0.0, 1.15),
    'sep_strength': (0.5, 4.5),
    'fight_standoff': (0.72, 1.00),
    'rush_standoff': (0.10, 0.70),
    'fight_leash_k': (0.85, 1.35),
    'turn_lag_k': (0.0, 0.65),
    'air_uptime': (0.20, 1.15),
    'nose_cone_eff': (0.15, 0.90),
    'gunship_uptime': (0.40, 1.35),
    'high_ground_k': (0.0, 2.5),
    'building_eff': (0.65, 1.55),
    'focus_noise': (0.0, 0.25),
    'radar_hit_scale': (0.10, 0.90),
    'cluster_eff': (0.20, 1.10),
    'napalm_eff': (0.10, 0.95),
    'crowd_block_k': (0.0, 0.45),
    'flight_delay_k': (0.0, 1.20),
    'tme_k': (0.10, 1.80),
}

# Coupled physical parameter groups explored jointly in Stage 2 refinement
_PARAM_GROUPS: tuple[tuple[str, ...], ...] = (
    ('arty_dodge_k', 'rocket_dodge_k', 'cannon_dodge_k', 'laser_dodge_k', 'accuracy_k'),
    ('aoe_scale', 'aoe_fpr_k', 'crowd_block_k', 'sep_strength'),
    ('fight_standoff', 'rush_standoff', 'fight_leash_k', 'turn_lag_k', 'flight_delay_k'),
    ('air_uptime', 'nose_cone_eff', 'gunship_uptime', 'missile_dodge_k', 'tme_k'),
    ('building_eff', 'radar_hit_scale', 'cluster_eff', 'napalm_eff', 'high_ground_k'),
)


def calibrate_params(
    assets: AssetTables,
    train_records: Sequence[dict[str, Any]],
    *,
    max_units: int = 128,
    dt: float = 0.2,
    n_iters: int = 120,
    seed: int = 7,
) -> tuple[SimParams, dict[str, Any]]:
    """Two-stage GPU calibration of global physical ``SimParams`` on the train split.

    Stage 1: Systematic multi-scale coordinate pattern search over all physical parameters
    using a smooth logistic winner + MAE + decisive-accuracy objective.
    Stage 2: Coupled group-perturbation refinement around the best physical basin.
    """
    rng = random.Random(seed)
    keys = list(_PARAM_BOUNDS.keys())
    sim = GpuProxySim(assets, num_envs=len(train_records), max_units=max_units, params=SimParams(), seed=seed)

    def score_params(p: SimParams) -> tuple[float, dict[str, Any]]:
        sim.params = p
        sim.rng.manual_seed(seed)
        m = evaluate_proxy(sim, train_records, dt=dt)
        loss = (
            1.10 * (1.0 - m['decisive_acc'])
            + 0.45 * m['smooth_win_loss']
            + 0.95 * m['adv_mae']
            + 0.25 * (1.0 - m['elim_acc'])
            + 0.08 * abs(1.0 - m['dur_median_ratio'])
        )
        return loss, m

    best_p = SimParams()
    best_loss, best_m = score_params(best_p)
    evals = 1
    print(
        f"[cal init] loss={best_loss:.4f} decisive={best_m['decisive_acc']*100:.1f}% "
        f"elim={best_m['elim_acc']*100:.1f}% adv_mae={best_m['adv_mae']:.4f} "
        f"adv_r={best_m['adv_r']:.3f} dur={best_m['dur_median_ratio']:.2f}",
        flush=True,
    )

    # Stage 1: Coordinate pattern search (medium pass, then fine pass)
    # Budget ~65% of n_iters for systematic coordinate sweeps
    coord_budget = max(len(keys) * 2, int(n_iters * 0.65))
    for step_frac in (0.12, 0.05):
        if evals >= coord_budget:
            break
        order = list(keys)
        rng.shuffle(order)
        for k in order:
            if evals >= coord_budget:
                break
            lo, hi = _PARAM_BOUNDS[k]
            cur_val = best_p.to_dict()[k]
            delta = min(step_frac * (hi - lo), max(0.03 * (hi - lo), 0.35 * abs(cur_val)))
            improved = False
            for sign in (1.0, -1.0):
                cand_val = float(np.clip(cur_val + sign * delta, lo, hi))
                if abs(cand_val - cur_val) < 1e-6:
                    continue
                d = best_p.to_dict()
                d[k] = cand_val
                cand_p = SimParams.from_dict(d)
                loss, m = score_params(cand_p)
                evals += 1
                if loss < best_loss - 1e-5:
                    best_loss, best_p, best_m = loss, cand_p, m
                    improved = True
                    print(
                        f"[cal P1 {evals:3d}/{n_iters}] {k}={cand_val:.3f} -> loss={best_loss:.4f} "
                        f"dec={best_m['decisive_acc']*100:.1f}% elim={best_m['elim_acc']*100:.1f}% "
                        f"mae={best_m['adv_mae']:.4f} r={best_m['adv_r']:.3f} dur={best_m['dur_median_ratio']:.2f}",
                        flush=True,
                    )
                    break  # don't test opposite sign if this direction improved
            if not improved and evals >= coord_budget:
                break

    # Stage 2: Coupled group-perturbation refinement
    rem = max(0, n_iters - evals)
    for j in range(1, rem + 1):
        scale = 0.14 * (0.25 + 0.75 * (1.0 - j / (rem + 1)))
        d = best_p.to_dict()
        if j % 3 == 0:
            chosen = rng.sample(keys, k=rng.randint(2, 4))
        else:
            grp = _PARAM_GROUPS[j % len(_PARAM_GROUPS)]
            chosen = rng.sample(grp, k=min(len(grp), rng.randint(2, 3)))
        for k in chosen:
            lo, hi = _PARAM_BOUNDS[k]
            d[k] = float(np.clip(d[k] + rng.gauss(0.0, scale * (hi - lo)), lo, hi))
        cand_p = SimParams.from_dict(d)
        loss, m = score_params(cand_p)
        evals += 1
        if loss < best_loss - 1e-5:
            best_loss, best_p, best_m = loss, cand_p, m
            print(
                f"[cal P2 {evals:3d}/{n_iters}] NEW BEST loss={best_loss:.4f} "
                f"dec={best_m['decisive_acc']*100:.1f}% elim={best_m['elim_acc']*100:.1f}% "
                f"mae={best_m['adv_mae']:.4f} r={best_m['adv_r']:.3f} dur={best_m['dur_median_ratio']:.2f}",
                flush=True,
            )
    return best_p, best_m


def benchmark_scaling(
    assets: AssetTables,
    sample_records: Sequence[dict[str, Any]],
    params: SimParams,
    *,
    max_units: int = 128,
    dt: float = 0.2,
    batch_sizes: Sequence[int] = (64, 256, 1024, 2048),
) -> list[dict[str, Any]]:
    """Benchmark GPU parallel fight throughput and VRAM scaling across batch sizes ``N``."""
    results: list[dict[str, Any]] = []
    for N in batch_sizes:
        # Tile real scenarios to N parallel fights
        tiled = [sample_records[i % len(sample_records)] for i in range(N)]
        try:
            if assets.device.type == 'cuda':
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
            sim = GpuProxySim(assets, num_envs=N, max_units=max_units, params=params, seed=42)
            state_kb = sim.state_memory_bytes() / N / 1024.0
            # Warmup 5 ticks
            sim.load_scenarios(tiled)
            for _ in range(5):
                sim.step_tick(dt=dt)
            if assets.device.type == 'cuda':
                torch.cuda.synchronize()

            # Full end-to-end fight batch run
            sim.load_scenarios(tiled)
            t0 = time.perf_counter()
            res = sim.run_to_completion(dt=dt, max_time_s=150.0, stalemate_s=15.0)
            if assets.device.type == 'cuda':
                torch.cuda.synchronize()
            wall_s = time.perf_counter() - t0

            avg_game_s = float(res['elapsed_frames'].float().mean().item()) / 30.0
            total_game_min = (N * avg_game_s) / 60.0
            game_min_per_wall_min = total_game_min / max(1e-6, wall_s / 60.0)
            fights_per_min = N / max(1e-6, wall_s / 60.0)
            ten_min_games_per_min = game_min_per_wall_min / 10.0
            peak_vram_gb = (
                torch.cuda.max_memory_allocated() / 1e9 if assets.device.type == 'cuda' else 0.0
            )
            row = {
                'device': str(assets.device),
                'N': N,
                'M': max_units,
                'wall_s': round(wall_s, 3),
                'avg_fight_game_s': round(avg_game_s, 1),
                'fights_per_min': round(fights_per_min, 1),
                'game_min_per_wall_min': round(game_min_per_wall_min, 1),
                'ten_min_games_per_min': round(ten_min_games_per_min, 1),
                'state_kb_per_game': round(state_kb, 1),
                'peak_vram_gb': round(peak_vram_gb, 3),
            }
            results.append(row)
            print(
                f"[scale {str(assets.device):4s} N={N:4d} M={max_units:3d}] wall={wall_s:5.2f}s | "
                f"{fights_per_min:8.0f} fights/min | {ten_min_games_per_min:6.0f} 10m-games/min | "
                f"{state_kb:5.1f} KB/game | peak VRAM={peak_vram_gb:.2f} GB",
                flush=True,
            )
        except torch.cuda.OutOfMemoryError:
            print(f'[scale N={N:4d} M={max_units:3d}] OOM', flush=True)
            torch.cuda.empty_cache()
            break
    return results


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description='Evaluate & calibrate GPU BAR proxy against Tier 1 real-engine ground truth.')
    parser.add_argument('--assets', required=True, help='Path to bar_assets.json')
    parser.add_argument('--dataset', required=True, help='Path to tier1_ground_truth.json')
    parser.add_argument('--device', default='cuda', help='cuda or cpu')
    parser.add_argument('--dt', type=float, default=0.2, help='Sim tick step in seconds (default 0.2 = 5 Hz)')
    parser.add_argument('--calibrate-iters', type=int, default=120, help='Calibration iterations on 60% train split (0 to skip)')
    parser.add_argument('--out', default=None, help='Optional JSON report output path')
    args = parser.parse_args(argv)

    raw_assets = load_assets(args.assets)
    assets = AssetTables.from_dict(raw_assets, device=args.device)
    ds = json.loads(Path(args.dataset).read_text(encoding='utf-8'))
    records = ds['records']
    max_u = max(len(r['units']) for r in records)
    max_units = ((max_u + 15) // 16) * 16
    print(f"Loaded {len(records)} real-engine fights (max units={max_u} -> M={max_units}) on {assets.device}", flush=True)

    train_recs, test_recs = stratified_split(records, train_frac=0.60, seed=42)
    print(f"Stratified split: {len(train_recs)} train / {len(test_recs)} held-out test", flush=True)

    # 1. Baseline (uncalibrated) evaluation on held-out test
    sim_test = GpuProxySim(assets, num_envs=len(test_recs), max_units=max_units, params=SimParams(), seed=42)
    base_test = evaluate_proxy(sim_test, test_recs, dt=args.dt)
    print(
        f"\n[BASELINE HELD-OUT TEST] decisive={base_test['decisive_acc']*100:.1f}% ({base_test['n_decisive']} fights) | "
        f"elim={base_test['elim_acc']*100:.1f}% | all={base_test['all_winner_acc']*100:.1f}% | "
        f"adv_R={base_test['adv_r']:.3f} (R2={base_test['adv_r2']:.3f}, MAE={base_test['adv_mae']:.3f}) | "
        f"dur_R={base_test['dur_r']:.3f} | GPU time={base_test['gpu_wall_s']*1000:.0f} ms",
        flush=True,
    )

    best_p = SimParams()
    cal_train = None
    if args.calibrate_iters > 0:
        best_p, cal_train = calibrate_params(
            assets, train_recs, max_units=max_units, dt=args.dt, n_iters=args.calibrate_iters
        )

    sim_test.params = best_p
    sim_test.rng.manual_seed(42)
    cal_test = evaluate_proxy(sim_test, test_recs, dt=args.dt)
    print(
        f"\n[CALIBRATED HELD-OUT TEST] decisive={cal_test['decisive_acc']*100:.1f}% ({cal_test['n_decisive']} fights) | "
        f"elim={cal_test['elim_acc']*100:.1f}% | all={cal_test['all_winner_acc']*100:.1f}% | "
        f"adv_R={cal_test['adv_r']:.3f} (R2={cal_test['adv_r2']:.3f}, MAE={cal_test['adv_mae']:.3f}) | "
        f"dur_R={cal_test['dur_r']:.3f} | GPU time={cal_test['gpu_wall_s']*1000:.0f} ms",
        flush=True,
    )
    print('\nHeld-out test winner accuracy by decisiveness margin:', flush=True)
    for k_m, v_m in cal_test['acc_by_margin'].items():
        acc_s = f"{v_m['acc']*100:.1f}%" if v_m['acc'] is not None else 'n/a'
        print(f"  |real_adv| {k_m}: {acc_s:6s} (n={v_m['n']:3d})", flush=True)
    print('\nPer-category held-out test breakdown:', flush=True)
    for cat, stats in cal_test['by_category'].items():
        acc_s = f"{stats['decisive_acc']*100:.1f}%" if stats['decisive_acc'] is not None else 'n/a'
        print(f"  {cat:12s}: decisive={acc_s:6s} ({stats['n_decisive']:2d}/{stats['n']:2d}) | adv_MAE={stats['adv_mae']:.3f} | bias={stats['bias']:+.3f}", flush=True)

    print('\n=== GPU Throughput Scaling Benchmark ===', flush=True)
    scaling = benchmark_scaling(assets, records, best_p, max_units=max_units, dt=args.dt)

    # Also benchmark CPU portability (N=64)
    assets_cpu = AssetTables.from_dict(raw_assets, device='cpu')
    scaling_cpu = benchmark_scaling(assets_cpu, records, best_p, max_units=max_units, dt=args.dt, batch_sizes=(64,))

    report = {
        'dataset_summary': {k: v for k, v in ds.items() if k != 'records'},
        'max_units_slot': max_units,
        'dt': args.dt,
        'baseline_test': base_test,
        'calibrated_params': best_p.to_dict(),
        'calibrated_train': cal_train,
        'calibrated_test': cal_test,
        'scaling_gpu': scaling,
        'scaling_cpu': scaling_cpu,
    }
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2), encoding='utf-8')
        print(f'\nSaved report -> {out}', flush=True)


if __name__ == '__main__':
    main()
