"""Extensive accuracy, real-engine repeatability, and GPU/CPU scaling benchmark for ``bar_gym.proxy``.

Runs a publication-grade empirical evaluation comparing ``GpuProxySim`` against real
``spring-headless`` (Recoil):
  1. Real ``spring-headless`` multi-seed self-consistency ceiling (how often the real
     engine agrees with itself on the exact same army compositions under a new seed).
  2. Strict zero-leakage out-of-sample evaluation (existing held-out split + fresh
     never-seen real-engine validation fights collected after freezing parameters).
  3. Detailed accuracy slicing: decisiveness margin curve, non-mirror vs mirror vs
     budget-tilted matchups, elimination vs stalemate, per-category, per-faction,
     and simulation tick-rate (``dt``) Pareto frontier (10 Hz -> 2 Hz).
  4. Extensive performance matrix: GPU batch scaling (N=1..2048), unit-slot scaling
     (M=32..256), CPU scaling, and 2 Hz ``ProxyVecEnv`` RL step-loop throughput
     (zero-copy GPU tensor obs vs ``BarEnv``-compatible dict obs, with fog-of-war + econ).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from bar_gym.arena import ArenaRoundSpec
from bar_gym.proxy.assets import AssetTables, load_assets
from bar_gym.proxy.env import ProxyConfig, ProxyVecEnv
from bar_gym.proxy.eval_calibrate import evaluate_proxy, stratified_split
from bar_gym.proxy.sim import GpuProxySim, SimParams
from bar_gym.proxy.truth import _run_chunk, collect_tier1_dataset


def query_gpu_load() -> str:
    """Return a concise ``nvidia-smi`` snapshot (utilization, VRAM used, power) if available."""
    try:
        out = subprocess.check_output(
            ['nvidia-smi', '--query-gpu=name,utilization.gpu,memory.used,memory.total,power.draw', '--format=csv,noheader'],
            timeout=5,
        ).decode('utf-8', errors='replace').strip()
        return out.splitlines()[0] if out else 'unknown'
    except Exception:
        return 'unavailable'


def collect_spring_repeatability(
    source_records: Sequence[dict[str, Any]],
    *,
    engine: str | Path,
    game_data: str | Path | Sequence[str | Path],
    base_game: str,
    map_name: str = 'Altair_Crossing_V4.1',
    n_pairs: int = 52,
    workers: int = 2,
    seed_offset: int = 77777,
    out_path: str | Path | None = None,
) -> dict[str, Any]:
    """Replay ``n_pairs`` stratified matchups in real ``spring-headless`` with a fresh seed.

    Measures the real engine's own tactical repeatability ceiling (how often Recoil
    agrees with itself on identical army compositions & stances when spawn/RNG changes).
    """
    mirrors = [r for r in source_records if 'mirror' in str(r['meta'].get('scenario', ''))]
    non_mirrors = [r for r in source_records if 'mirror' not in str(r['meta'].get('scenario', ''))]
    n_mir = min(len(mirrors), n_pairs // 2)
    n_non = min(len(non_mirrors), n_pairs - n_mir)

    # Evenly spaced stratified sample across both subsets
    def _pick(rows: list[dict[str, Any]], k: int) -> list[dict[str, Any]]:
        if k <= 0 or not rows:
            return []
        idx = np.linspace(0, len(rows) - 1, k, dtype=int)
        return [rows[int(i)] for i in idx]

    selected = _pick(mirrors, n_mir) + _pick(non_mirrors, n_non)
    orig_by_id = {int(r['round_id']): r for r in selected}

    specs: list[ArenaRoundSpec] = []
    for r in selected:
        rid = int(r['round_id'])
        meta = r['meta']
        new_seed = int(r['seed']) + int(seed_offset)
        mf = int(r.get('max_frames', 4500))
        cmd = (
            f"TRUTH_RESET round={rid} seed={new_seed} max_frames={mf} "
            f"scn={meta['scenario']} form={meta['form']} s0={meta['s0']} s1={meta['s1']} "
            f"u0={meta['u0']} u1={meta['u1']}"
        )
        specs.append(ArenaRoundSpec(round_id=rid, seed=new_seed, reset_command=cmd, max_frames=mf, metadata=dict(meta)))

    data_dirs = [game_data] if isinstance(game_data, (str, Path)) else list(game_data)
    chunk_sz = max(1, (len(specs) + workers - 1) // max(1, workers))
    chunks = [specs[i : i + chunk_sz] for i in range(0, len(specs), chunk_sz)]

    t0 = time.monotonic()
    replays: list[dict[str, Any]] = []
    if len(chunks) <= 1 or workers <= 1:
        for ch in chunks:
            recs, _ = _run_chunk(ch, engine=engine, game_data=data_dirs, base_game=base_game, map_name=map_name)
            replays.extend(recs)
    else:
        with ThreadPoolExecutor(max_workers=min(workers, len(chunks))) as ex:
            futs = [
                ex.submit(_run_chunk, ch, engine=engine, game_data=data_dirs, base_game=base_game, map_name=map_name)
                for ch in chunks
            ]
            for fut in as_completed(futs):
                recs, _ = fut.result()
                replays.extend(recs)
    wall_s = time.monotonic() - t0

    # Compare original real-engine truth vs replayed real-engine truth
    pairs: list[dict[str, Any]] = []
    a1, a2, w1, w2, is_mir = [], [], [], [], []
    for rep in replays:
        rid = int(rep['round_id'])
        orig = orig_by_id.get(rid)
        if not orig:
            continue
        t_a, t_b = orig['truth'], rep['truth']
        adv_a = float(t_a['m0']) / max(1.0, float(t_a['i0'])) - float(t_a['m1']) / max(1.0, float(t_a['i1']))
        adv_b = float(t_b['m0']) / max(1.0, float(t_b['i0'])) - float(t_b['m1']) / max(1.0, float(t_b['i1']))
        wa = int(t_a['winner'])
        wb = int(t_b['winner'])
        wb_res = wb if wb >= 0 else (0 if adv_b >= 0.0 else 1)
        mir = 'mirror' in str(orig['meta'].get('scenario', ''))
        a1.append(adv_a)
        a2.append(adv_b)
        w1.append(wa)
        w2.append(wb_res)
        is_mir.append(mir)
        pairs.append({
            'round_id': rid,
            'scenario': orig['meta']['scenario'],
            'category': orig['meta']['category'],
            'is_mirror': mir,
            'orig_w': wa,
            'rep_w': wb_res,
            'orig_adv': round(adv_a, 3),
            'rep_adv': round(adv_b, 3),
        })

    a1_arr = np.asarray(a1, dtype=np.float32)
    a2_arr = np.asarray(a2, dtype=np.float32)
    w1_arr = np.asarray(w1, dtype=np.int32)
    w2_arr = np.asarray(w2, dtype=np.int32)
    mir_arr = np.asarray(is_mir, dtype=bool)

    dec = (w1_arr >= 0) & (np.abs(a1_arr) >= 0.10)
    non_m = dec & ~mir_arr
    mir_m = dec & mir_arr
    by_margin = {}
    for mg in (0.10, 0.25, 0.40, 0.55, 0.70):
        mm = (w1_arr >= 0) & (np.abs(a1_arr) >= mg)
        by_margin[f'>={mg:.2f}'] = {
            'n': int(mm.sum()),
            'acc': round(float((w1_arr[mm] == w2_arr[mm]).mean()), 4) if mm.any() else None,
        }

    result = {
        'n_pairs': len(pairs),
        'wall_s': round(wall_s, 1),
        'decisive_n': int(dec.sum()),
        'self_decisive_acc': round(float((w1_arr[dec] == w2_arr[dec]).mean()), 4) if dec.any() else None,
        'self_non_mirror_n': int(non_m.sum()),
        'self_non_mirror_acc': round(float((w1_arr[non_m] == w2_arr[non_m]).mean()), 4) if non_m.any() else None,
        'self_mirror_n': int(mir_m.sum()),
        'self_mirror_acc': round(float((w1_arr[mir_m] == w2_arr[mir_m]).mean()), 4) if mir_m.any() else None,
        'self_adv_r': round(float(np.corrcoef(a1_arr, a2_arr)[0, 1]), 4) if len(a1_arr) > 2 else 0.0,
        'self_adv_mae': round(float(np.mean(np.abs(a1_arr - a2_arr))), 4) if len(a1_arr) else 0.0,
        'by_margin': by_margin,
        'pairs': pairs,
    }
    if out_path:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(result, indent=2), encoding='utf-8')
    return result


def detailed_accuracy_report(
    assets: AssetTables,
    records: Sequence[dict[str, Any]],
    params: SimParams,
    *,
    dt: float = 0.25,
    seed: int = 42,
) -> dict[str, Any]:
    """Comprehensive accuracy report sliced by margin, matchup type, category, faction, and reason."""
    B = len(records)
    max_u = max(len(r['units']) for r in records)
    M = ((max_u + 15) // 16) * 16
    sim = GpuProxySim(assets, num_envs=B, max_units=M, params=params, seed=seed)
    base = evaluate_proxy(sim, records, dt=dt)

    # Re-read final vectors directly from sim.run_to_completion for rich slicing
    sim.rng.manual_seed(seed)
    sim.load_scenarios(records)
    max_time_s = max(float(r.get('max_frames', 4500)) / 30.0 for r in records)
    res = sim.run_to_completion(dt=dt, max_time_s=max_time_s, stalemate_s=15.0)
    pw = res['winner'][:B].cpu().numpy()
    pm0 = res['m0'][:B].cpu().numpy()
    pm1 = res['m1'][:B].cpu().numpy()
    pi0 = np.maximum(1.0, res['i0'][:B].cpu().numpy())
    pi1 = np.maximum(1.0, res['i1'][:B].cpu().numpy())

    slices: dict[str, list[bool]] = defaultdict(list)
    by_faction: dict[str, list[bool]] = defaultdict(list)
    by_reason: dict[str, list[bool]] = defaultdict(list)

    for i, r in enumerate(records):
        tr = r['truth']
        rw = int(tr['winner'])
        r_adv = float(tr['m0']) / max(1.0, float(tr['i0'])) - float(tr['m1']) / max(1.0, float(tr['i1']))
        if rw < 0 or abs(r_adv) < 0.10:
            continue
        p_adv = float(pm0[i]) / pi0[i] - float(pm1[i]) / pi1[i]
        pwr = int(pw[i]) if pw[i] >= 0 else (0 if p_adv >= 0.0 else 1)
        ok = bool(pwr == rw)
        scn = str(r['meta'].get('scenario', ''))
        is_mir = 'mirror' in scn
        slices['non_mirror' if not is_mir else 'mirror'].append(ok)
        ratio = max(float(tr['i0']), float(tr['i1'])) / max(1.0, min(float(tr['i0']), float(tr['i1'])))
        if ratio >= 1.15:
            slices['budget_tilted_>=1.15x'].append(ok)
        else:
            slices['budget_even_<1.15x'].append(ok)
        by_reason[str(tr.get('reason', 'unknown'))].append(ok)
        for fk in (r['meta'].get('f0'), r['meta'].get('f1')):
            if fk:
                by_faction[str(fk)].append(ok)

    def _agg(d: dict[str, list[bool]]) -> dict[str, dict[str, Any]]:
        return {
            k: {'n': len(v), 'ok': int(sum(v)), 'acc': round(float(np.mean(v)), 4) if v else None}
            for k, v in sorted(d.items())
        }

    base['by_matchup_type'] = _agg(slices)
    base['by_faction'] = _agg(by_faction)
    base['by_real_reason'] = _agg(by_reason)
    return base


def benchmark_dt_pareto(
    assets: AssetTables,
    records: Sequence[dict[str, Any]],
    params: SimParams,
    *,
    dts: Sequence[float] = (0.10, 0.15, 0.20, 0.25, 0.33, 0.50),
    bench_n: int = 1024,
) -> list[dict[str, Any]]:
    """Measure accuracy vs GPU throughput Pareto frontier across simulation tick steps ``dt``."""
    max_u = max(len(r['units']) for r in records)
    M = ((max_u + 15) // 16) * 16
    tiled = [records[i % len(records)] for i in range(bench_n)]
    rows: list[dict[str, Any]] = []
    for dt in dts:
        acc = detailed_accuracy_report(assets, records, params, dt=dt)
        if assets.device.type == 'cuda':
            torch.cuda.empty_cache()
        sim = GpuProxySim(assets, num_envs=bench_n, max_units=M, params=params, seed=42)
        sim.load_scenarios(tiled)
        for _ in range(3):
            sim.step_tick(dt=dt)
        if assets.device.type == 'cuda':
            torch.cuda.synchronize()
        sim.load_scenarios(tiled)
        t0 = time.perf_counter()
        res = sim.run_to_completion(dt=dt, max_time_s=150.0, stalemate_s=15.0)
        if assets.device.type == 'cuda':
            torch.cuda.synchronize()
        wall_s = time.perf_counter() - t0
        avg_s = float(res['elapsed_frames'].float().mean().item()) / 30.0
        fpm = bench_n / max(1e-6, wall_s / 60.0)
        g10 = (bench_n * avg_s / 60.0) / max(1e-6, wall_s / 60.0) / 10.0
        row = {
            'dt': dt,
            'hz': round(1.0 / dt, 1),
            'decisive_acc': acc['decisive_acc'],
            'non_mirror_acc': acc['by_matchup_type'].get('non_mirror', {}).get('acc'),
            'elim_acc': acc['elim_acc'],
            'adv_r': acc['adv_r'],
            'adv_r2': acc['adv_r2'],
            'adv_mae': acc['adv_mae'],
            'dur_ratio': acc['dur_median_ratio'],
            'gpu_n': bench_n,
            'wall_s': round(wall_s, 2),
            'fights_per_min': round(fpm, 0),
            'ten_min_games_per_min': round(g10, 0),
        }
        rows.append(row)
        print(
            f"[dt={dt:.2f}s ({1/dt:4.1f} Hz)] dec={row['decisive_acc']*100:5.1f}% "
            f"non_mir={row['non_mirror_acc']*100:5.1f}% R={row['adv_r']:.3f} R2={row['adv_r2']:.3f} "
            f"MAE={row['adv_mae']:.3f} | N={bench_n}: {fpm:6.0f} fights/min ({g10:4.0f} 10m-games/min)",
            flush=True,
        )
    return rows


def benchmark_performance_matrix(
    raw_assets: dict[str, Any],
    assets_path: str | Path,
    sample_records: Sequence[dict[str, Any]],
    params: SimParams,
    *,
    dt: float = 0.25,
    gpu_batches: Sequence[int] = (1, 16, 64, 256, 512, 1024, 2048),
    slot_sizes: Sequence[int] = (32, 64, 128, 192, 256),
    cpu_batches: Sequence[int] = (1, 16, 64),
) -> dict[str, Any]:
    """Run GPU batch scaling, unit-slot M scaling, CPU scaling, and 2 Hz ProxyVecEnv RL benchmarks."""
    assets_gpu = AssetTables.from_dict(raw_assets, device='cuda')
    assets_cpu = AssetTables.from_dict(raw_assets, device='cpu')
    max_u = max(len(r['units']) for r in sample_records)
    M_std = ((max_u + 15) // 16) * 16

    def _run_batch(assets_dev: AssetTables, N: int, M: int) -> dict[str, Any]:
        tiled = [sample_records[i % len(sample_records)] for i in range(N)]
        if assets_dev.device.type == 'cuda':
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        sim = GpuProxySim(assets_dev, num_envs=N, max_units=M, params=params, seed=42)
        kb = sim.state_memory_bytes() / N / 1024.0
        sim.load_scenarios(tiled)
        for _ in range(3):
            sim.step_tick(dt=dt)
        if assets_dev.device.type == 'cuda':
            torch.cuda.synchronize()
        sim.load_scenarios(tiled)
        t0 = time.perf_counter()
        res = sim.run_to_completion(dt=dt, max_time_s=150.0, stalemate_s=15.0)
        if assets_dev.device.type == 'cuda':
            torch.cuda.synchronize()
        wall_s = time.perf_counter() - t0
        avg_s = float(res['elapsed_frames'].float().mean().item()) / 30.0
        fpm = N / max(1e-6, wall_s / 60.0)
        g10 = (N * avg_s / 60.0) / max(1e-6, wall_s / 60.0) / 10.0
        vram = torch.cuda.max_memory_allocated() / 1e9 if assets_dev.device.type == 'cuda' else 0.0
        return {
            'device': str(assets_dev.device),
            'N': N,
            'M': M,
            'wall_s': round(wall_s, 3),
            'avg_fight_s': round(avg_s, 1),
            'fights_per_min': round(fpm, 1),
            'ten_min_games_per_min': round(g10, 1),
            'kb_per_game': round(kb, 1),
            'peak_vram_gb': round(vram, 3),
        }

    gpu_rows = []
    print('\n--- GPU Batch Scaling (M=144, dt=0.25s) ---', flush=True)
    for N in gpu_batches:
        try:
            row = _run_batch(assets_gpu, N, M_std)
            gpu_rows.append(row)
            print(
                f"  [GPU N={N:4d} M={M_std:3d}] wall={row['wall_s']:5.2f}s | {row['fights_per_min']:7.0f} fights/min | "
                f"{row['ten_min_games_per_min']:5.0f} 10m-games/min | {row['kb_per_game']:5.1f} KB/game | VRAM={row['peak_vram_gb']:.2f} GB",
                flush=True,
            )
        except torch.cuda.OutOfMemoryError:
            print(f'  [GPU N={N:4d}] OOM', flush=True)
            torch.cuda.empty_cache()
            break

    slot_rows = []
    print('\n--- GPU Unit-Slot Scaling (N=512, dt=0.25s) ---', flush=True)
    for M in slot_sizes:
        try:
            row = _run_batch(assets_gpu, 512, M)
            slot_rows.append(row)
            print(
                f"  [GPU N= 512 M={M:3d}] wall={row['wall_s']:5.2f}s | {row['fights_per_min']:7.0f} fights/min | "
                f"{row['kb_per_game']:5.1f} KB/game | VRAM={row['peak_vram_gb']:.2f} GB",
                flush=True,
            )
        except torch.cuda.OutOfMemoryError:
            print(f'  [GPU M={M:3d}] OOM', flush=True)
            torch.cuda.empty_cache()
            break

    cpu_rows = []
    print('\n--- CPU Batch Scaling (M=144, dt=0.25s) ---', flush=True)
    for N in cpu_batches:
        row = _run_batch(assets_cpu, N, M_std)
        cpu_rows.append(row)
        print(
            f"  [CPU N={N:4d} M={M_std:3d}] wall={row['wall_s']:5.2f}s | {row['fights_per_min']:7.0f} fights/min | "
            f"{row['ten_min_games_per_min']:5.0f} 10m-games/min | {row['kb_per_game']:5.1f} KB/game",
            flush=True,
        )

    # 2 Hz RL ProxyVecEnv step-loop benchmark (with fog-of-war + economy enabled)
    rl_rows = []
    print('\n--- 2 Hz ProxyVecEnv RL Loop (GPU Zero-Copy Tensor Obs vs Dict Obs, FoW + Econ ON) ---', flush=True)
    for N in (64, 256, 1024):
        for return_dicts in (False, True):
            if return_dicts and N > 64:
                continue
            cfg = ProxyConfig(
                assets_path=assets_path,
                num_envs=N,
                max_units=M_std,
                sim_dt=dt,
                decision_hz=2.0,
                device='cuda',
                enable_econ=True,
                params=params,
            )
            env = ProxyVecEnv(cfg)
            env.reset_scenarios([sample_records[i % len(sample_records)] for i in range(N)])
            # Warmup
            for _ in range(3):
                env.step()
                if return_dicts:
                    _ = [env.get_dict_obs(i) for i in range(N)]
            torch.cuda.synchronize()
            n_steps = 20
            t0 = time.perf_counter()
            for _ in range(n_steps):
                env.step()
                if return_dicts:
                    _ = [env.get_dict_obs(i) for i in range(N)]
            torch.cuda.synchronize()
            wall_s = time.perf_counter() - t0
            env_steps_s = (N * n_steps) / max(1e-6, wall_s)
            # 10-min game at 2 Hz = 1,200 decision steps
            ten_min_games_min = (env_steps_s * 60.0) / 1200.0
            rrow = {
                'N': N,
                'obs_mode': 'dict_obs' if return_dicts else 'gpu_tensor',
                'steps': n_steps,
                'wall_ms': round(wall_s * 1000.0, 1),
                'env_steps_per_s': round(env_steps_s, 0),
                'equiv_10m_games_per_min': round(ten_min_games_min, 1),
            }
            rl_rows.append(rrow)
            print(
                f"  [RL 2Hz N={N:4d} {rrow['obs_mode']:10s}] {n_steps} steps in {rrow['wall_ms']:6.1f} ms | "
                f"{env_steps_s:8.0f} env-steps/s | {ten_min_games_min:6.1f} 10m-games/min",
                flush=True,
            )

    return {
        'gpu_snapshot': query_gpu_load(),
        'gpu_batch_scaling': gpu_rows,
        'gpu_slot_scaling': slot_rows,
        'cpu_batch_scaling': cpu_rows,
        'rl_2hz_loop': rl_rows,
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description='Extensive accuracy, Spring repeatability, and performance benchmark.')
    parser.add_argument('--assets', required=True)
    parser.add_argument('--dataset', required=True, help='Primary 300-fight dataset JSON')
    parser.add_argument('--fresh-dataset', default=None, help='Path to fresh unseen real-engine dataset JSON')
    parser.add_argument('--collect-fresh', type=int, default=0, help='Collect N fresh unseen fights if > 0')
    parser.add_argument('--repeatability-n', type=int, default=0, help='Replay N fights in real Spring to measure self-consistency ceiling')
    parser.add_argument('--repeatability-out', default=None)
    parser.add_argument('--params', default=None, help='Optional report JSON containing calibrated_params (defaults to SimParams())')
    parser.add_argument('--engine', default=None)
    parser.add_argument('--game-data', default=None)
    parser.add_argument('--game', default=None)
    parser.add_argument('--map', default='Altair_Crossing_V4.1')
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--dt', type=float, default=0.25)
    parser.add_argument('--out', required=True)
    args = parser.parse_args(argv)

    raw_assets = load_assets(args.assets)
    assets_gpu = AssetTables.from_dict(raw_assets, device='cuda')
    ds = json.loads(Path(args.dataset).read_text(encoding='utf-8'))
    records = ds['records']
    train_recs, test_recs = stratified_split(records, train_frac=0.60, seed=42)

    if args.params and Path(args.params).exists():
        rep = json.loads(Path(args.params).read_text(encoding='utf-8'))
        params = SimParams.from_dict(rep.get('calibrated_params', rep))
    else:
        params = SimParams()

    report: dict[str, Any] = {
        'gpu_info': query_gpu_load(),
        'dt': args.dt,
        'params': params.to_dict(),
    }

    # 1. Optional real Spring repeatability noise-floor measurement
    if args.repeatability_n > 0:
        assert args.engine and args.game_data and args.game, '--engine, --game-data, --game required for repeatability'
        print(f'\n=== 1. Real spring-headless Self-Consistency Ceiling ({args.repeatability_n} replayed matchups) ===', flush=True)
        rep_res = collect_spring_repeatability(
            records,
            engine=args.engine,
            game_data=args.game_data,
            base_game=args.game,
            map_name=args.map,
            n_pairs=args.repeatability_n,
            workers=args.workers,
            out_path=args.repeatability_out,
        )
        report['spring_repeatability'] = {k: v for k, v in rep_res.items() if k != 'pairs'}
        print(
            f"Real Spring self-agreement ({rep_res['decisive_n']} decisive): "
            f"ALL={rep_res['self_decisive_acc']*100:.1f}% | "
            f"NON-MIRROR={rep_res['self_non_mirror_acc']*100:.1f}% (n={rep_res['self_non_mirror_n']}) | "
            f"MIRROR={rep_res['self_mirror_acc']*100:.1f}% (n={rep_res['self_mirror_n']}) | "
            f"R={rep_res['self_adv_r']:.3f} MAE={rep_res['self_adv_mae']:.3f}",
            flush=True,
        )
    elif args.repeatability_out and Path(args.repeatability_out).exists():
        rep_res = json.loads(Path(args.repeatability_out).read_text(encoding='utf-8'))
        report['spring_repeatability'] = {k: v for k, v in rep_res.items() if k != 'pairs'}

    # 2. Optional fresh unseen zero-leakage validation set collection
    fresh_recs: list[dict[str, Any]] = []
    if args.collect_fresh > 0 and args.fresh_dataset:
        assert args.engine and args.game_data and args.game, '--engine, --game-data, --game required for collect-fresh'
        print(f'\n=== 2. Collecting {args.collect_fresh} Brand-New Unseen Real-Engine Validation Fights ===', flush=True)
        fresh_ds = collect_tier1_dataset(
            assets_path=args.assets,
            engine=args.engine,
            game_data=args.game_data,
            base_game=args.game,
            map_name=args.map,
            n_rounds=args.collect_fresh,
            rounds_per_session=min(50, max(25, args.collect_fresh // max(1, args.workers))),
            workers=args.workers,
            seed=990042,
            out_path=args.fresh_dataset,
        )
        fresh_recs = fresh_ds['records']
        report['fresh_dataset_meta'] = {k: v for k, v in fresh_ds.items() if k != 'records'}
    elif args.fresh_dataset and Path(args.fresh_dataset).exists():
        fresh_ds = json.loads(Path(args.fresh_dataset).read_text(encoding='utf-8'))
        fresh_recs = fresh_ds['records']
        report['fresh_dataset_meta'] = {k: v for k, v in fresh_ds.items() if k != 'records'}

    # 3. Accuracy evaluation across splits
    print('\n=== 3. Accuracy Evaluation Across Splits ===', flush=True)
    report['acc_train_182'] = detailed_accuracy_report(assets_gpu, train_recs, params, dt=args.dt)
    report['acc_test_118'] = detailed_accuracy_report(assets_gpu, test_recs, params, dt=args.dt)
    report['acc_all_300'] = detailed_accuracy_report(assets_gpu, records, params, dt=args.dt)
    for label, res in [
        ('TRAIN (182)', report['acc_train_182']),
        ('HELD-OUT TEST (118)', report['acc_test_118']),
        ('ALL (300)', report['acc_all_300']),
    ]:
        nm = res['by_matchup_type'].get('non_mirror', {})
        mr = res['by_matchup_type'].get('mirror', {})
        print(
            f"  {label:20s}: dec={res['decisive_acc']*100:5.1f}% ({res['n_decisive']:3d}) | "
            f"non_mir={nm.get('acc',0)*100:5.1f}% ({nm.get('n',0):3d}) | "
            f"mirror={mr.get('acc',0)*100:5.1f}% ({mr.get('n',0):2d}) | "
            f"elim={res['elim_acc']*100:5.1f}% | R={res['adv_r']:.3f} R2={res['adv_r2']:.3f} MAE={res['adv_mae']:.3f} dur={res['dur_median_ratio']:.2f}",
            flush=True,
        )

    if fresh_recs:
        report['acc_fresh_unseen'] = detailed_accuracy_report(assets_gpu, fresh_recs, params, dt=args.dt)
        report['acc_combined_heldout'] = detailed_accuracy_report(assets_gpu, list(test_recs) + list(fresh_recs), params, dt=args.dt)
        for label, res in [
            (f'FRESH UNSEEN ({len(fresh_recs)})', report['acc_fresh_unseen']),
            (f'COMBINED OOS ({len(test_recs)+len(fresh_recs)})', report['acc_combined_heldout']),
        ]:
            nm = res['by_matchup_type'].get('non_mirror', {})
            mr = res['by_matchup_type'].get('mirror', {})
            print(
                f"  {label:20s}: dec={res['decisive_acc']*100:5.1f}% ({res['n_decisive']:3d}) | "
                f"non_mir={nm.get('acc',0)*100:5.1f}% ({nm.get('n',0):3d}) | "
                f"mirror={mr.get('acc',0)*100:5.1f}% ({mr.get('n',0):2d}) | "
                f"elim={res['elim_acc']*100:5.1f}% | R={res['adv_r']:.3f} R2={res['adv_r2']:.3f} MAE={res['adv_mae']:.3f} dur={res['dur_median_ratio']:.2f}",
                flush=True,
            )

    # 4. dt Pareto Frontier (on combined out-of-sample if available, else held-out 118)
    pareto_recs = (list(test_recs) + list(fresh_recs)) if fresh_recs else test_recs
    print(f'\n=== 4. Tick-Rate (dt) Pareto Frontier on {len(pareto_recs)} Out-of-Sample Fights ===', flush=True)
    report['dt_pareto'] = benchmark_dt_pareto(assets_gpu, pareto_recs, params)

    # 5. Performance & Scaling Matrix
    print('\n=== 5. Extensive GPU, CPU, Slot, and 2 Hz RL Scaling Matrix ===', flush=True)
    report['performance'] = benchmark_performance_matrix(raw_assets, args.assets, records, params, dt=args.dt)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(f'\nSaved extensive benchmark report -> {out}', flush=True)


if __name__ == '__main__':
    main()
