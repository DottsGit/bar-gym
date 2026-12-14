# `bar_gym.proxy` — GPU-Vectorized BAR Proxy Simulator

`bar_gym.proxy` provides an ultra-lightweight, hyper-parallelizable GPU/CPU proxy simulator for Beyond All Reason that lives **alongside** the real headless Recoil environment (`bar_gym.BarEnv` / `AsyncBarVecEnv`) with zero modifications to the real-engine implementation.

## Architecture

| Module | Purpose |
|---|---|
| `bar_gym.proxy.assets` | One-shot `spring-headless` synced LuaRules exporter dumping post-`unitdefs_post.lua` `UnitDefs`, `WeaponDefs` (armor-class damage matrices, `onlyTargets`, AoE, projectile speed, `dynDamage`, salvo, reload), `FeatureDefs` wreck metal, and terrain grids into a compact JSON asset pack (`bar_assets.json`), plus pure-Python `.smf` heightmap reading and GPU `AssetTables` compilation. |
| `bar_gym.proxy.sim` | Pure-PyTorch CUDA/CPU batched simulator (`GpuProxySim`) running `N` parallel games (`M` unit slots/game) in ~15–80 KB VRAM/game: multi-weapon armor/domain filtering, footprint separation, Spring `1 - cos(theta)` slope & 3D range metrics, projectile travel-time & dodge physics, zero-extra-distance vectorized AoE splash (`dmat.gather`), `dynDamage` heat-ray falloff, EMP paralyze, Commander death blasts, economy ticks, and LOS/radar fog-of-war. |
| `bar_gym.proxy.env` | Gymnasium-style `ProxyVecEnv` exposing both zero-copy GPU tensor observations (`get_tensor_obs()`) and `BarEnv`-compatible dict observations (`get_dict_obs()`). |
| `bar_gym.proxy.truth` | Tier 1 Real-Engine Ground-Truth Collector using `bar_gym.ArenaSession` (`deathmode=neverend`) to run hundreds of exact, reproducible 3-faction tactical fights in real `spring-headless` and log bit-identical initial unit states + ground-truth outcomes. |
| `bar_gym.proxy.eval_calibrate` | Stratified train/held-out-test twin evaluator, physical `SimParams` calibrator, and GPU/CPU throughput scaling benchmarker. |
| `bar_gym.proxy.demo` | Runnable end-to-end showcase printing side-by-side Real Spring/Recoil vs GPU Proxy fight comparisons, hyper-parallel GPU throughput (`N=1024+`), and 2 Hz `ProxyVecEnv` RL stepping. |

## Quickstart

```bash
# 1. Export static BAR assets once (~35s single headless Recoil boot)
python -m bar_gym.proxy.assets \
  --engine /path/to/recoil/spring-headless \
  --game-data /path/to/Beyond-All-Reason/data \
  --game "Beyond All Reason test-32235-f9206a9" \
  --map "Altair_Crossing_V4.1" \
  --out bar_assets.json

# 2. Collect Tier 1 real-engine ground-truth tactical fights (~3-5 min for 300 fights)
python -m bar_gym.proxy.truth \
  --assets bar_assets.json \
  --engine /path/to/recoil/spring-headless \
  --game-data /path/to/Beyond-All-Reason/data \
  --game "Beyond All Reason test-32235-f9206a9" \
  --rounds 300 --workers 2 \
  --out tier1_truth_300.json

# 3. Calibrate & benchmark GPU proxy against held-out real Recoil fights
python -m bar_gym.proxy.eval_calibrate \
  --assets bar_assets.json \
  --dataset tier1_truth_300.json \
  --device cuda \
  --out tier1_report.json

# 4. Run live side-by-side & hyper-parallel GPU demo
python -m bar_gym.proxy.demo \
  --assets bar_assets.json \
  --dataset tier1_truth_300.json \
  --params tier1_report.json \
  --batch 1024
```
