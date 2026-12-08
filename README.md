# bar-gym

**Turn the real headless Beyond All Reason (Recoil) engine into a fast, parallel, zero sim-to-real gap Gymnasium environment.**

<p align="center">
  <img src="docs/assets/bar-gym-visualizer.gif" alt="bar-gym Live Tactical Viewer running a real Policy4 vs BARb match on Red Comet Remake 1.8" width="900" />
</p>

---

## Efficiency Gains vs. Baseline Headless Spring/Recoil

When researchers first train RL policies on Beyond All Reason, the standard setup pairs `spring-headless` with a LuaUI widget writing JSON observations to disk (`obs.json` / `response.txt`), an HTTP/file polling loop, and `ProcessPoolExecutor` workers running serial `batch_size=1` inference.

`bar-gym` replaces that entire bridge with a native C++17 Skirmish AI (`BarGymAI.cpp`) over a persistent localhost TCP socket, trims unused headless renderer/audio caches, and introduces thread-parallel rollouts with dynamic GPU micro-batching — while keeping the **exact Recoil simulation** (0% sim-to-real gap).

### End-to-End Rollout Benchmarks (`Red Comet Remake 1.8` vs `BARb:easy`, 3 game-min / 5,400 frames, CUDA `Policy4`)

| Parallel Engines (`K`) | Setup | Total Wall Time | Avg Startup | Sim Speed / Engine | Throughput (`game-min / wall-min`) | Engine Private RAM (per / total) | Python Private RAM (total) | Combined Private RAM |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `K = 1` | Baseline `spring-headless` (LuaUI + file/HTTP polling) | 67.45 s | 40.41 s | 8.10× | 2.67 *(16.0 games/hr)* | 4.81 / 4.81 GB | 2.98 GB | 7.79 GB |
| `K = 1` | **`bar-gym`** (C++ TCP IPC + trimmed headless) | **30.19 s** *(2.23×)* | **14.48 s** | **11.63×** | **5.96** *(35.8 games/hr)* | **4.22 / 4.22 GB** | **2.86 GB** | **7.07 GB** |
| `K = 2` | Baseline `spring-headless` (`ProcessPool` + shared server) | 104.97 s | 68.52 s | 6.31× | 3.43 *(20.6 games/hr)* | 4.81 / 9.62 GB | 6.03 GB | 15.65 GB |
| `K = 2` | **`bar-gym`** (`AsyncBarVecEnv` + micro-batching) | **35.48 s** *(2.96×)* | **15.60 s** | **10.20×** | **10.15** *(60.9 games/hr)* | **4.22 / 8.43 GB** | **2.94 GB** | **11.37 GB** *(−4.3 GB)* |
| `K = 4` | Baseline `spring-headless` (`ProcessPool` + shared server) | *Timed out (60s HTTP)* | — | — | — | — | — | — |
| `K = 4` | **`bar-gym`** (`AsyncBarVecEnv` + micro-batching) | **58.99 s** | **31.61 s** | **7.25×** | **12.21** *(73.3 games/hr)* | **4.29 / 17.00 GB** | **2.95 GB** | **19.95 GB** |

> *Measured on Windows 11 (Intel i5-13600K 14c/20t, 32 GB RAM, NVIDIA RTX GPU), Recoil `2026.07.04`, BAR `test-31479-433a460`, 15-frame decision cadence, 100% observation coverage. On full 10–40 min training games where engine startup is amortized, `K = 4` sustains ~**29 game-min / wall-min (~174 ten-minute games/hr)**.*

### Key Wins Summary

- **Memory usage (−590 MB/engine + flat Python RAM):**
  - Disabling 3D model preloading (`PreloadModels=0`), texture pools (`TextureMemPoolSize=0`), audio (`Sound=0`), shader/font caches, and all 300+ BAR LuaUI widgets trims **~590 MB private RAM** (~380 MB working set) per engine instance.
  - Because each Recoil engine is an OS subprocess communicating over TCP, `AsyncBarVecEnv` parallelizes `K` engines with lightweight Python threads instead of `ProcessPoolExecutor` — keeping total Python RAM **completely flat (~1.54 GB WS / ~2.95 GB private)** at `K = 1, 2, 4` instead of growing by 2.5–3.0 GB per worker.
- **Simulation & startup speed (2.2×–3.0× faster end-to-end):**
  - Startup drops from **40–68 s → 14–16 s** by eliminating LuaUI widget loading and handshake polling.
  - Synchronous C++ lockstep runs up to **63× realtime** with lightweight policies (and **10–12× realtime** with a full transformer policy) with **0% dropped observations** and **0 ephemeral-port exhaustion**.
- **New parallelism — Dynamic GPU Micro-Batching (up to 7.9× GPU throughput):**
  - `DynamicMicroBatcher` collects concurrent observations arriving from `K` engines within a 1–2 ms window and executes **one fused GPU forward pass**:

| Batch Size | Forward Latency | Per-State Latency | GPU Throughput | Speedup |
|---|---:|---:|---:|---:|
| `B = 1` (serial) | 11.92 ms | 11.92 ms | 83.9 states/s | 1.0× |
| `B = 2` | 12.05 ms | 6.03 ms | 166.0 states/s | 2.0× |
| `B = 4` | 12.58 ms | 3.14 ms | 318.0 states/s | 3.8× |
| `B = 8` | 12.07 ms | **1.51 ms** | **662.5 states/s** | **7.9×** |

- **Optional Zero-Restart Arena Mode:** `ArenaSession` supports in-place multi-round resets via `COMMAND_CALL_LUA_RULES` with `deathmode=neverend`, letting custom tactical-arena LuaRules gadgets reset units without restarting Recoil.

---

## How to Get Started

### 1. Prerequisites

- **Python 3.10+**
- **Beyond All Reason / Recoil engine** installed locally (`spring-headless` + BAR `data/` directory)
- **C++17 compiler** to compile the tiny native Skirmish AI plugin once:
  - Windows: Visual Studio 2022 Build Tools (MSVC) or MinGW `g++`
  - Linux / macOS: `g++` or `clang++`

### 2. Install & Build the Native AI Plugin

```bash
git clone https://github.com/DottsGit/bar-gym.git
cd bar-gym
pip install -e ".[gymnasium]"

# Compile native SkirmishAI.dll / libSkirmishAI.so (uses vendored Recoil C headers — no engine source checkout needed)
bar-gym-build
```

*(Alternatively, build with CMake: `cmake -S native -B native/build && cmake --build native/build --config Release`.)*

### 3. Run Your First Headless Environment

```python
from bar_gym import BarEnv, BarGymConfig

cfg = BarGymConfig(
    engine="/path/to/recoil_2026.07.04/spring-headless",
    game_data="/path/to/Beyond-All-Reason/data",
    map_name="Red Comet Remake 1.8",
    game="Beyond All Reason test-31479-433a460",
    opponent="BARb:easy",      # Also supports "NullAI", "BARb:medium/hard", or "selfplay"
    max_frames=18000,          # 10 game-minutes at 30 sim fps
    cadence=15,                # Decision step every 15 sim frames (0.5s)
    speed=100.0,               # Uncapped speed; C++ lockstep prevents frame drops
)

with BarEnv(cfg) as env:
    obs, info = env.reset(seed=42)
    done = False
    while not done:
        # Example: move own commander (cmd 10 = MOVE)
        action = []
        own = [u for u in obs["units"] if u["rel"] == 0]
        if own and obs["frame"] == 1:
            u = own[0]
            action = [{"command": 10, "units": [u["id"]], "point": [u["x"] + 250, u["z"] + 250]}]

        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
```

### 4. Parallel Rollouts + Dynamic GPU Micro-Batching

```python
from bar_gym import AsyncBarVecEnv, BarGymConfig, DynamicMicroBatcher

def batched_policy(observations):
    # Run ONE batched GPU forward pass over len(observations) observations
    return [[] for _ in observations]

with DynamicMicroBatcher(batched_policy, max_batch_size=8, max_wait_ms=2.0) as batcher:
    with AsyncBarVecEnv.from_base_config(cfg, num_envs=4) as vec:
        obs_list, infos = vec.reset()
        actions = [batcher.infer(o) for o in obs_list]
        obs_list, rewards, terminateds, truncateds, infos = vec.step(actions)
```

### 5. Watch an Active Simulation Live

`bar-gym` includes a zero-dependency live web tactical viewer (`LiveViewer`) with terrain contours, metal spots, order vectors, damage flashes, unit hover inspector, and interactive Pause / Step +1 / Speed controls:

```python
from bar_gym import BarEnv, LiveViewer

with LiveViewer(port=8788, target_speed=2.0) as viewer, BarEnv(cfg) as env:
    print("Watch live at:", viewer.url)
    obs, info = env.reset()
    viewer.set_map(info["map_info"])
    done = False
    while not done:
        action = []
        viewer.push(obs, actions=action, info=info)
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
```

---

## How It Works

<p align="center">
  <img src="docs/assets/architecture.svg" alt="bar-gym architecture compared against baseline LuaUI file polling" width="900" />
</p>

1. **Direct Native C++ TCP IPC (`native/BarGymAI.cpp`):**
   - Implements Recoil's standard C Skirmish AI interface (`handleEvent`). Only the vendored `ExternalAI/Interface/` C headers are needed to compile.
   - On `EVENT_INIT`, opens **one persistent `TCP_NODELAY` socket** to the Python `BarEnv` listener, authenticates with a per-session token, and streams static `map_info` (all `UnitDefs`, `WeaponDefs`, exact metal map, and a 48×32 terrain elevation grid).
2. **Zero-Polling Synchronous Lockstep:**
   - Every `cadence` frames inside `EVENT_UPDATE(frame)`, `BarGymAI` serializes the team's strictly fog-of-war-compliant state (own/allied units, enemies in LOS, radar blips, resources, wind, combat stats, damage events, and prior order outcomes) into a length-prefixed JSON frame and **blocks on `recv()`**.
   - Because the Recoil simulation thread waits naturally on the socket without issuing `pause 1/0` commands or sleeping on file polls, there is **0 CPU spin**, **0 missed decision frames**, and orders are validated (`Map_findClosestBuildSite`) and dispatched on the exact simulation frame.
   - On `EVENT_RELEASE`, the engine immediately notifies Python with the exact release reason (`1 = game ended`, `2 = team died`), avoiding 30–120 s end-of-game timeouts.
3. **Trimmed Headless Footprint (`src/bar_gym/config.py`):**
   - Writes an optimized `settings.cfg` (`PreloadModels=0`, `TextureMemPoolSize=0`, `Sound=0`, `HighResInfoTexture=0`, `UseShaderCache=0`, `VFSCacheArchiveFiles=0`) and a minimal `LuaUI/Config/BYAR.lua` using a Lua metatable (`__index = function() return 0 end`) that disables all 300+ BAR UI widgets across game versions while leaving synced game logic untouched.
4. **Thread-Parallel Scaling + Micro-Batching (`vec_env.py`, `batching.py`):**
   - `AsyncBarVecEnv` pins each headless engine subprocess to dedicated CPU cores and drives them from Python threads (releasing the GIL during simulation & socket I/O), eliminating multiprocessing RAM duplication.
   - `DynamicMicroBatcher` gathers concurrent inference requests on a single dedicated worker thread (preventing Windows PyTorch/OpenMP thread-pool memory leaks) and runs one fused GPU forward pass per micro-batch.

---

## Action Format Reference

`BarEnv.step(action)` accepts `None`, a single order dict, a list of order dicts, or `{"orders": [...], "lua_rules": [...], "quit": False}`:

| Field | Type | Description |
|---|---|---|
| `command` | `int` | Spring/Recoil command ID (`10` MOVE, `16` FIGHT, `20` ATTACK, `115` REPEAT, or `-unitDefId` to build/produce) |
| `units` | `list[int]` | Owned unit IDs receiving the order |
| `point` | `[x, z]` | World target coordinates (`y` elevation is filled natively in C++) |
| `target` | `int` | Target unit ID (for `ATTACK`, `REPAIR`, `GUARD`, etc.) |
| `params` | `list[float]` | Raw parameters (e.g. `[1]` for `CMD_REPEAT`) |
| `options` | `int` | Bitmask (`0` replace, `32` SHIFT, `1` INSERT_AFTER, plus factory `16`/`48`/`128`/`160`) |
| `placement` | `str` | Build-site validator: `'auto'` (default), `'exact'`, `'near0'`, `'near3'`, `'none'` |
| `repeat` | `int` | Repeat count for factory production orders |

## License

- Python package (`src/bar_gym/`) and `native/BarGymAI.cpp`: **MIT License** (see [LICENSE](LICENSE)).
- Vendored Recoil C AI interface headers (`native/include/`): **GPL-2.0-or-later**.
