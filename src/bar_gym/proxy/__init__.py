"""Ultra-lightweight GPU-vectorized BAR proxy simulator and real-engine twin validation suite.

Runs cleanly alongside ``bar_gym.BarEnv`` (headless Spring/Recoil) with zero modifications to
the real-engine pipeline.
"""
from __future__ import annotations

from bar_gym.proxy.assets import (
    AssetTables,
    CATEGORY_BITS,
    WEAPON_TYPE_IDS,
    export_assets,
    load_assets,
    load_map_smf,
)
from bar_gym.proxy.benchmark import (
    benchmark_dt_pareto,
    benchmark_performance_matrix,
    collect_spring_repeatability,
    detailed_accuracy_report,
)
from bar_gym.proxy.env import ProxyConfig, ProxyVecEnv
from bar_gym.proxy.eval_calibrate import benchmark_scaling, calibrate_params, evaluate_proxy, stratified_split
from bar_gym.proxy.match import (
    PROXY_OPPONENT_ARCHETYPES,
    MacroOpponentAI,
    ProxyMapData,
    ProxyMatchConfig,
    ProxyMatchEnv,
    load_proxy_map,
)
from bar_gym.proxy.sim import GpuProxySim, STANCE_FIGHT, STANCE_HOLD, STANCE_MOVE, STANCE_RUSH, SimParams
from bar_gym.proxy.truth import ROSTER, SCENARIOS, collect_tier1_dataset, generate_round_specs

__all__ = [
    'AssetTables',
    'CATEGORY_BITS',
    'GpuProxySim',
    'MacroOpponentAI',
    'PROXY_OPPONENT_ARCHETYPES',
    'ProxyConfig',
    'ProxyMapData',
    'ProxyMatchConfig',
    'ProxyMatchEnv',
    'ProxyVecEnv',
    'ROSTER',
    'SCENARIOS',
    'STANCE_FIGHT',
    'STANCE_HOLD',
    'STANCE_MOVE',
    'STANCE_RUSH',
    'SimParams',
    'WEAPON_TYPE_IDS',
    'benchmark_dt_pareto',
    'benchmark_performance_matrix',
    'benchmark_scaling',
    'calibrate_params',
    'collect_spring_repeatability',
    'collect_tier1_dataset',
    'detailed_accuracy_report',
    'evaluate_proxy',
    'export_assets',
    'generate_round_specs',
    'load_assets',
    'load_map_smf',
    'load_proxy_map',
    'stratified_split',
]
