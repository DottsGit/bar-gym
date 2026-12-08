"""bar-gym: Fast, zero sim-to-real gap Gymnasium environments for Beyond All Reason (Recoil engine)."""
from bar_gym.arena import ArenaRoundSpec, ArenaSession
from bar_gym.batching import BatcherStats, DynamicMicroBatcher
from bar_gym.config import BarGymConfig, HeadlessSettings
from bar_gym.env import BarEnv, normalize_orders
from bar_gym.icons import BarIconArchive
from bar_gym.native_build import build_native_ai, install_ai, locate_native_ai
from bar_gym.protocol import ProtocolError, TcpIpcServer, recv_message, send_message
from bar_gym.vec_env import AsyncBarVecEnv, SyncBarVecEnv
from bar_gym.viewer import LiveViewer

__all__ = [
    'ArenaRoundSpec',
    'ArenaSession',
    'AsyncBarVecEnv',
    'BarEnv',
    'BarGymConfig',
    'BarIconArchive',
    'BatcherStats',
    'DynamicMicroBatcher',
    'HeadlessSettings',
    'LiveViewer',
    'ProtocolError',
    'SyncBarVecEnv',
    'TcpIpcServer',
    'build_native_ai',
    'install_ai',
    'locate_native_ai',
    'normalize_orders',
    'recv_message',
    'send_message',
]
__version__ = '0.1.0'
