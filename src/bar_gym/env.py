"""Gymnasium-compatible environment wrapping a real headless Recoil (Beyond All Reason) engine."""
from __future__ import annotations

import os
import re
import secrets
import shutil
import socket
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Sequence

from bar_gym.config import (
    BarGymConfig,
    default_engine_executable,
    promote_archive_cache,
    render_start_script,
    seed_archive_cache,
    write_minimal_widget_config,
)
from bar_gym.native_build import install_ai
from bar_gym.protocol import ProtocolError, TcpIpcServer, recv_message, send_message

try:
    import gymnasium as _gym

    _GymBase: type = _gym.Env
except ImportError:  # pragma: no cover - optional dependency
    _GymBase = object


def _set_process_affinity(proc: subprocess.Popen[Any], cpus: Sequence[int] | None) -> None:
    """Pin ``proc`` to ``cpus`` on Windows or Linux (best-effort, never fails launch)."""
    if not cpus:
        return
    cpu_list = [int(c) for c in cpus]
    try:
        if os.name == 'nt':
            import ctypes

            mask = 0
            for c in cpu_list:
                mask |= 1 << c
            handle = ctypes.windll.kernel32.OpenProcess(0x0200 | 0x0400, False, proc.pid)
            if handle:
                try:
                    ctypes.windll.kernel32.SetProcessAffinityMask(handle, ctypes.c_size_t(mask))
                finally:
                    ctypes.windll.kernel32.CloseHandle(handle)
        else:
            os.sched_setaffinity(proc.pid, set(cpu_list))
    except Exception:
        pass


def normalize_orders(action: Any) -> tuple[list[dict[str, Any]], list[str], bool]:
    """Normalize user action payloads into ``(orders, lua_rules, quit_flag)``.

    Accepts:
      - ``None`` or empty list/dict -> no-op step
      - ``list[dict]`` -> list of order dicts (supports both BarGym native format and LivePolicy action dicts)
      - ``dict`` with keys ``orders`` / ``lua_rules`` / ``quit`` (or a single order dict containing ``command``)
    """
    if action is None:
        return [], [], False
    lua_rules: list[str] = []
    quit_flag = False
    raw_orders: list[dict[str, Any]]
    if isinstance(action, dict):
        if 'orders' in action or 'lua_rules' in action or 'quit' in action:
            raw_orders = list(action.get('orders') or ())
            lua_rules = [str(m) for m in (action.get('lua_rules') or ())]
            quit_flag = bool(action.get('quit', False))
        elif 'command' in action:
            raw_orders = [action]
        else:
            raw_orders = []
    elif isinstance(action, (list, tuple)):
        raw_orders = [a for a in action if isinstance(a, dict)]
    else:
        raise TypeError(f'Unsupported action type: {type(action).__name__}')

    orders: list[dict[str, Any]] = []
    for a in raw_orders:
        if 'share' in a:
            continue
        cmd = int(a['command'])
        units = [int(u) for u in a.get('units', ())]
        if not units:
            continue
        order: dict[str, Any] = {
            'command': cmd,
            'units': units,
            'id': str(a.get('id', '-')),
            'options': 1 if a.get('insert') else int(a.get('options', 0)),
            'repeat': max(1, int(a.get('repeat', 1))),
        }
        if 'placement' in a:
            order['placement'] = str(a['placement'])
        if 'params' in a and a['params'] is not None:
            order['mode'] = str(a.get('mode', 'none'))
            order['params'] = [float(v) for v in a['params']]
        elif 'target' in a and a['target'] is not None:
            order['mode'] = 'unit'
            order['params'] = [float(int(a['target']))]
        elif 'point' in a and a['point'] is not None:
            pt = a['point']
            order['mode'] = 'point'
            if len(pt) == 2:
                order['params'] = [float(pt[0]), 0.0, float(pt[1])]
            else:
                order['params'] = [float(v) for v in pt]
        else:
            order['mode'] = str(a.get('mode', 'none'))
        orders.append(order)
    return orders, lua_rules, quit_flag


def parse_eliminated_teams(infolog_path: Path) -> set[int]:
    """Parse Recoil's ``infolog.txt`` for ``TeamX (...) is no more`` elimination lines."""
    eliminated: set[int] = set()
    try:
        text = infolog_path.read_text(encoding='utf-8', errors='replace')
    except OSError:
        return eliminated
    for m in re.finditer(r'Team(\d+)\b.*?\bis no more\b', text):
        eliminated.add(int(m.group(1)))
    return eliminated


def default_reward_fn(obs: dict[str, Any], prev_obs: dict[str, Any] | None, info: dict[str, Any]) -> float:
    """Default sparse outcome reward: +1 win, -1 loss, 0 ongoing/draw."""
    won = info.get('won')
    if won is True:
        return 1.0
    if won is False:
        return -1.0
    return 0.0


class BarEnv(_GymBase):
    """Synchronous Gymnasium environment backed by a real headless Recoil (BAR) engine.

    Uses ``BarGymAI`` over persistent localhost TCP sockets for zero-polling lockstep stepping
    with 0% sim-to-real gap. Supports single-agent play (against ``BARb`` / ``NullAI`` / custom AI),
    two-seat self-play (``opponent='selfplay'``), and optional in-place resets for multi-round
    ``neverend`` / squad-arena sessions without restarting the engine.
    """

    metadata = {'render_modes': []}

    def __init__(
        self,
        config: BarGymConfig,
        reward_fn: Callable[[dict[str, Any], dict[str, Any] | None, dict[str, Any]], float] | None = None,
        widget_config_fn: Callable[[Path], None] | None = None,
    ) -> None:
        self.config = config
        self.reward_fn = reward_fn or default_reward_fn
        self.widget_config_fn = widget_config_fn

        self._server: TcpIpcServer | None = None
        self._process: subprocess.Popen[Any] | None = None
        self._stdout_file: Any = None
        self._work_dir: Path | None = None
        self._owns_work_dir: bool = False
        self._seats: dict[int, socket.socket] = {}
        self._map_info: dict[str, Any] = {}
        self._last_obs: dict[int, dict[str, Any]] = {}
        self._prev_obs: dict[int, dict[str, Any]] = {}
        self._closed_reasons: dict[int, int] = {}
        self._started_at: float = 0.0
        self._step_count: int = 0
        self._round_start_frame: int = 0
        self._running: bool = False

    @property
    def selfplay(self) -> bool:
        low = self.config.opponent.strip().lower()
        return low in ('bargym', 'selfplay') or low.startswith('bargym:')

    @property
    def map_info(self) -> dict[str, Any]:
        """Static map, UnitDefs, WeaponDefs, and metal map received on engine init."""
        return self._map_info

    @property
    def pid(self) -> int | None:
        return self._process.pid if self._process is not None else None

    @property
    def work_dir(self) -> Path | None:
        return self._work_dir

    def _prepare_work_dir(self) -> Path:
        if self.config.work_dir is not None:
            wd = Path(self.config.work_dir)
            shutil.rmtree(wd, ignore_errors=True)
            wd.mkdir(parents=True, exist_ok=True)
            self._owns_work_dir = not self.config.keep_work_dir
            return wd
        wd = Path(tempfile.mkdtemp(prefix='bar-gym-'))
        self._owns_work_dir = not self.config.keep_work_dir
        return wd

    def _launch_engine(self, seed: int | None, options: dict[str, Any]) -> None:
        self._teardown_engine()
        self._work_dir = self._prepare_work_dir()
        self._closed_reasons.clear()
        self._last_obs.clear()
        self._prev_obs.clear()
        self._step_count = 0
        self._round_start_frame = 0

        install_ai(self._work_dir, library=self.config.library, auto_build=True)
        seed_archive_cache(self.config.archive_cache, self._work_dir)
        if self.widget_config_fn is not None:
            self.widget_config_fn(self._work_dir)
        elif self.config.headless.disable_all_widgets:
            write_minimal_widget_config(self._work_dir, enable_quit_widget=bool(self.config.keep_demo_path))

        token = secrets.token_hex(16)
        self._server = TcpIpcServer(host='127.0.0.1', port=0, backlog=8)

        cfg_path = self._work_dir / 'settings.cfg'
        cfg_path.write_text(self.config.headless.render_cfg(), encoding='utf-8')

        script_path = self._work_dir / 'script.txt'
        script_path.write_text(
            render_start_script(self.config, gym_port=self._server.port, gym_token=token, seed=seed),
            encoding='utf-8',
        )

        exe = default_engine_executable(self.config.engine)
        if not exe.is_file():
            raise FileNotFoundError(f'spring-headless executable not found at {exe}')

        env = dict(os.environ)
        env['SPRING_DATADIR'] = self.config.spring_datadir()

        self._stdout_file = (self._work_dir / 'stdout.log').open('wb')
        self._started_at = time.monotonic()
        self._process = subprocess.Popen(
            [str(exe), '--write-dir', str(self._work_dir), '--config', str(cfg_path), str(script_path)],
            cwd=str(exe.parent),
            env=env,
            stdout=self._stdout_file,
            stderr=subprocess.STDOUT,
        )
        _set_process_affinity(self._process, self.config.cpus)

        expected_seats = 2 if self.selfplay else 1
        deadline = time.monotonic() + self.config.startup_timeout_s
        while len(self._seats) < expected_seats:
            rem = max(0.5, deadline - time.monotonic())
            if self._process.poll() is not None:
                raise RuntimeError(
                    f'spring-headless exited early (code={self._process.returncode}) before BarGym AI connected; '
                    f'see {self._work_dir / "infolog.txt"}'
                )
            try:
                conn = self._server.accept(timeout=min(2.0, rem))
            except socket.timeout:
                if time.monotonic() >= deadline:
                    raise TimeoutError(
                        f'Timed out waiting {self.config.startup_timeout_s:.0f}s for BarGym AI handshake'
                    ) from None
                continue
            conn.settimeout(self.config.ipc_timeout_s)
            hello = recv_message(conn)
            if hello.get('type') != 'hello' or hello.get('token') != token:
                conn.close()
                raise ProtocolError('Invalid BarGym AI handshake token or message type')
            team_id = int(hello['team'])
            self._seats[team_id] = conn
            if team_id == 0 or not self._map_info:
                self._map_info = dict(hello.get('map_info') or {})
                self._map_info.setdefault('players', hello.get('players', []))
            welcome: dict[str, Any] = {'type': 'welcome', 'cadence': int(self.config.cadence)}
            if 'spawn' in options and options['spawn'] is not None:
                welcome['spawn'] = list(options['spawn'])
            send_message(conn, welcome)

        self._server.close()
        self._server = None
        self._running = True

    def _recv_seat_obs(self, team: int) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
        """Receive the next packet from seat ``team``. Returns ``(obs, done_msg)``."""
        conn = self._seats.get(team)
        if conn is None:
            return None, {'type': 'done', 'reason': self._closed_reasons.get(team, 0)}
        try:
            msg = recv_message(conn)
        except (EOFError, OSError, ProtocolError):
            self._close_seat(team)
            return None, {'type': 'done', 'reason': self._closed_reasons.get(team, 6)}
        mtype = msg.get('type')
        if mtype == 'obs':
            self._prev_obs[team] = self._last_obs.get(team)  # type: ignore[assignment]
            self._last_obs[team] = msg
            return msg, None
        if mtype == 'done':
            self._closed_reasons[team] = int(msg.get('reason', 0))
            self._close_seat(team)
            return None, msg
        raise ProtocolError(f'Unexpected IPC message type {mtype!r} from team {team}')

    def _close_seat(self, team: int) -> None:
        conn = self._seats.pop(team, None)
        if conn is not None:
            try:
                conn.close()
            except OSError:
                pass

    def _resolve_outcome(self, terminated: bool, truncated: bool) -> bool | None:
        """Infer team 0 win/loss/None from EVENT_RELEASE reasons, C++ obs elimination events, and flushed infolog."""
        r0 = self._closed_reasons.get(0)
        if r0 == 2:
            return False  # Recoil EVENT_RELEASE reason 2 = team died
        r1 = self._closed_reasons.get(1)
        if r1 == 2:
            return True
        last0 = self._last_obs.get(0) or {}
        elim_obs = {int(t) for t in (last0.get('eliminated_teams') or ())}
        if 0 in elim_obs:
            return False
        if 1 in elim_obs:
            return True
        if self._work_dir is not None:
            elim = parse_eliminated_teams(self._work_dir / 'infolog.txt')
            if 0 in elim:
                return False
            if 1 in elim:
                return True
        if terminated and last0:
            own_alive = any(u.get('rel') == 0 for u in last0.get('units', ()))
            if not own_alive and int(last0.get('frame', 0)) > 300:
                return False
        return None

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Start a fresh match (or send an in-place reset command if ``in_place_reset=True`` and running)."""
        opts = dict(options or {})
        force_restart = bool(opts.get('force_restart', False))
        if (
            self.config.in_place_reset
            and not force_restart
            and self._running
            and self._process is not None
            and self._process.poll() is None
            and 0 in self._seats
        ):
            # In-place multi-round reset inside the same Recoil engine session (zero restart delay!)
            reset_msg = opts.get('reset_lua_rules_msg') or self.config.reset_lua_rules_msg
            if reset_msg:
                send_message(
                    self._seats[0],
                    {'type': 'act', 'seq': self._last_obs.get(0, {}).get('seq', 0), 'orders': [], 'lua_rules': [str(reset_msg)]},
                )
                if self.selfplay and 1 in self._seats:
                    send_message(
                        self._seats[1],
                        {'type': 'act', 'seq': self._last_obs.get(1, {}).get('seq', 0), 'orders': []},
                    )
            obs0, done0 = self._recv_seat_obs(0)
            if obs0 is not None:
                self._round_start_frame = int(obs0.get('frame', 0))
                self._step_count = 0
                info: dict[str, Any] = {
                    'map_info': self._map_info,
                    'in_place_reset': True,
                    'frame': self._round_start_frame,
                    'startup_s': 0.0,
                }
                if self.selfplay:
                    obs1, _ = self._recv_seat_obs(1)
                    return {0: obs0, 1: obs1 or {}}, info  # type: ignore[return-value]
                return obs0, info
            # Engine ended unexpectedly; fall through to clean restart

        self._launch_engine(seed=seed, options=opts)
        obs0, done0 = self._recv_seat_obs(0)
        if obs0 is None:
            raise RuntimeError(f'Engine ended before first observation (done={done0})')
        startup_s = time.monotonic() - self._started_at
        self._round_start_frame = 0
        info = {
            'map_info': self._map_info,
            'in_place_reset': False,
            'frame': int(obs0.get('frame', 0)),
            'startup_s': round(startup_s, 3),
            'work_dir': str(self._work_dir) if self._work_dir else None,
        }
        if self.selfplay:
            obs1, _ = self._recv_seat_obs(1)
            return {0: obs0, 1: obs1 or {}}, info  # type: ignore[return-value]
        return obs0, info

    def step(
        self,
        action: Any,
    ) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        """Dispatch ``action`` on the current paused frame and advance ``cadence`` simulation frames."""
        if not self._running:
            raise RuntimeError('BarEnv.step() called before reset() or after episode ended')

        if self.selfplay and isinstance(action, dict) and 0 in action:
            act0, act1 = action.get(0), action.get(1)
        else:
            act0, act1 = action, None

        orders0, rules0, quit0 = normalize_orders(act0)
        if 0 in self._seats:
            send_message(
                self._seats[0],
                {
                    'type': 'act',
                    'seq': int(self._last_obs.get(0, {}).get('seq', 0)),
                    'orders': orders0,
                    'lua_rules': rules0,
                    'quit': quit0,
                },
            )
        if self.selfplay and 1 in self._seats:
            orders1, rules1, quit1 = normalize_orders(act1)
            send_message(
                self._seats[1],
                {
                    'type': 'act',
                    'seq': int(self._last_obs.get(1, {}).get('seq', 0)),
                    'orders': orders1,
                    'lua_rules': rules1,
                    'quit': quit0 or quit1,
                },
            )

        self._step_count += 1
        if quit0:
            self._close_seat(0)
            if self.selfplay:
                self._close_seat(1)
            last0 = self._last_obs.get(0, {})
            info = {'frame': int(last0.get('frame', 0)), 'won': None, 'stop': 'quit', 'steps': self._step_count}
            if not self.config.in_place_reset:
                self._running = False
            return last0, 0.0, False, True, info

        obs0, done0 = self._recv_seat_obs(0)
        obs1: dict[str, Any] | None = None
        done1: dict[str, Any] | None = None
        if self.selfplay and 1 in self._seats:
            obs1, done1 = self._recv_seat_obs(1)

        terminated = False
        truncated = False
        stop_reason: str | None = None

        if obs0 is None:
            terminated = True
            r0 = int((done0 or {}).get('reason', 0))
            stop_reason = 'team_eliminated' if r0 == 2 else ('game_ended' if r0 == 1 else 'engine_closed')
            obs0 = dict(self._last_obs.get(0, {}))
            if done0 and 'frame' in done0:
                obs0['frame'] = done0['frame']
            if done0 and 'stats' in done0:
                obs0['stats'] = done0['stats']
        else:
            frame = int(obs0.get('frame', 0))
            own_units = sum(1 for u in obs0.get('units', ()) if u.get('rel') == 0)
            elim_obs = {int(t) for t in (obs0.get('eliminated_teams') or ())}
            if not self.config.in_place_reset and (0 in elim_obs or 1 in elim_obs or obs0.get('game_over')):
                terminated = True
                stop_reason = 'team_eliminated' if 0 in elim_obs else ('enemy_eliminated' if 1 in elim_obs else 'game_ended')
            elif own_units == 0 and frame - self._round_start_frame > 300:
                terminated = True
                stop_reason = 'no_units_left'
            elif self.config.max_frames > 0 and (frame - self._round_start_frame) >= self.config.max_frames:
                truncated = True
                stop_reason = 'cap'

        if (terminated or truncated) and not self.config.in_place_reset:
            # Stop spring-headless BEFORE resolving outcome so Linux flushes infolog.txt to disk
            self._stop_process()

        won = self._resolve_outcome(terminated, truncated) if (terminated or truncated) else None
        info = {
            'frame': int(obs0.get('frame', 0)),
            'round_frames': int(obs0.get('frame', 0)) - self._round_start_frame,
            'steps': self._step_count,
            'won': won,
            'stop': stop_reason,
            'release_reason': self._closed_reasons.get(0),
            'wall_s': round(time.monotonic() - self._started_at, 3),
        }
        reward = float(self.reward_fn(obs0, self._prev_obs.get(0), info))
        if self.selfplay:
            return {0: obs0, 1: obs1 or dict(self._last_obs.get(1, {}))}, reward, terminated, truncated, info  # type: ignore[return-value]
        return obs0, reward, terminated, truncated, info

    def _stop_process(self) -> None:
        self._running = False
        clean_quit = bool(self.config.keep_demo_path and self._work_dir is not None and self._process is not None and self._process.poll() is None)
        if clean_quit and self._work_dir is not None:
            try:
                qpath = self._work_dir / 'LuaUI' / 'Config' / 'bargym-quit.txt'
                qpath.parent.mkdir(parents=True, exist_ok=True)
                qpath.write_text('quit', encoding='utf-8')
            except OSError:
                clean_quit = False
        for team in list(self._seats):
            try:
                send_message(self._seats[team], {'type': 'act', 'seq': 0, 'orders': [], 'quit': True})
            except OSError:
                pass
            self._close_seat(team)
        if self._server is not None:
            self._server.close()
            self._server = None
        if self._process is not None:
            if clean_quit and self._process.poll() is None:
                try:
                    self._process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    pass
            if self._process.poll() is None:
                self._process.terminate()
                try:
                    self._process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    self._process.kill()
                    self._process.wait(timeout=5)
            self._process = None
        if self._stdout_file is not None:
            try:
                self._stdout_file.close()
            except OSError:
                pass
            self._stdout_file = None

    def _teardown_engine(self) -> None:
        self._stop_process()
        if self._work_dir is not None:
            if self.config.archive_cache:
                promote_archive_cache(self.config.archive_cache, self._work_dir)
            if self.config.keep_demo_path and (self._work_dir / 'demos').is_dir():
                demos = sorted((self._work_dir / 'demos').glob('*.sdfz'), key=lambda p: p.stat().st_mtime)
                if demos and demos[-1].stat().st_size > 0:
                    dst = Path(self.config.keep_demo_path)
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    try:
                        shutil.copyfile(demos[-1], dst)
                    except OSError:
                        pass
            if self._owns_work_dir:
                shutil.rmtree(self._work_dir, ignore_errors=True)
            self._work_dir = None

    def close(self) -> None:
        self._teardown_engine()

    def __enter__(self) -> 'BarEnv':
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()
