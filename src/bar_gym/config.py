"""Configuration, headless settings optimization, and Recoil script generation for BarGym."""
from __future__ import annotations

import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence


def default_engine_executable(engine_dir: str | Path) -> Path:
    p = Path(engine_dir)
    if p.is_file():
        return p
    return p / ('spring-headless.exe' if os.name == 'nt' else 'spring-headless')


@dataclass
class HeadlessSettings:
    """RAM- and speed-optimized Recoil ``settings.cfg`` for headless RL rollouts.

    Trims ~550+ MB private RAM per engine compared to default settings by disabling 3D model
    preloading, texture pools, audio, shader/font caches, and VFS archive caching while leaving
    the synced simulation 100% identical (0% sim-to-real gap).
    """

    worker_threads: int = 2
    preload_models: bool = False
    texture_mem_pool_mb: int = 0
    sound: bool = False
    high_res_info_texture: bool = False
    use_font_config: bool = False
    use_shader_cache: bool = False
    vfs_cache_archives: bool = False
    disable_all_widgets: bool = True
    extra: dict[str, str | int] = field(default_factory=dict)

    def render_cfg(self) -> str:
        values: dict[str, str | int] = {
            'LuaSocketEnabled': 0,
            'VSync': 0,
            'WorkerThreadCount': int(self.worker_threads),
            'WorkerThreadSpinTime': 0,
            'PreloadModels': int(self.preload_models),
            'TextureMemPoolSize': int(self.texture_mem_pool_mb),
            'Sound': int(self.sound),
            'MaxSounds': 1 if self.sound else 0,
            'HighResInfoTexture': int(self.high_res_info_texture),
            'UseFontConfigLib': int(self.use_font_config),
            'UseFontConfigSystemFonts': int(self.use_font_config),
            'UseShaderCache': int(self.use_shader_cache),
            'VFSCacheArchiveFiles': int(self.vfs_cache_archives),
            'LogFlushLevel': 0,
        }
        values.update(self.extra)
        return '\n'.join(f'{k}={v}' for k, v in values.items()) + '\n'


@dataclass
class BarGymConfig:
    """Configuration for a single ``BarEnv`` headless Recoil environment."""

    engine: str | Path
    game_data: str | Sequence[str | Path]
    map_name: str = 'Red Comet Remake 1.8'
    game: str = 'Beyond All Reason test-31479-433a460'
    opponent: str = 'NullAI'
    sides: tuple[str, str] = ('Cortex', 'Armada')
    max_frames: int = 18000
    cadence: int = 15
    speed: float = 100.0
    library: str | Path | None = None
    archive_cache: str | Path | None = None
    work_dir: str | Path | None = None
    keep_work_dir: bool = False
    keep_demo_path: str | Path | None = None
    include_defs: bool = True
    factory_rally_compat: bool = True
    ipc_timeout_s: float = 60.0
    startup_timeout_s: float = 120.0
    cpus: Sequence[int] | None = None
    modoptions: dict[str, Any] = field(default_factory=dict)
    team_layout: dict[str, Any] | None = None
    headless: HeadlessSettings = field(default_factory=HeadlessSettings)
    # Optional in-place reset mode (for neverend / squad-arena LuaRules gadgets):
    in_place_reset: bool = False
    reset_lua_rules_msg: str | None = None
    # When True (1v1 duels), emit StartPosType=1 so Recoil randomizes start boxes via randomseed (~50/50 side swap)
    random_start_positions: bool = False

    def spring_datadir(self) -> str:
        if isinstance(self.game_data, (str, Path)):
            return str(self.game_data)
        return os.pathsep.join(str(p) for p in self.game_data)


def opponent_ai_block(spec: str, team: int = 1, name: str | None = None,
                      gym_host: str | None = None, gym_port: int | None = None,
                      gym_token: str | None = None, cadence: int = 15,
                      timeout_ms: int = 60000, include_defs: bool = True,
                      factory_rally_compat: bool = True) -> str:
    """Render the inner body of an ``[AIk]{...}`` block for an opponent seat."""
    spec = spec.strip()
    low = spec.lower()
    if low == 'nullai':
        return f'ShortName=NullAI;Version=0.1;Name={name or "NullAI"};Host=0;Team={team};'
    if low.startswith('barb'):
        parts = spec.split(':', 1)
        profile = parts[1].strip() if len(parts) > 1 and parts[1].strip() else 'hard'
        label = name or f'BARb {profile}'
        return (
            f'ShortName=BARb;Version=stable;Name={label};Host=0;Team={team};'
            f'[OPTIONS]{{profile={profile};}}'
        )
    if low in ('bargym', 'selfplay') or low.startswith('bargym:'):
        if gym_port is None:
            raise ValueError('self-play / BarGym opponent requires gym_port')
        label = name or f'BarGym (team {team})'
        return (
            f'ShortName=BarGym;Version=0.1;Name={label};Host=0;Team={team};'
            f'[OPTIONS]{{gym_host={gym_host or "127.0.0.1"};gym_port={int(gym_port)};'
            f'gym_token={gym_token or ""};gym_cadence={int(cadence)};'
            f'gym_timeout_ms={int(timeout_ms)};gym_include_defs={int(include_defs)};'
            f'gym_factory_rally_compat={int(factory_rally_compat)};}}'
        )
    # Generic SkirmishAI "ShortName" or "ShortName:Version"
    short, _, ver = spec.partition(':')
    ver = ver or '0.1'
    return f'ShortName={short};Version={ver};Name={name or short};Host=0;Team={team};'


def write_minimal_widget_config(
    write_dir: str | Path,
    enable_quit_widget: bool = False,
    disabled_widgets: Sequence[str] = (),
) -> None:
    """Write a minimal LuaUI config that disables BAR UI widgets in headless mode.

    When ``enable_quit_widget`` is False, intentionally short-circuits ``BYAR.lua`` so LuaUI
    exits before loading BAR's 300+ UI widgets (0 MB UI overhead).
    When ``enable_quit_widget`` is True, installs a tiny ``LuaUI/Widgets/bargym_quit.lua``
    widget with a valid sandbox-safe ``BYAR.lua`` that disables all ``disabled_widgets`` and
    calls ``Spring.SendCommands('quitforce')`` when ``bargym-quit.txt`` appears so Recoil
    flushes its ``.sdfz`` replay cleanly to disk.
    """
    wd = Path(write_dir)
    if enable_quit_widget:
        wpath = wd / 'LuaUI' / 'Widgets' / 'bargym_quit.lua'
        wpath.parent.mkdir(parents=True, exist_ok=True)
        wpath.write_text(
            'function widget:GetInfo()\n'
            '    return {\n'
            '        name = "BarGym Quit",\n'
            '        desc = "Cleanly exits headless engine when bargym-quit.txt is written so demos flush",\n'
            '        author = "BarGym",\n'
            '        date = "2026",\n'
            '        license = "MIT",\n'
            '        layer = -1000000,\n'
            '        enabled = true,\n'
            '    }\n'
            'end\n'
            'local elapsed = 0\n'
            'function widget:Update(dt)\n'
            '    elapsed = elapsed + (dt or 0)\n'
            '    if elapsed >= 0.05 then\n'
            '        elapsed = 0\n'
            '        local hit = (VFS and VFS.FileExists and VFS.FileExists("LuaUI/Config/bargym-quit.txt", VFS.RAW))\n'
            '        if not hit and io and io.open then\n'
            '            local f = io.open("LuaUI/Config/bargym-quit.txt", "r")\n'
            '            if f then f:close(); hit = true end\n'
            '        end\n'
            '        if hit then\n'
            '            Spring.SendCommands("quitforce")\n'
            '        end\n'
            '    end\n'
            'end\n'
            'function widget:GameOver()\n'
            '    Spring.SendCommands("quitforce")\n'
            'end\n',
            encoding='utf-8',
        )
        cfg_path = wd / 'LuaUI' / 'Config' / 'BYAR.lua'
        cfg_path.parent.mkdir(parents=True, exist_ok=True)
        lines = ['return {', '\tallowUserWidgets = true,', '\tdata = {},', '\torder = {']
        for name in disabled_widgets:
            esc = name.replace('\\', '\\\\').replace('"', '\\"')
            lines.append(f'\t\t["{esc}"] = 0,')
        lines.append('\t\t["BarGym Quit"] = 1,')
        lines.append('\t},')
        lines.append('}')
        cfg_path.write_text('\n'.join(lines) + '\n', encoding='utf-8')
        return
    cfg_path = wd / 'LuaUI' / 'Config' / 'BYAR.lua'
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(
        'return {\n'
        '\tallowUserWidgets = false,\n'
        '\tdata = {},\n'
        '\torder = setmetatable({}, {__index = function() return 0 end}),\n'
        '}\n',
        encoding='utf-8',
    )


def seed_archive_cache(cache_dir: str | Path | None, write_dir: str | Path) -> None:
    """Copy Recoil ArchiveCache*.lua files into ``write_dir/cache`` to skip full archive scanning."""
    if not cache_dir:
        return
    src = Path(cache_dir)
    if not src.is_dir():
        return
    dst = Path(write_dir) / 'cache'
    dst.mkdir(parents=True, exist_ok=True)
    for item in src.iterdir():
        if item.is_file() and 'ArchiveCache' in item.name:
            try:
                shutil.copyfile(item, dst / item.name)
            except OSError:
                pass


def promote_archive_cache(cache_dir: str | Path | None, write_dir: str | Path) -> None:
    """Save newly generated ArchiveCache files back to ``cache_dir`` for future fast starts."""
    if not cache_dir:
        return
    src = Path(write_dir) / 'cache'
    if not src.is_dir():
        return
    dst = Path(cache_dir)
    dst.mkdir(parents=True, exist_ok=True)
    for item in src.iterdir():
        if item.is_file() and 'ArchiveCache' in item.name:
            target = dst / item.name
            if not target.exists() or item.stat().st_size > target.stat().st_size:
                try:
                    tmp = dst / (item.name + '.tmp')
                    shutil.copyfile(item, tmp)
                    tmp.replace(target)
                except OSError:
                    pass


def render_start_script(
    cfg: BarGymConfig,
    gym_port: int,
    gym_token: str,
    seed: int | None = None,
) -> str:
    """Generate a Recoil ``script.txt`` for 1v1, self-play, or team games."""
    timeout_ms = max(1000, int(cfg.ipc_timeout_s * 1000))
    ai0 = opponent_ai_block(
        'bargym',
        team=0,
        name='BarGym',
        gym_host='127.0.0.1',
        gym_port=gym_port,
        gym_token=gym_token,
        cadence=cfg.cadence,
        timeout_ms=timeout_ms,
        include_defs=cfg.include_defs,
        factory_rally_compat=cfg.factory_rally_compat,
    )

    if cfg.team_layout:
        layout = cfg.team_layout['layout']
        slot = int(cfg.team_layout.get('slot', 0))
        ally_spec = str(cfg.team_layout.get('ally', 'BARb:hard'))
        enemy_spec = str(cfg.team_layout.get('enemy', cfg.opponent))
        mine = [t for t in layout['teams'] if t['ally'] == 0]
        theirs = [t for t in layout['teams'] if t['ally'] == 1]
        me = mine[slot % len(mine)]
        order = [me] + [t for t in mine if t is not me] + theirs
        ais = [f'[AI0]{{{ai0}}}']
        teams = []
        for i, t in enumerate(order):
            side = 'Cortex' if i % 2 == 0 else 'Armada'
            color = '0.2 0.5 1' if i == 0 else ('0.3 0.8 0.4' if t['ally'] == 0 else '1 0.2 0.2')
            teams.append(
                f"[TEAM{i}]{{TeamLeader=0;AllyTeam={t['ally']};Side={side};"
                f"StartPosX={t['x']};StartPosZ={t['z']};RGBColor={color};}}"
            )
            if i > 0:
                spec = ally_spec if t['ally'] == 0 else enemy_spec
                role = 'ally' if t['ally'] == 0 else 'enemy'
                label = spec.replace(':', ' ') + f' ({role} {i})'
                ais.append(f'[AI{i}]{{{opponent_ai_block(spec, team=i, name=label)}}}')
        ai_section = '\n'.join(ais)
        team_section = '\n'.join(teams)
        ally_section = '[ALLYTEAM0]{NumAllies=0;}\n[ALLYTEAM1]{NumAllies=0;}'
        startpos = 3
        num_users = len(order) + 1
    else:
        ai1 = opponent_ai_block(
            cfg.opponent,
            team=1,
            gym_host='127.0.0.1',
            gym_port=gym_port,
            gym_token=gym_token,
            cadence=cfg.cadence,
            timeout_ms=timeout_ms,
            include_defs=cfg.include_defs,
            factory_rally_compat=cfg.factory_rally_compat,
        )
        ai_section = f'[AI0]{{{ai0}}}\n[AI1]{{{ai1}}}'
        team_section = (
            f'[TEAM0]{{TeamLeader=0;AllyTeam=0;Side={cfg.sides[0]};RGBColor=0.2 0.5 1;}}\n'
            f'[TEAM1]{{TeamLeader=0;AllyTeam=1;Side={cfg.sides[1]};RGBColor=1 0.2 0.2;}}'
        )
        ally_section = '[ALLYTEAM0]{NumAllies=0;}\n[ALLYTEAM1]{NumAllies=0;}'
        startpos = 1 if cfg.random_start_positions else 0
        num_users = 2

    modopts: dict[str, Any] = {'MaxSpeed': cfg.speed, 'MinSpeed': cfg.speed}
    if cfg.in_place_reset:
        modopts.setdefault('deathmode', 'neverend')
    if seed is not None:
        modopts.setdefault('randomseed', int(seed) & 0x7FFFFFFF)
    modopts.update(cfg.modoptions)
    modopt_str = ';'.join(f'{k}={v}' for k, v in modopts.items()) + ';'

    return (
        '[GAME]{\n'
        f'MapName={cfg.map_name};GameType={cfg.game};\n'
        f'HostIP=127.0.0.1;HostPort=0;IsHost=1;MyPlayerName=Host;StartPosType={startpos};'
        f'NumPlayers=1;NumUsers={num_users};\n'
        '[PLAYER0]{Name=Host;Spectator=1;Team=0;}\n'
        f'{ai_section}\n'
        f'{team_section}\n'
        f'{ally_section}\n'
        f'[MODOPTIONS]{{{modopt_str}}}\n'
        '}\n'
    )
