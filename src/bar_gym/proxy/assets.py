"""One-shot static BAR asset exporter and GPU tensor table loader for the proxy simulator.

Runs a single ~15-second ``spring-headless`` boot with a minimal synced LuaRules mutator
(``bar-proxy-exporter.sdd``) to dump the exact post-``unitdefs_post.lua`` ``UnitDefs``,
``WeaponDefs`` (including full armor-class damage matrices, AoE, projectile speed, salvo,
reload, target categories, weapon types), ``FeatureDefs`` wreck metal, and map terrain grid
into a compact JSON asset pack (``bar_assets.json``).

Also provides pure-Python ``.smf`` heightmap/slope extraction (zero engine needed) and
``AssetTables`` to compile the JSON pack into compact contiguous PyTorch tensors on CPU/GPU.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import struct
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from bar_gym.config import BarGymConfig
from bar_gym.env import BarEnv

EXPORTER_GAME_NAME = 'BAR Proxy Asset Exporter 1.0'

# Bitmask over BAR unit categories used for fast GPU weapon target filtering
CATEGORY_BITS: dict[str, int] = {
    'surface': 1 << 0,
    'land': 1 << 1,
    'ship': 1 << 2,
    'underwater': 1 << 3,
    'vtol': 1 << 4,
    'commander': 1 << 5,
    'building': 1 << 6,
    'mobile': 1 << 7,
    'tank': 1 << 8,
    'bot': 1 << 9,
    'hover': 1 << 10,
    'weapon': 1 << 11,
    'noweapon': 1 << 12,
    'sub': 1 << 13,
    'air': 1 << 14,
    'notair': 1 << 15,
    'notsub': 1 << 16,
    'empable': 1 << 17,
}

# Compact weapon-class IDs driving hit-probability, AoE, and projectile travel behavior on GPU
WEAPON_TYPE_IDS: dict[str, int] = {
    'other': 0,
    'beamlaser': 1,       # instant hit beam (LLT, HLT, Beamer, Commanders)
    'lasercannon': 2,     # fast direct laser bolt (Gator, Flash, AK, Pawns)
    'lightningcannon': 3, # instant hit lightning (Zeus)
    'cannon': 4,          # ballistic plasma/artillery (Thud, Hammer, Stumpy, Wolverine, Luger, Reaper)
    'missilelauncher': 5, # homing/guided rocket/missile (Storm, Rocko, AA, Fighters)
    'starburstlauncher': 6,
    'torpedolauncher': 7,
    'flame': 8,           # close-range AoE cone (Pyro)
    'dgun': 9,            # commander D-Gun
    'aircraftbomb': 10,   # bomber drop
    'melee': 11,
    'emg': 12,            # rapid machinegun / flash / brawler
}

MAX_WEAPON_MOUNTS = 3

_MODINFO = """return {{
  name = 'BAR Proxy Asset Exporter',
  shortname = 'BARPAE',
  version = '1.0',
  mutator = 'proxy_asset_exporter',
  description = 'One-shot post-unitdefs_post static asset exporter for bar-gym GPU proxy',
  modtype = 1,
  depend = {{
    '{base_game}',
  }},
}}
"""

_EXPORTER_GADGET = r"""function gadget:GetInfo()
  return {
    name      = "BAR Proxy Asset Exporter",
    desc      = "Dumps exact post-unitdefs_post UnitDefs, WeaponDefs, armor matrix, and map terrain once",
    author    = "bar-gym",
    date      = "2026-12-13",
    license   = "MIT",
    layer     = 100,
    enabled   = true,
  }
end

if not gadgetHandler:IsSyncedCode() then
  return
end

local spEcho = Spring.Echo
local spGetGroundHeight = Spring.GetGroundHeight
local spSendSkirmishAIMessage = Spring.SendSkirmishAIMessage

local function esc_str(s)
  s = tostring(s or "")
  s = s:gsub("\\", "\\\\"):gsub('"', '\\"'):gsub("\n", "\\n"):gsub("\r", "\\r"):gsub("\t", "\\t")
  return '"' .. s .. '"'
end

local function num(v, def)
  if type(v) ~= "number" or v ~= v or v == math.huge or v == -math.huge then
    return def or 0
  end
  return v
end

local function json_val(v)
  local tv = type(v)
  if tv == "nil" then return "null" end
  if tv == "boolean" then return v and "true" or "false" end
  if tv == "number" then
    if v ~= v or v == math.huge or v == -math.huge then return "0" end
    if math.floor(v) == v and math.abs(v) < 1e12 then
      return string.format("%d", v)
    end
    return string.format("%.6g", v)
  end
  if tv == "string" then return esc_str(v) end
  if tv == "table" then
    local n = #v
    local is_arr = (n > 0)
    if is_arr then
      for k, _ in pairs(v) do
        if type(k) ~= "number" or k < 1 or k > n or math.floor(k) ~= k then
          is_arr = false
          break
        end
      end
    end
    if is_arr then
      local parts = {}
      for i = 1, n do parts[i] = json_val(v[i]) end
      return "[" .. table.concat(parts, ",") .. "]"
    else
      local keys = {}
      for k, _ in pairs(v) do keys[#keys + 1] = tostring(k) end
      table.sort(keys)
      local parts = {}
      for i = 1, #keys do
        local k = keys[i]
        local raw = v[k]
        if raw == nil then raw = v[tonumber(k)] end
        parts[i] = esc_str(k) .. ":" .. json_val(raw)
      end
      return "{" .. table.concat(parts, ",") .. "}"
    end
  end
  return "null"
end

local function emit_chunked(tag, payload)
  local chunk_size = 3600
  local len = #payload
  local idx = 1
  while idx <= len do
    local sub = payload:sub(idx, math.min(len, idx + chunk_size - 1))
    spEcho(tag .. " " .. sub)
    idx = idx + chunk_size
  end
end

local function cat_list(tbl)
  local out = {}
  if type(tbl) == "table" then
    for k, v in pairs(tbl) do
      if v then out[#out + 1] = string.lower(tostring(k)) end
    end
  end
  table.sort(out)
  return out
end

local exported = false

function gadget:GameFrame(f)
  if exported or f < 1 then return end
  exported = true

  -- 1. Armor type table (id -> lower-case name)
  local armors = {}
  if Game and Game.armorTypes then
    for k, v in pairs(Game.armorTypes) do
      if type(k) == "number" and type(v) == "string" then
        armors[tostring(k)] = string.lower(v)
      end
    end
  end

  -- 2. WeaponDefs
  local weapons = {}
  for wdid, wd in pairs(WeaponDefs) do
    if type(wd) == "table" and wd.name then
      local dmgs = {}
      if type(wd.damages) == "table" then
        for ak, av in pairs(wd.damages) do
          if type(av) == "number" and av == av then
            if type(ak) == "number" then
              local aname = armors[tostring(ak)] or ("armor_" .. tostring(ak))
              dmgs[aname] = av
            elseif type(ak) == "string" then
              dmgs[string.lower(ak)] = av
            end
          end
        end
      end
      local cp = wd.customParams or {}
      local cp_clean = {}
      if type(cp) == "table" then
        for ck, cv in pairs(cp) do
          local lk = string.lower(tostring(ck))
          if lk:find("cluster", 1, true) or lk:find("napalm", 1, true) or lk:find("area_onhit", 1, true)
             or lk:find("heat", 1, true) or lk:find("dyn", 1, true) or lk:find("burn", 1, true)
             or lk:find("bogus", 1, true) or lk:find("speceffect", 1, true) or lk:find("overpen", 1, true)
             or lk:find("dmg", 1, true) or lk:find("damage", 1, true) then
            cp_clean[lk] = tostring(cv)
          end
        end
      end
      local d_tbl = type(wd.damages) == "table" and wd.damages or {}
      weapons[wd.name] = {
        id = wdid,
        type = tostring(wd.type or ""),
        range = num(wd.range, 0),
        reload = num(wd.reload, 1),
        salvoSize = math.max(1, math.floor(num(wd.salvoSize, 1))),
        salvoDelay = num(wd.salvoDelay, 0),
        projectiles = math.max(1, math.floor(num(wd.projectiles, 1))),
        aoe = num(wd.damageAreaOfEffect or wd.areaOfEffect, 0),
        edgeEffectiveness = num(wd.edgeEffectiveness, 0),
        projectileSpeed = num(wd.projectilespeed or wd.projectileSpeed, 0),
        accuracy = num(wd.accuracy, 0),
        sprayAngle = num(wd.sprayAngle, 0),
        turnRate = num(wd.turnRate, 0),
        flightTime = num(wd.flightTime, 0),
        highTrajectory = num(wd.highTrajectory, 0),
        heightMod = num(wd.heightMod, 0.2),
        canAttackGround = wd.canAttackGround ~= false,
        energyCost = num(wd.energyCost, 0),
        metalCost = num(wd.metalCost, 0),
        impulseFactor = num(wd.impulseFactor, 0),
        paralyzer = wd.paralyzer == true,
        noSelfDamage = wd.noSelfDamage == true,
        avoidFriendly = wd.avoidFriendly ~= false,
        collideFriendly = wd.collideFriendly == true,
        stockpile = wd.stockpile == true,
        interceptor = num(wd.interceptor, 0),
        isShield = wd.isShield == true,
        waterWeapon = wd.waterWeapon == true,
        tracks = wd.tracks == true,
        burst = math.max(1, math.floor(num(wd.salvoSize, 1))),
        beamTime = num(wd.beamtime or wd.beamTime, 0),
        myGravity = num(wd.myGravity, 0),
        dynDamageExp = num(wd.dynDamageExp or d_tbl.dynDamageExp, 0),
        dynDamageMin = num(wd.dynDamageMin or d_tbl.dynDamageMin, 0),
        dynDamageRange = num(wd.dynDamageRange or d_tbl.dynDamageRange, 0),
        dynDamageInverted = (wd.dynDamageInverted == true) or (d_tbl.dynDamageInverted == true),
        targetMoveError = num(wd.targetMoveError, 0),
        bogus = (cp.bogus ~= nil),
        customParams = cp_clean,
        damages = dmgs,
      }
    end
  end

  -- 3. UnitDefs
  local units = {}
  for udid, ud in pairs(UnitDefs) do
    if type(ud) == "table" and ud.name then
      local mounts = {}
      if type(ud.weapons) == "table" then
        for i = 1, #ud.weapons do
          local m = ud.weapons[i]
          local wd = m and WeaponDefs[m.weaponDef]
          if wd and wd.name then
            mounts[#mounts + 1] = {
              weapon = wd.name,
              onlyTarget = cat_list(m.onlyTargets or m.onlyTargetCategory),
              badTarget = cat_list(m.badTargets or m.badTargetCategory),
              maxAngleDif = num(m.maxAngleDif, -1),
            }
          end
        end
      end
      local build_opts = {}
      if type(ud.buildOptions) == "table" then
        for i = 1, #ud.buildOptions do
          local bud = UnitDefs[ud.buildOptions[i]]
          if bud and bud.name then
            build_opts[#build_opts + 1] = bud.name
          end
        end
      end
      local wreck_metal = 0
      if ud.wreckName and FeatureDefNames and FeatureDefNames[ud.wreckName] then
        wreck_metal = num(FeatureDefNames[ud.wreckName].metal, 0)
      end
      local md = ud.moveDef or {}
      local cp = ud.customParams or {}
      local tech = tonumber(cp.techlevel) or 1
      local is_com = (cp.iscommander ~= nil) or (ud.name:match("^(arm|cor|leg)com") ~= nil)
      local can_fly = ud.canFly == true
      local speed = num(ud.speed, 0)
      local is_building = (ud.isBuilding == true) or (not can_fly and speed <= 0)
      local is_builder = (ud.isBuilder == true) or (#build_opts > 0)
      local is_factory = (ud.isFactory == true) or (is_building and is_builder and #build_opts > 0)
      local armor_name = armors[tostring(ud.armorType or 0)] or "default"

      units[ud.name] = {
        id = udid,
        humanName = tostring(ud.humanName or ud.name),
        health = num(ud.health, 1),
        autoHeal = num(ud.autoHeal, 0),
        idleAutoHeal = num(ud.idleAutoHeal, 0),
        idleTime = num(ud.idleTime, 0),
        armorType = armor_name,
        metalCost = num(ud.metalCost, 0),
        energyCost = num(ud.energyCost, 0),
        buildTime = num(ud.buildTime, 1),
        buildSpeed = num(ud.buildSpeed, 0),
        buildDistance = num(ud.buildDistance, 0),
        extractsMetal = num(ud.extractsMetal, 0),
        energyMake = num(ud.energyMake, 0),
        energyUpkeep = num(ud.energyUpkeep, 0),
        metalMake = num(ud.metalMake, 0),
        windGenerator = num(ud.windGenerator, 0),
        tidalGenerator = num(ud.tidalGenerator, 0),
        metalStorage = num(ud.metalStorage, 0),
        energyStorage = num(ud.energyStorage, 0),
        isFactory = is_factory,
        isBuilding = is_building,
        isBuilder = is_builder,
        isCommander = is_com,
        techLevel = tech,
        speed = speed,
        turnRate = num(ud.turnRate, 0),
        maxAcc = num(ud.maxAcc, 0),
        maxDec = num(ud.maxDec, 0),
        xsize = num(ud.xsize, 2),
        zsize = num(ud.zsize, 2),
        radius = num(ud.radius, 16),
        canFly = can_fly,
        hoverAttack = ud.hoverAttack == true,
        floatOnWater = ud.floatOnWater == true,
        canSubmerge = ud.canSubmerge == true,
        canMove = ud.canMove == true,
        maxSlope = num(md.maxSlope, 0.5),
        minWaterDepth = num(md.minWaterDepth, -1e6),
        maxWaterDepth = num(md.maxWaterDepth, 1e6),
        moveClass = tostring(md.name or ""),
        losRadius = num(ud.losRadius, 0),
        airLosRadius = num(ud.airLosRadius, 0),
        radarRadius = num(ud.radarRadius, 0),
        sonarRadius = num(ud.sonarRadius, 0),
        stealth = ud.stealth == true,
        categories = cat_list(ud.modCategories),
        weapons = mounts,
        buildOptions = build_opts,
        wreckMetal = wreck_metal,
        deathExplosion = tostring(ud.deathExplosion or ""),
        selfDExplosion = tostring(ud.selfDExplosion or ""),
      }
    end
  end

  -- 4. Map terrain grid (64x64 elevation) + metadata
  local mw = Game.mapSizeX or 8192
  local mh = Game.mapSizeZ or 8192
  local gn = 64
  local elev = {}
  for gz = 0, gn - 1 do
    local wz = (gz + 0.5) * mh / gn
    for gx = 0, gn - 1 do
      local wx = (gx + 0.5) * mw / gn
      elev[#elev + 1] = math.floor((spGetGroundHeight(wx, wz) or 0) + 0.5)
    end
  end

  local meta = {
    schema = 1,
    game = tostring(Game.gameName or ""),
    game_version = tostring(Game.gameVersion or ""),
    map = tostring(Game.mapName or ""),
    map_size = { mw, mh },
    gravity = num(Game.gravity, 120),
    wind_min = num(Game.windMin, 0),
    wind_max = num(Game.windMax, 25),
    tidal = num(Game.tidal, 0),
    armor_types = armors,
    elevation_grid = { n = gn, data = elev },
  }

  spEcho("PROXY_ASSETS_BEGIN")
  emit_chunked("PROXY_ASSETS_META", json_val(meta))
  for wname, wd in pairs(weapons) do
    emit_chunked("PROXY_ASSETS_WDEF", json_val({ k = wname, v = wd }))
  end
  for uname, ud in pairs(units) do
    emit_chunked("PROXY_ASSETS_UDEF", json_val({ k = uname, v = ud }))
  end
  spEcho("PROXY_ASSETS_END")
  spSendSkirmishAIMessage(0, "PROXY_ASSETS_READY")
end
"""


def install_exporter_mutator(root_dir: str | Path, *, base_game: str) -> Path:
    """Write ``<root_dir>/games/bar-proxy-exporter.sdd/`` binding to ``base_game``."""
    sdd = Path(root_dir) / 'games' / 'bar-proxy-exporter.sdd'
    gdir = sdd / 'LuaRules' / 'Gadgets'
    gdir.mkdir(parents=True, exist_ok=True)
    (sdd / 'modinfo.lua').write_text(_MODINFO.format(base_game=base_game), encoding='utf-8')
    (gdir / 'proxy_asset_exporter.lua').write_text(_EXPORTER_GADGET, encoding='utf-8')
    return sdd


def _parse_exporter_infolog(infolog_text: str) -> dict[str, Any]:
    """Reassemble chunked ``PROXY_ASSETS_*`` lines emitted by ``proxy_asset_exporter.lua``."""
    # Recoil prefixes lines with "[t=...][f=...] "
    meta_chunks: list[str] = []
    wdef_items: list[str] = []
    udef_items: list[str] = []
    cur_tag: str | None = None
    cur_buf: list[str] = []

    def flush() -> None:
        nonlocal cur_tag, cur_buf
        if not cur_tag or not cur_buf:
            cur_tag, cur_buf = None, []
            return
        joined = ''.join(cur_buf)
        if cur_tag == 'PROXY_ASSETS_META':
            meta_chunks.append(joined)
        elif cur_tag == 'PROXY_ASSETS_WDEF':
            wdef_items.append(joined)
        elif cur_tag == 'PROXY_ASSETS_UDEF':
            udef_items.append(joined)
        cur_tag, cur_buf = None, []

    in_block = False
    for raw_line in infolog_text.splitlines():
        if 'PROXY_ASSETS_BEGIN' in raw_line:
            in_block = True
            continue
        if 'PROXY_ASSETS_END' in raw_line:
            flush()
            break
        if not in_block:
            continue
        m = re.search(r'(PROXY_ASSETS_(?:META|WDEF|UDEF))\s(.*)$', raw_line)
        if not m:
            continue
        tag, chunk = m.group(1), m.group(2)
        if tag != cur_tag or (cur_buf and chunk.startswith('{"k":')):
            flush()
            cur_tag = tag
        cur_buf.append(chunk)
    flush()

    if not meta_chunks:
        raise RuntimeError('PROXY_ASSETS_META not found in infolog.txt; exporter gadget may not have run')
    meta = json.loads(''.join(meta_chunks))
    weapons: dict[str, Any] = {}
    for s in wdef_items:
        row = json.loads(s)
        weapons[row['k']] = row['v']
    units: dict[str, Any] = {}
    for s in udef_items:
        row = json.loads(s)
        units[row['k']] = row['v']
    return {
        'schema': meta.get('schema', 1),
        'meta': meta,
        'weapons': weapons,
        'units': units,
    }


def export_assets(
    *,
    engine: str | Path,
    game_data: str | Path | Sequence[str | Path],
    base_game: str,
    map_name: str = 'Altair_Crossing_V4.1',
    out_path: str | Path,
    library: str | Path | None = None,
) -> dict[str, Any]:
    """Run one ~15s ``spring-headless`` boot and export exact BAR UnitDefs/WeaponDefs/armor/terrain JSON."""
    data_dirs = [game_data] if isinstance(game_data, (str, Path)) else list(game_data)
    with tempfile.TemporaryDirectory(prefix='bar-proxy-export-') as tmp:
        mut_root = Path(tmp) / 'mutator'
        work_dir = Path(tmp) / 'work'
        install_exporter_mutator(mut_root, base_game=base_game)
        cfg = BarGymConfig(
            engine=engine,
            game_data=[mut_root, *data_dirs],
            map_name=map_name,
            game=EXPORTER_GAME_NAME,
            opponent='NullAI',
            max_frames=180,
            cadence=15,
            speed=100.0,
            library=library,
            work_dir=work_dir,
            keep_work_dir=True,
            include_defs=False,  # exporter LuaRules dumps richer post-unitdefs_post data directly
            modoptions={'experimentallegionfaction': 1},
        )
        with BarEnv(cfg) as env:
            obs, _ = env.reset(seed=1)
            for _ in range(12):
                msgs = obs.get('lua_messages') or []
                if any('PROXY_ASSETS_READY' in str(m) for m in msgs):
                    break
                obs, _, term, trunc, _ = env.step([])
                if term or trunc:
                    break
            env.close()

        infolog = work_dir / 'infolog.txt'
        if not infolog.is_file():
            raise FileNotFoundError(f'Expected Recoil infolog at {infolog}')
        assets = _parse_exporter_infolog(infolog.read_text(encoding='utf-8', errors='replace'))

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(assets, separators=(',', ':')), encoding='utf-8')
    return assets


def load_assets(path: str | Path) -> dict[str, Any]:
    """Load an exported ``bar_assets.json`` asset pack."""
    return json.loads(Path(path).read_text(encoding='utf-8'))


def load_map_smf(archive: str | Path, grid_n: int = 64) -> dict[str, Any]:
    """Read a BAR map's ``.smf`` heightmap directly from its ``.sd7``/``.sdz`` archive without Recoil."""
    archive = Path(archive)
    with tempfile.TemporaryDirectory(prefix='bar-smf-') as tmp:
        if archive.suffix.lower() == '.sdz':
            with zipfile.ZipFile(archive) as z:
                names = z.namelist()
                smf = next(n for n in names if n.lower().endswith('.smf'))
                data = z.read(smf)
                info = next((z.read(n).decode('utf-8', 'replace') for n in names if n.lower() == 'mapinfo.lua'), '')
        else:
            import py7zr

            with py7zr.SevenZipFile(archive) as z:
                names = z.getnames()
                smf = next(n for n in names if n.lower().endswith('.smf'))
                targets = [smf] + [n for n in names if n.lower() == 'mapinfo.lua']
                z.extract(path=tmp, targets=targets)
            data = (Path(tmp) / smf).read_bytes()
            ip = Path(tmp) / 'mapinfo.lua'
            info = ip.read_text(encoding='utf-8', errors='replace') if ip.exists() else ''

    if data[:16] != b'spring map file\x00':
        raise ValueError(f'{archive.name}: not an SMF map')
    _, _, mapx, mapy, square, _, _, hmin, hmax, hptr = struct.unpack_from('<iiiiiiiffi', data, 16)
    for name in ('minheight', 'maxheight'):
        m = re.search(name + r'\s*=\s*(-?[\d.]+)', info, re.I)
        if m:
            if name == 'minheight':
                hmin = float(m.group(1))
            else:
                hmax = float(m.group(1))
    raw = np.frombuffer(data, '<u2', (mapx + 1) * (mapy + 1), hptr).reshape(mapy + 1, mapx + 1)
    heights = hmin + raw.astype(np.float32) * ((hmax - hmin) / 65536.0)
    size_x, size_z = int(mapx * square), int(mapy * square)
    gz, gx = np.gradient(heights, size_z / max(1, heights.shape[0] - 1), size_x / max(1, heights.shape[1] - 1))
    slope = np.hypot(gx, gz)

    zs = np.linspace(0, heights.shape[0] - 1, grid_n).round().astype(int)
    xs = np.linspace(0, heights.shape[1] - 1, grid_n).round().astype(int)
    h_grid = heights[np.ix_(zs, xs)].astype(np.float32)
    s_grid = slope[np.ix_(zs, xs)].astype(np.float32)
    return {
        'map_size': [size_x, size_z],
        'grid_n': grid_n,
        'elevation': h_grid,
        'slope': s_grid,
    }


def _cats_to_mask(cats: Sequence[str] | None) -> int:
    mask = 0
    for c in cats or ():
        bit = CATEGORY_BITS.get(str(c).lower())
        if bit is not None:
            mask |= bit
    return mask


def _weapon_type_id(wtype: str, wname: str = '') -> int:
    low = str(wtype or '').lower()
    if low in WEAPON_TYPE_IDS:
        return WEAPON_TYPE_IDS[low]
    if 'dgun' in low or 'disintegrator' in wname.lower():
        return WEAPON_TYPE_IDS['dgun']
    if 'emg' in low:
        return WEAPON_TYPE_IDS['emg']
    if 'laser' in low:
        return WEAPON_TYPE_IDS['lasercannon']
    if 'beam' in low:
        return WEAPON_TYPE_IDS['beamlaser']
    if 'cannon' in low:
        return WEAPON_TYPE_IDS['cannon']
    if 'missile' in low or 'rocket' in low:
        return WEAPON_TYPE_IDS['missilelauncher']
    if 'bomb' in low:
        return WEAPON_TYPE_IDS['aircraftbomb']
    if 'flame' in low:
        return WEAPON_TYPE_IDS['flame']
    if 'lightning' in low:
        return WEAPON_TYPE_IDS['lightningcannon']
    if 'torpedo' in low:
        return WEAPON_TYPE_IDS['torpedolauncher']
    return WEAPON_TYPE_IDS['other']


@dataclass
class AssetTables:
    """Contiguous GPU/CPU lookup tensors compiled from ``bar_assets.json``."""

    device: Any
    unit_names: list[str]
    name_to_id: dict[str, int]
    armor_names: list[str]
    armor_to_id: dict[str, int]
    weapon_names: list[str]
    weapon_to_id: dict[str, int]

    # Per-unit tensors [U]
    health: Any
    auto_heal: Any
    armor_id: Any
    metal_cost: Any
    energy_cost: Any
    build_time: Any
    build_speed: Any
    extracts_metal: Any
    energy_make: Any
    wind_gen: Any
    tidal_gen: Any
    speed: Any
    turn_rate: Any          # radians / sec
    footprint_r: Any        # elmos
    los_radius: Any
    radar_radius: Any
    can_fly: Any
    hover_attack: Any
    is_building: Any
    is_factory: Any
    is_commander: Any
    can_submerge: Any
    float_on_water: Any
    max_slope: Any
    cat_mask: Any           # int32 bitmask of unit categories
    wreck_metal: Any
    death_dmg: Any          # death explosion damage (critical for commanders / volatile units)
    death_aoe: Any
    max_weapon_range: Any   # primary engagement range

    # Per-unit weapon mounts [U, MAX_WEAPON_MOUNTS]
    mount_wid: Any          # int64 weapon index (0 = none)
    mount_only_cat: Any     # int32 bitmask (0 = no restriction)
    mount_bad_cat: Any      # int32 bitmask
    mount_can_ground: Any   # bool: can hit ground/surface targets
    mount_can_air: Any      # bool: can hit VTOL/air targets
    mount_can_sub: Any      # bool: can hit underwater targets
    mount_max_angle: Any    # float32 cos(half-cone) firing arc (-1 = full 360 turret)

    # Per-weapon tensors [W]
    w_type: Any             # int64 WEAPON_TYPE_IDS
    w_range: Any
    w_reload: Any
    w_salvo: Any            # salvoSize * projectiles
    w_projectiles: Any      # projectiles per shot (>1 = shotgun/cluster spread)
    w_aoe: Any
    w_edge_eff: Any
    w_proj_speed: Any
    w_accuracy: Any         # radians spread (accuracy + sprayAngle)
    w_energy_shot: Any
    w_height_mod: Any
    w_paralyzer: Any
    w_para_time: Any        # Spring paralyzedamagetime (seconds max EMP stun cap)
    w_tme: Any              # Spring targetMoveError (aim lead error vs fast-moving targets)
    w_tracks: Any
    w_high_traj: Any
    w_dyn_exp: Any
    w_dyn_min: Any
    w_dyn_rng: Any
    w_dyn_inv: Any
    w_dmg_matrix: Any       # [W, A] float32 exact base damage per armor class
    w_cluster_dmg: Any      # [W, A] float32 additional cluster submunition damage per armor class
    w_dot_dmg: Any          # [W, A] float32 additional area-on-hit napalm/burn DoT damage per armor class
    w_fork_dmg: Any         # [W] float32 chain-lightning fork fraction (spark_forkdamage, e.g. armzeus/armlatnk)
    w_pierce: Any           # [W] bool railgun overpenetrate line-piercing flag (e.g. legsrail/legrail)

    # Default map elevation/slope grid [G, G]
    map_size: tuple[float, float]
    elevation: Any
    slope: Any

    @classmethod
    def from_dict(cls, assets: dict[str, Any], device: str | Any = 'cpu') -> 'AssetTables':
        import torch

        dev = torch.device(device)
        meta = assets['meta']
        raw_units: dict[str, Any] = assets['units']
        raw_weapons: dict[str, Any] = assets['weapons']

        # Index 0 is reserved for empty/padding
        unit_names = ['<none>'] + sorted(raw_units.keys())
        name_to_id = {n: i for i, n in enumerate(unit_names)}

        armor_set = {'default'}
        for _, aname in (meta.get('armor_types') or {}).items():
            armor_set.add(str(aname).lower())
        for u in raw_units.values():
            armor_set.add(str(u.get('armorType', 'default')).lower())
        armor_names = ['default'] + sorted(armor_set - {'default'})
        armor_to_id = {n: i for i, n in enumerate(armor_names)}

        weapon_names = ['<none>'] + sorted(raw_weapons.keys())
        weapon_to_id = {n: i for i, n in enumerate(weapon_names)}

        U, W, A = len(unit_names), len(weapon_names), len(armor_names)

        # Build weapon arrays
        w_type = np.zeros(W, np.int64)
        w_range = np.zeros(W, np.float32)
        w_reload = np.ones(W, np.float32)
        w_salvo = np.ones(W, np.float32)
        w_projectiles = np.ones(W, np.float32)
        w_aoe = np.zeros(W, np.float32)
        w_edge_eff = np.zeros(W, np.float32)
        w_proj_speed = np.full(W, 500.0, np.float32)
        w_accuracy = np.zeros(W, np.float32)
        w_energy_shot = np.zeros(W, np.float32)
        w_height_mod = np.full(W, 0.2, np.float32)
        w_paralyzer = np.zeros(W, np.bool_)
        w_para_time = np.full(W, 10.0, np.float32)
        w_tme = np.zeros(W, np.float32)
        w_tracks = np.zeros(W, np.bool_)
        w_high_traj = np.zeros(W, np.bool_)
        w_dyn_exp = np.zeros(W, np.float32)
        w_dyn_min = np.zeros(W, np.float32)
        w_dyn_rng = np.zeros(W, np.float32)
        w_dyn_inv = np.zeros(W, np.bool_)
        w_can_ground_raw = np.ones(W, np.bool_)
        w_water = np.zeros(W, np.bool_)
        w_dmg_matrix = np.zeros((W, A), np.float32)
        w_cluster_dmg = np.zeros((W, A), np.float32)
        w_dot_dmg = np.zeros((W, A), np.float32)
        w_fork_dmg = np.zeros(W, np.float32)
        w_pierce = np.zeros(W, np.bool_)

        for wi in range(1, W):
            wn = weapon_names[wi]
            wd = raw_weapons[wn]
            if wd.get('isShield') or wd.get('bogus') or int(wd.get('interceptor', 0)) > 0:
                continue
            w_type[wi] = _weapon_type_id(wd.get('type', ''), wn)
            w_range[wi] = max(0.0, float(wd.get('range', 0.0)))
            salvo_sz = max(1.0, float(wd.get('salvoSize', 1)))
            salvo_del = max(0.0, float(wd.get('salvoDelay', 0.0)))
            # Exact Spring/Recoil burst cycle time: reload + (salvoSize - 1) * salvoDelay
            # (e.g. armpw/armflash: 0.30 + 2*0.10 = 0.50s -> 54.0 DPS; corpyro: 1.10 + 15*0.033 = 1.60s -> 165 DPS)
            w_reload[wi] = max(0.05, float(wd.get('reload', 1.0)) + (salvo_sz - 1.0) * salvo_del)
            w_projectiles[wi] = max(1.0, float(wd.get('projectiles', 1)))
            w_salvo[wi] = salvo_sz * w_projectiles[wi]
            w_aoe[wi] = max(0.0, float(wd.get('aoe', 0.0)))
            w_edge_eff[wi] = float(np.clip(wd.get('edgeEffectiveness', 0.0), 0.0, 1.0))
            ps = float(wd.get('projectileSpeed', 0.0))
            # Spring stores weapon projectileSpeed in elmos/frame (x30 for elmos/sec) when small (< 150)
            # or already in elmos/sec depending on API; Lua WeaponDefs.projectilespeed is in elmos/frame!
            if 0.0 < ps < 150.0:
                ps = ps * 30.0
            if w_type[wi] in (WEAPON_TYPE_IDS['beamlaser'], WEAPON_TYPE_IDS['lightningcannon']):
                ps = 1e6
            w_proj_speed[wi] = max(60.0, ps if ps > 0 else 500.0)
            # Recoil Lua WeaponDefs already converts accuracy & sprayAngle to radians
            acc = float(wd.get('accuracy', 0.0)) + float(wd.get('sprayAngle', 0.0))
            if acc > 6.3:  # defensive fallback if raw 65536-scaled integer ever passed
                acc = acc / 10430.0
            w_accuracy[wi] = min(1.0, max(0.0, acc))
            w_energy_shot[wi] = max(0.0, float(wd.get('energyCost', 0.0)))
            w_height_mod[wi] = float(wd.get('heightMod', 0.2))
            w_paralyzer[wi] = bool(wd.get('paralyzer', False))
            w_tme[wi] = max(0.0, float(wd.get('targetMoveError', 0.0)))
            w_tracks[wi] = bool(wd.get('tracks', False))
            w_high_traj[wi] = (int(wd.get('highTrajectory', 0)) == 1) or (float(wd.get('myGravity', 0.0)) >= 0.15)
            w_dyn_exp[wi] = max(0.0, float(wd.get('dynDamageExp', 0.0)))
            w_dyn_min[wi] = max(0.0, float(wd.get('dynDamageMin', 0.0)))
            w_dyn_rng[wi] = max(0.0, float(wd.get('dynDamageRange', 0.0))) or w_range[wi]
            w_dyn_inv[wi] = bool(wd.get('dynDamageInverted', False))
            w_can_ground_raw[wi] = bool(wd.get('canAttackGround', True))
            w_water[wi] = bool(wd.get('waterWeapon', False))

            dmgs = wd.get('damages') or {}
            pdt = float(dmgs.get('paralyzedamagetime', 0.0) or 0.0)
            if pdt > 0.0:
                w_para_time[wi] = pdt
            default_dmg = float(dmgs.get('default', 0.0))
            if default_dmg <= 0.0 and dmgs:
                # Fallback if keyed by '0'
                default_dmg = float(dmgs.get('0', next(iter(dmgs.values()), 0.0)))
            w_dmg_matrix[wi, :] = default_dmg
            for aname, aval in dmgs.items():
                aid = armor_to_id.get(str(aname).lower())
                if aid is not None:
                    w_dmg_matrix[wi, aid] = float(aval)

            # Resolve BAR LuaRules customParams special weapon damage into separate calibratable tables:
            # 1) Cluster submunitions (e.g. legamcluster, legcluster)
            cp = wd.get('customParams') or {}
            c_def = cp.get('cluster_def')
            c_num = float(cp.get('cluster_number', 0) or 0)
            if c_def and c_num > 0 and c_def in raw_weapons:
                sub_wd = raw_weapons[c_def]
                sub_dmgs = sub_wd.get('damages') or {}
                sub_def = float(sub_dmgs.get('default', 0.0))
                if sub_def > 0.0:
                    w_cluster_dmg[wi, :] = sub_def * c_num
                    for aname, aval in sub_dmgs.items():
                        aid = armor_to_id.get(str(aname).lower())
                        if aid is not None:
                            w_cluster_dmg[wi, aid] = float(aval) * c_num
                w_aoe[wi] = max(w_aoe[wi], float(sub_wd.get('aoe', 0.0)) * 1.25)
                w_edge_eff[wi] = max(w_edge_eff[wi], 0.40)

            # 2) Area-on-hit napalm/acid DoT (e.g. legbar, legbart, legperdition)
            dot_dps = float(cp.get('area_onhit_damage', 0) or 0)
            dot_time = float(cp.get('area_onhit_time', 0) or 0)
            dot_rng = float(cp.get('area_onhit_range', 0) or 0)
            if dot_dps > 0.0 and dot_time > 0.0:
                total_dot = dot_dps * dot_time
                vtol_aid_tmp = armor_to_id.get('vtol', -1)
                for aid in range(A):
                    if aid != vtol_aid_tmp and w_dmg_matrix[wi, aid] > 0.0:
                        w_dot_dmg[wi, aid] = total_dot
                w_aoe[wi] = max(w_aoe[wi], dot_rng)
                w_edge_eff[wi] = max(w_edge_eff[wi], 0.45)

            # 3) Chain lightning fork (spark_forkdamage) & railgun overpenetrate (capped secondary hits, not 360° explosion)
            fork_v = float(cp.get('spark_forkdamage', 0) or 0)
            if fork_v > 0.0:
                w_fork_dmg[wi] = min(1.0, fork_v)
            if cp.get('overpenetrate'):
                w_pierce[wi] = True

        # Build unit arrays
        health = np.ones(U, np.float32)
        auto_heal = np.zeros(U, np.float32)
        armor_id = np.zeros(U, np.int64)
        metal_cost = np.zeros(U, np.float32)
        energy_cost = np.zeros(U, np.float32)
        build_time = np.ones(U, np.float32)
        build_speed = np.zeros(U, np.float32)
        extracts_metal = np.zeros(U, np.float32)
        energy_make = np.zeros(U, np.float32)
        wind_gen = np.zeros(U, np.float32)
        tidal_gen = np.zeros(U, np.float32)
        speed = np.zeros(U, np.float32)
        turn_rate = np.full(U, 3.0, np.float32)
        footprint_r = np.full(U, 16.0, np.float32)
        los_radius = np.full(U, 400.0, np.float32)
        radar_radius = np.zeros(U, np.float32)
        can_fly = np.zeros(U, np.bool_)
        hover_attack = np.zeros(U, np.bool_)
        is_building = np.zeros(U, np.bool_)
        is_factory = np.zeros(U, np.bool_)
        is_commander = np.zeros(U, np.bool_)
        can_submerge = np.zeros(U, np.bool_)
        float_on_water = np.zeros(U, np.bool_)
        max_slope = np.full(U, 0.5, np.float32)
        cat_mask = np.zeros(U, np.int32)
        wreck_metal = np.zeros(U, np.float32)
        death_dmg = np.zeros(U, np.float32)
        death_aoe = np.zeros(U, np.float32)
        max_weapon_range = np.zeros(U, np.float32)

        mount_wid = np.zeros((U, MAX_WEAPON_MOUNTS), np.int64)
        mount_only_cat = np.zeros((U, MAX_WEAPON_MOUNTS), np.int32)
        mount_bad_cat = np.zeros((U, MAX_WEAPON_MOUNTS), np.int32)
        mount_can_ground = np.zeros((U, MAX_WEAPON_MOUNTS), np.bool_)
        mount_can_air = np.zeros((U, MAX_WEAPON_MOUNTS), np.bool_)
        mount_can_sub = np.zeros((U, MAX_WEAPON_MOUNTS), np.bool_)
        mount_max_angle = np.full((U, MAX_WEAPON_MOUNTS), -1.0, np.float32)

        vtol_bit = CATEGORY_BITS['vtol'] | CATEGORY_BITS['air']
        sub_bit = CATEGORY_BITS['underwater'] | CATEGORY_BITS['sub']
        surf_bit = CATEGORY_BITS['surface'] | CATEGORY_BITS['land'] | CATEGORY_BITS['ship']

        for ui in range(1, U):
            un = unit_names[ui]
            ud = raw_units[un]
            health[ui] = max(1.0, float(ud.get('health', 1.0)))
            auto_heal[ui] = max(0.0, float(ud.get('autoHeal', 0.0)))
            armor_id[ui] = armor_to_id.get(str(ud.get('armorType', 'default')).lower(), 0)
            metal_cost[ui] = max(0.0, float(ud.get('metalCost', 0.0)))
            energy_cost[ui] = max(0.0, float(ud.get('energyCost', 0.0)))
            build_time[ui] = max(1.0, float(ud.get('buildTime', 1.0)))
            build_speed[ui] = max(0.0, float(ud.get('buildSpeed', 0.0)))
            extracts_metal[ui] = max(0.0, float(ud.get('extractsMetal', 0.0)))
            energy_make[ui] = float(ud.get('energyMake', 0.0)) - float(ud.get('energyUpkeep', 0.0))
            wind_gen[ui] = max(0.0, float(ud.get('windGenerator', 0.0)))
            tidal_gen[ui] = max(0.0, float(ud.get('tidalGenerator', 0.0)))
            speed[ui] = max(0.0, float(ud.get('speed', 0.0)))
            # Recoil turnRate is angular units per frame (~65536 = 2*pi, 30 fps)
            tr = float(ud.get('turnRate', 600.0))
            turn_rate[ui] = max(0.4, tr * 30.0 * (2.0 * math.pi / 65536.0))
            xs, zs = float(ud.get('xsize', 2)), float(ud.get('zsize', 2))
            rad = float(ud.get('radius', 0.0))
            # Spring xsize/zsize are in 8-elmo squares; footprint radius = 4 * sqrt(xs*zs)
            fp_r = max(10.0, 4.0 * math.sqrt(max(1.0, xs * zs)))
            footprint_r[ui] = max(fp_r, rad * 0.75) if rad > 0 else fp_r
            los_radius[ui] = max(64.0, float(ud.get('losRadius', 400.0)))
            radar_radius[ui] = max(0.0, float(ud.get('radarRadius', 0.0)))
            can_fly[ui] = bool(ud.get('canFly', False))
            hover_attack[ui] = bool(ud.get('hoverAttack', False))
            is_building[ui] = bool(ud.get('isBuilding', False))
            is_factory[ui] = bool(ud.get('isFactory', False))
            is_commander[ui] = bool(ud.get('isCommander', False))
            can_submerge[ui] = bool(ud.get('canSubmerge', False))
            float_on_water[ui] = bool(ud.get('floatOnWater', False))
            max_slope[ui] = max(0.1, float(ud.get('maxSlope', 0.5)))
            wreck_metal[ui] = max(0.0, float(ud.get('wreckMetal', 0.0)))

            cm = _cats_to_mask(ud.get('categories'))
            if can_fly[ui]:
                cm |= CATEGORY_BITS['vtol'] | CATEGORY_BITS['air']
            else:
                cm |= CATEGORY_BITS['surface']
            if can_submerge[ui]:
                cm |= CATEGORY_BITS['underwater']
            if is_commander[ui]:
                cm |= CATEGORY_BITS['commander']
            if is_building[ui]:
                cm |= CATEGORY_BITS['building']
            else:
                cm |= CATEGORY_BITS['mobile']
            cat_mask[ui] = cm

            # Death explosion (especially Commander nuclear blast / crawling bombs)
            dex_name = str(ud.get('deathExplosion', '')).lower()
            if dex_name and dex_name in raw_weapons:
                dwd = raw_weapons[dex_name]
                d_dmgs = dwd.get('damages') or {}
                death_dmg[ui] = float(d_dmgs.get('default', 0.0))
                death_aoe[ui] = float(dwd.get('aoe', 0.0))

            # Weapon mounts: keep up to MAX_WEAPON_MOUNTS real offensive mounts
            # Put dry-land/air mounts before underwater-only mounts so active_mounts stays compact
            parsed_mounts: list[tuple[int, int, int, int, bool, bool, bool, float, float]] = []
            for m in ud.get('weapons') or ():
                wn = m.get('weapon')
                wi = weapon_to_id.get(wn, 0)
                if wi == 0 or w_range[wi] <= 0.0:
                    continue
                if w_dmg_matrix[wi].max() <= 0.0:
                    continue
                # Skip manual-only D-Gun as auto-fire mount (handled separately by commander logic)
                if w_type[wi] == WEAPON_TYPE_IDS['dgun']:
                    continue
                only_cats = [str(c).lower() for c in (m.get('onlyTarget') or ())]
                bad_cats = [str(c).lower() for c in (m.get('badTarget') or ())]
                oc_mask = _cats_to_mask(only_cats)
                bc_mask = _cats_to_mask(bad_cats)

                # Determine domain eligibility accurately from BAR's onlyTargets
                if only_cats:
                    cat_set = set(only_cats)
                    c_air = bool(cat_set & {'vtol', 'air', 'all', 'notsub', 'empable', 't4air'}) and 'notair' not in cat_set
                    c_sub = bool(cat_set & {'underwater', 'sub', 'canbeuw', 'all', 'notair'}) or w_water[wi]
                    c_gnd = bool(cat_set & {'surface', 'land', 'ship', 'notsub', 'notair', 'notship', 'nothover', 'all', 'building', 'mobile', 'tank', 'bot', 'commander', 'empable'})
                    # Pure vtol/air-only mounts cannot target ground
                    if cat_set <= {'vtol', 'air', 't4air'}:
                        c_gnd = False
                        c_sub = False
                    # Pure underwater mounts cannot target air or land surface
                    if cat_set <= {'underwater', 'sub', 'canbeuw'}:
                        c_gnd = False
                        c_air = False
                else:
                    c_air = (w_type[wi] != WEAPON_TYPE_IDS['torpedolauncher']) and (w_type[wi] != WEAPON_TYPE_IDS['aircraftbomb'])
                    c_sub = w_water[wi]
                    c_gnd = w_type[wi] != WEAPON_TYPE_IDS['torpedolauncher']

                # Explicit AA weapons (vtol damage >> default damage) cannot hit ground
                vtol_aid = armor_to_id.get('vtol', -1)
                if vtol_aid >= 0:
                    d_def = float(w_dmg_matrix[wi, 0])
                    d_vtol = float(w_dmg_matrix[wi, vtol_aid])
                    if d_vtol >= 20.0 and d_def <= 5.0 and d_vtol >= 5.0 * max(1.0, d_def):
                        c_air = True
                        c_gnd = False
                # Water-only weapons (e.g. armcomsealaser, corcomsealaser, torpedoes) cannot fire on dry land!
                if w_water[wi] or w_type[wi] == WEAPON_TYPE_IDS['torpedolauncher'] or 'sealaser' in str(wn).lower():
                    c_gnd = False
                    c_air = False
                    c_sub = True
                if w_type[wi] == WEAPON_TYPE_IDS['aircraftbomb']:
                    c_air = False
                    c_gnd = True
                if not w_can_ground_raw[wi] and c_air and not any(c in only_cats for c in ('surface', 'land', 'ship', 'notsub')):
                    c_gnd = False
                # Ballistic plasma/tank/artillery cannons cannot reliably engage flying VTOLs unless explicitly AA
                if w_type[wi] == WEAPON_TYPE_IDS['cannon'] and 'vtol' not in only_cats and 'air' not in only_cats:
                    c_air = False

                prio = 0 if (c_gnd or c_air) else 1
                parsed_mounts.append((prio, wi, oc_mask, bc_mask, c_gnd, c_air, c_sub, float(m.get('maxAngleDif', -1.0)), float(w_range[wi])))

            parsed_mounts.sort(key=lambda x: x[0])
            best_rng = 0.0
            for slot, (_, wi, oc_mask, bc_mask, c_gnd, c_air, c_sub, max_ang, wrng) in enumerate(parsed_mounts[:MAX_WEAPON_MOUNTS]):
                mount_wid[ui, slot] = wi
                mount_only_cat[ui, slot] = oc_mask
                mount_bad_cat[ui, slot] = bc_mask
                mount_can_ground[ui, slot] = c_gnd
                mount_can_air[ui, slot] = c_air
                mount_can_sub[ui, slot] = c_sub
                mount_max_angle[ui, slot] = max_ang
                if c_gnd or c_air:
                    best_rng = max(best_rng, wrng)
            max_weapon_range[ui] = best_rng

        # Elevation & slope grid from meta
        ms = meta.get('map_size') or [8192, 8192]
        map_size = (float(ms[0]), float(ms[1]))
        eg = meta.get('elevation_grid') or {}
        gn = int(eg.get('n', 64))
        edata = eg.get('data')
        if edata and len(edata) == gn * gn:
            h_grid = np.asarray(edata, dtype=np.float32).reshape(gn, gn)
        else:
            h_grid = np.zeros((gn, gn), dtype=np.float32)
        gz, gx = np.gradient(h_grid, map_size[1] / max(1, gn - 1), map_size[0] / max(1, gn - 1))
        grad = np.hypot(gx, gz).astype(np.float32)
        # Spring MoveDef.maxSlope is in (1 - cos(theta)) units, not tan(theta)=|grad|!
        s_grid = (1.0 - 1.0 / np.sqrt(1.0 + grad * grad)).astype(np.float32)

        def t(arr, dtype=None):
            return torch.as_tensor(arr, dtype=dtype, device=dev)

        return cls(
            device=dev,
            unit_names=unit_names,
            name_to_id=name_to_id,
            armor_names=armor_names,
            armor_to_id=armor_to_id,
            weapon_names=weapon_names,
            weapon_to_id=weapon_to_id,
            health=t(health),
            auto_heal=t(auto_heal),
            armor_id=t(armor_id),
            metal_cost=t(metal_cost),
            energy_cost=t(energy_cost),
            build_time=t(build_time),
            build_speed=t(build_speed),
            extracts_metal=t(extracts_metal),
            energy_make=t(energy_make),
            wind_gen=t(wind_gen),
            tidal_gen=t(tidal_gen),
            speed=t(speed),
            turn_rate=t(turn_rate),
            footprint_r=t(footprint_r),
            los_radius=t(los_radius),
            radar_radius=t(radar_radius),
            can_fly=t(can_fly),
            hover_attack=t(hover_attack),
            is_building=t(is_building),
            is_factory=t(is_factory),
            is_commander=t(is_commander),
            can_submerge=t(can_submerge),
            float_on_water=t(float_on_water),
            max_slope=t(max_slope),
            cat_mask=t(cat_mask),
            wreck_metal=t(wreck_metal),
            death_dmg=t(death_dmg),
            death_aoe=t(death_aoe),
            max_weapon_range=t(max_weapon_range),
            mount_wid=t(mount_wid),
            mount_only_cat=t(mount_only_cat),
            mount_bad_cat=t(mount_bad_cat),
            mount_can_ground=t(mount_can_ground),
            mount_can_air=t(mount_can_air),
            mount_can_sub=t(mount_can_sub),
            mount_max_angle=t(mount_max_angle),
            w_type=t(w_type),
            w_range=t(w_range),
            w_reload=t(w_reload),
            w_salvo=t(w_salvo),
            w_projectiles=t(w_projectiles),
            w_aoe=t(w_aoe),
            w_edge_eff=t(w_edge_eff),
            w_proj_speed=t(w_proj_speed),
            w_accuracy=t(w_accuracy),
            w_energy_shot=t(w_energy_shot),
            w_height_mod=t(w_height_mod),
            w_paralyzer=t(w_paralyzer),
            w_para_time=t(w_para_time),
            w_tme=t(w_tme),
            w_tracks=t(w_tracks),
            w_high_traj=t(w_high_traj),
            w_dyn_exp=t(w_dyn_exp),
            w_dyn_min=t(w_dyn_min),
            w_dyn_rng=t(w_dyn_rng),
            w_dyn_inv=t(w_dyn_inv),
            w_dmg_matrix=t(w_dmg_matrix),
            w_cluster_dmg=t(w_cluster_dmg),
            w_dot_dmg=t(w_dot_dmg),
            w_fork_dmg=t(w_fork_dmg),
            w_pierce=t(w_pierce),
            map_size=map_size,
            elevation=t(h_grid),
            slope=t(s_grid),
        )


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description='Export static BAR UnitDefs, WeaponDefs, armor matrix, and map grid.')
    parser.add_argument('--engine', required=True, help='Path to recoil engine dir or spring-headless executable')
    parser.add_argument('--game-data', required=True, help='Path to BAR data directory')
    parser.add_argument('--game', required=True, help='Base BAR game string (e.g. "Beyond All Reason test-32235-f9206a9")')
    parser.add_argument('--map', default='Altair_Crossing_V4.1', help='Map name to load for export')
    parser.add_argument('--out', required=True, help='Output JSON path (e.g. E:/Programming/bar-bot/proxy-eval/bar_assets.json)')
    args = parser.parse_args(argv)

    assets = export_assets(
        engine=args.engine,
        game_data=args.game_data,
        base_game=args.game,
        map_name=args.map,
        out_path=args.out,
    )
    print(
        f"Exported {len(assets['units'])} UnitDefs, {len(assets['weapons'])} WeaponDefs, "
        f"{len(assets['meta'].get('armor_types', {}))} armor types ({assets['meta'].get('game')} {assets['meta'].get('game_version')}) -> {args.out}"
    )


if __name__ == '__main__':
    main()
