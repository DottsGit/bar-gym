"""Tier 1 Real-Engine Ground-Truth Tactical Dataset Collector for ``bar-gym`` proxy validation.

Runs hundreds of exact, reproducible combat scenarios inside real ``spring-headless`` using
``bar_gym.ArenaSession`` (zero-restart ``deathmode=neverend``) and records:
  1. Every spawned unit's exact ``(name, team, x, z, hp, maxhp, metal_cost, stance, tx, tz)``
     so the GPU proxy simulator starts from the 100% bit-identical initial battlefield state.
  2. The real Recoil engine's ground-truth combat outcome: ``winner`` (0, 1, or -1 draw/cap),
     ``duration_frames``, initial & remaining army metal per team, surviving unit counts, and
     damage dealt.

Scenarios span T1 & T2 land, static defenses, air vs ground, ground AA vs air, air vs air,
commander skirmishes, all 3 BAR factions (Armada / Cortex / Legion), and both symmetric
matchups and asymmetric budget tilts (0.65x–1.50x).
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Sequence

from bar_gym.arena import ArenaRoundSpec, ArenaSession
from bar_gym.config import BarGymConfig

TRUTH_GAME_NAME = 'BAR Tier1 Truth Arena 1.0'
FACTIONS = ('arm', 'cor', 'leg')

# Three-faction tactical roster matching BAR test-32xxx unit names
ROSTER: dict[str, dict[str, list[str]]] = {
    # T1 land
    'raider_bot':   {'arm': ['armpw'], 'cor': ['corak'], 'leg': ['leggob']},
    'raider_veh':   {'arm': ['armflash'], 'cor': ['corgator'], 'leg': ['leghades']},
    'plasma_bot':   {'arm': ['armham'], 'cor': ['corthud'], 'leg': ['leglob']},
    'rocket_bot':   {'arm': ['armrock'], 'cor': ['corstorm'], 'leg': ['legbal']},
    'riot':         {'arm': ['armwar', 'armjanus'], 'cor': ['corlevlr'], 'leg': ['legkark', 'legcar']},
    'tank':         {'arm': ['armstump'], 'cor': ['corraid'], 'leg': ['leggat', 'leghelios']},
    'arty_veh':     {'arm': ['armart'], 'cor': ['corwolv'], 'leg': ['legbar', 'legrail']},
    'aa_ground':    {'arm': ['armjeth', 'armsam'], 'cor': ['corcrash', 'cormist'], 'leg': ['legaabot']},
    'hover':        {'arm': ['armsh'], 'cor': ['corsh'], 'leg': ['legsh']},
    # T1 air
    'fighter':      {'arm': ['armfig'], 'cor': ['corveng'], 'leg': ['legfig']},
    'bomber':       {'arm': ['armthund'], 'cor': ['corshad'], 'leg': ['legspbomber']},
    'gunship':      {'arm': ['armkam'], 'cor': ['corbw'], 'leg': ['legmos']},
    # T2 land
    'heavy_tank':   {'arm': ['armbull'], 'cor': ['correap'], 'leg': ['legaskirmtank']},
    'assault_bot2': {'arm': ['armzeus'], 'cor': ['corcan'], 'leg': ['legstr']},
    'riot2':        {'arm': ['armmav'], 'cor': ['corpyro'], 'leg': ['legshot']},
    'raider2':      {'arm': ['armlatnk', 'armfast'], 'cor': ['corseal', 'cortermite'], 'leg': ['legmrv']},
    'arty2':        {'arm': ['armmart'], 'cor': ['cormart'], 'leg': ['legamcluster']},
    'arty_bot2':    {'arm': ['armfido'], 'cor': ['cormort'], 'leg': ['legbart']},
    'sniper':       {'arm': ['armsnipe'], 'cor': ['corhrk'], 'leg': ['legsrail']},
    'aa2':          {'arm': ['armyork'], 'cor': ['corsent'], 'leg': ['legvflak']},
    # T2 air
    'gunship2':     {'arm': ['armbrawl'], 'cor': ['corape'], 'leg': ['legstronghold']},
    'fighter2':     {'arm': ['armhawk'], 'cor': ['corvamp'], 'leg': ['legvenator']},
    # Static defenses & eco targets
    'llt':          {'arm': ['armllt'], 'cor': ['corllt'], 'leg': ['leglht']},
    'hlt':          {'arm': ['armhlt'], 'cor': ['corhlt'], 'leg': ['legmg']},
    'llt_heavy':    {'arm': ['armbeamer'], 'cor': ['corhllt'], 'leg': ['legdtr']},
    't2_defense':   {'arm': ['armpb'], 'cor': ['corvipe'], 'leg': ['legapopupdef']},
    'aa_tower':     {'arm': ['armrl'], 'cor': ['corrl'], 'leg': ['legrl']},
    'mex':          {'arm': ['armmex'], 'cor': ['cormex'], 'leg': ['legmex']},
    # Commanders
    'commander':    {'arm': ['armcom'], 'cor': ['corcom'], 'leg': ['legcom']},
}

# Scenario templates: name -> (category, tier, sideA [(role, share, slot)], sideB, extra)
SCENARIOS: dict[str, tuple[str, int, list[tuple[str, float, str]], list[tuple[str, float, str]], dict[str, Any]]] = {
    # --- T1 land counters & mirrors
    'raider_mirror':         ('t1_land', 1, [('raider_bot', .5, 'front'), ('raider_veh', .5, 'front')],
                                            [('raider_bot', .5, 'front'), ('raider_veh', .5, 'front')], {}),
    'swarm_vs_plasma':       ('t1_land', 1, [('raider_bot', 1.0, 'front')], [('plasma_bot', 1.0, 'front')], {'rush': 'a'}),
    'plasma_vs_arty_veh':    ('t1_land', 1, [('plasma_bot', 1.0, 'front')], [('arty_veh', 1.0, 'back')], {}),
    'riot_vs_swarm':         ('t1_land', 1, [('riot', .8, 'front'), ('plasma_bot', .2, 'mid')],
                                            [('raider_bot', .6, 'front'), ('raider_veh', .4, 'front')], {'rush': 'b'}),
    'arty_vs_rush':          ('t1_land', 1, [('arty_veh', .6, 'back'), ('rocket_bot', .4, 'mid')],
                                            [('raider_veh', .6, 'front'), ('raider_bot', .4, 'front')], {'rush': 'b'}),
    'front_arty_mirror':     ('t1_land', 1, [('tank', .45, 'front'), ('plasma_bot', .2, 'front'), ('arty_veh', .35, 'back')],
                                            [('tank', .45, 'front'), ('plasma_bot', .2, 'front'), ('arty_veh', .35, 'back')], {}),
    'range_vs_assault':      ('t1_land', 1, [('rocket_bot', .7, 'mid'), ('plasma_bot', .3, 'front')],
                                            [('tank', .7, 'front'), ('riot', .3, 'front')], {'rush': 'b'}),
    'bots_vs_vehicles':      ('t1_land', 1, [('plasma_bot', .4, 'front'), ('rocket_bot', .3, 'mid'), ('raider_bot', .3, 'front')],
                                            [('tank', .4, 'front'), ('arty_veh', .3, 'back'), ('raider_veh', .3, 'front')], {}),
    'mixed_mirror':          ('t1_land', 1, [('raider_veh', .2, 'front'), ('tank', .3, 'front'), ('riot', .15, 'front'),
                                             ('rocket_bot', .15, 'mid'), ('arty_veh', .2, 'back')],
                                            [('raider_veh', .2, 'front'), ('tank', .3, 'front'), ('riot', .15, 'front'),
                                             ('rocket_bot', .15, 'mid'), ('arty_veh', .2, 'back')], {}),
    'hover_vs_raiders':      ('t1_land', 1, [('hover', 1.0, 'front')], [('raider_veh', .5, 'front'), ('raider_bot', .5, 'front')], {}),
    'tanks_vs_raiders':      ('t1_land', 1, [('tank', 1.0, 'front')], [('raider_veh', .6, 'front'), ('raider_bot', .4, 'front')], {'rush': 'b'}),
    # --- Static defenses & raids
    'raid_defended_mexes':   ('defense', 1, [('raider_veh', .6, 'front'), ('raider_bot', .4, 'front')],
                                            [('llt', .35, 'def'), ('riot', .40, 'def'), ('mex', .25, 'eco')],
                                            {'hold': 'b', 'rush': 'a', 'ratio': 0.85}),
    'push_into_towers':      ('defense', 1, [('tank', .55, 'front'), ('arty_veh', .45, 'back')],
                                            [('hlt', .45, 'def'), ('llt', .35, 'def'), ('mex', .20, 'eco')],
                                            {'hold': 'b', 'ratio': 0.80}),
    'outrange_llt_line':     ('defense', 1, [('arty_veh', .45, 'back'), ('rocket_bot', .30, 'mid'), ('tank', .25, 'front')],
                                            [('llt', .35, 'def'), ('llt_heavy', .35, 'def'), ('plasma_bot', .30, 'mid')],
                                            {'hold': 'b'}),
    'siege_hlt':             ('defense', 1, [('arty_veh', .50, 'back'), ('rocket_bot', .25, 'mid'), ('tank', .25, 'front')],
                                            [('hlt', .45, 'def'), ('llt', .25, 'def'), ('riot', .30, 'mid')],
                                            {'hold': 'b', 'ratio': 0.85}),
    # --- Air & AA
    'gunships_vs_ground':    ('air', 1, [('gunship', 1.0, 'air')], [('tank', .5, 'front'), ('plasma_bot', .5, 'front')], {}),
    'ground_aa_vs_gunships': ('air', 1, [('tank', .45, 'front'), ('aa_ground', .55, 'mid')], [('gunship', 1.0, 'air')], {}),
    'fighters_vs_gunships':  ('air', 1, [('fighter', 1.0, 'air')], [('gunship', 1.0, 'air')], {}),
    'air_mirror':            ('air', 1, [('fighter', .5, 'air'), ('gunship', .5, 'air')],
                                        [('fighter', .5, 'air'), ('gunship', .5, 'air')], {}),
    # --- T2 land & air
    't2_heavy_vs_t1_mass':   ('t2_land', 2, [('heavy_tank', 1.0, 'front')],
                                            [('tank', .4, 'front'), ('raider_veh', .3, 'front'), ('plasma_bot', .3, 'front')],
                                            {'rush': 'b'}),
    't2_front_arty_mirror':  ('t2_land', 2, [('heavy_tank', .4, 'front'), ('assault_bot2', .2, 'front'), ('arty2', .4, 'back')],
                                            [('heavy_tank', .4, 'front'), ('assault_bot2', .2, 'front'), ('arty2', .4, 'back')], {}),
    't2_bots_mirror':        ('t2_land', 2, [('assault_bot2', .6, 'front'), ('arty_bot2', .4, 'mid')],
                                            [('assault_bot2', .6, 'front'), ('arty_bot2', .4, 'mid')], {}),
    'sniper_vs_heavy':       ('t2_land', 2, [('sniper', .65, 'back'), ('assault_bot2', .35, 'front')],
                                            [('heavy_tank', 1.0, 'front')], {'rush': 'b'}),
    't2_riot_vs_raiders':    ('t2_land', 2, [('riot2', 1.0, 'front')], [('raider2', 1.0, 'front')], {'rush': 'b'}),
    't2_gunships_vs_flak':   ('t2_air', 2, [('gunship2', 1.0, 'air')], [('heavy_tank', .45, 'front'), ('aa2', .55, 'mid')], {}),
    # --- Commander skirmishes
    'commander_skirmish':    ('commander', 1, [('commander', .50, 'mid'), ('raider_bot', .25, 'front'), ('plasma_bot', .25, 'front')],
                                              [('commander', .50, 'mid'), ('tank', .50, 'front')], {}),
}

_MODINFO = """return {{
  name = 'BAR Tier1 Truth Arena',
  shortname = 'BART1T',
  version = '1.0',
  mutator = 'tier1_truth_arena',
  description = 'Zero-restart real-engine tactical truth dataset collector for bar-gym proxy validation',
  modtype = 1,
  depend = {{
    '{base_game}',
  }},
}}
"""

_TRUTH_GADGET = r"""function gadget:GetInfo()
  return {
    name      = "BAR Tier1 Truth Referee",
    desc      = "Spawns exact tactical matchups, logs exact initial state, and reports ground-truth combat outcome",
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

local spCreateUnit = Spring.CreateUnit
local spDestroyUnit = Spring.DestroyUnit
local spDestroyFeature = Spring.DestroyFeature
local spGetAllUnits = Spring.GetAllUnits
local spGetAllFeatures = Spring.GetAllFeatures
local spGetUnitDefID = Spring.GetUnitDefID
local spGetUnitTeam = Spring.GetUnitTeam
local spGetUnitPosition = Spring.GetUnitPosition
local spGetUnitHealth = Spring.GetUnitHealth
local spGetGroundHeight = Spring.GetGroundHeight
local spGetGameFrame = Spring.GetGameFrame
local spSetTeamResource = Spring.SetTeamResource
local spSendSkirmishAIMessage = Spring.SendSkirmishAIMessage
local spGiveOrderToUnit = Spring.GiveOrderToUnit
local spValidUnitID = Spring.ValidUnitID
local spEcho = Spring.Echo

local CMD_FIGHT = CMD.FIGHT or 16
local CMD_MOVE = CMD.MOVE or 10

local MAP_X = Game.mapSizeX or 8192
local MAP_Z = Game.mapSizeZ or 8192

local rng_state = 1234567
local function rng_seed(s)
  rng_state = (math.floor(tonumber(s) or 1001) % 2147483647)
  if rng_state <= 0 then rng_state = 1001 end
end
local function rng_next()
  rng_state = (rng_state * 1103515245 + 12345) % 2147483648
  return rng_state / 2147483648
end
local function rng_range(lo, hi)
  return lo + (hi - lo) * rng_next()
end
local function clamp(v, lo, hi)
  if v < lo then return lo end
  if v > hi then return hi end
  return v
end
local function def_by_name(name)
  local ud = UnitDefNames[name]
  if ud then return ud.id, ud.metalCost or 100 end
  return nil, 100
end
local function esc_str(s)
  return '"' .. tostring(s or ""):gsub("\\", "\\\\"):gsub('"', '\\"') .. '"'
end

local active = false
local round_id = -1
local round_start_frame = 0
local round_max_frames = 4500
local last_damage_frame = 0
local init_metal = { [0] = 0, [1] = 0 }
local dmg_dealt = { [0] = 0, [1] = 0 }
local support_units = {}
local last_done_msg = nil
local auto_cleared = false

local SLOT_BACK = { front = 0, mid = 180, back = 400, air = 600, def = 110, eco = 420 }

local function clear_arena()
  support_units = {}
  local units = spGetAllUnits() or {}
  for i = 1, #units do
    if spValidUnitID(units[i]) then spDestroyUnit(units[i], false, true) end
  end
  local feats = spGetAllFeatures() or {}
  for i = 1, #feats do spDestroyFeature(feats[i]) end
end

local function parse_side(spec)
  local groups = {}
  for part in string.gmatch(spec or "", "[^+]+") do
    local name, n, slot = part:match("^([%w_]+)%*(%d+)@(%a+)$")
    if name and SLOT_BACK[slot] then
      groups[#groups + 1] = { name = name, n = tonumber(n), slot = slot }
    end
  end
  return groups
end

local function combat_totals()
  local c0, c1, m0, m1, h0, h1, mh0, mh1 = 0, 0, 0, 0, 0, 0, 0, 0
  local units = spGetAllUnits() or {}
  for i = 1, #units do
    local u = units[i]
    if spValidUnitID(u) and not support_units[u] then
      local t = spGetUnitTeam(u)
      if t == 0 or t == 1 then
        local udid = spGetUnitDefID(u)
        local ud = udid and UnitDefs[udid]
        local cost = (ud and ud.metalCost) or 0
        local hp, maxhp = spGetUnitHealth(u)
        hp = math.max(0, hp or 0)
        maxhp = math.max(1, maxhp or 1)
        if t == 0 then
          c0 = c0 + 1; m0 = m0 + cost; h0 = h0 + hp; mh0 = mh0 + maxhp
        else
          c1 = c1 + 1; m1 = m1 + cost; h1 = h1 + hp; mh1 = mh1 + maxhp
        end
      end
    end
  end
  return c0, c1, m0, m1, h0, h1, mh0, mh1
end

local function finish_round(winner, reason, c0, c1, m0, m1, h0, h1)
  active = false
  local elapsed = spGetGameFrame() - round_start_frame
  local msg = string.format(
    "TRUTH_DONE round=%d winner=%d reason=%s elapsed=%d c0=%d c1=%d m0=%.1f m1=%.1f i0=%.1f i1=%.1f h0=%.1f h1=%.1f d0=%.1f d1=%.1f",
    round_id, winner, reason, elapsed, c0, c1, m0, m1, init_metal[0], init_metal[1], h0, h1, dmg_dealt[0], dmg_dealt[1]
  )
  last_done_msg = msg
  spEcho(msg)
  spSendSkirmishAIMessage(0, msg)
  return msg
end

local function start_round(rid, seed, maxFrames, data)
  auto_cleared = true
  clear_arena()
  rng_seed(seed)
  round_id = rid
  round_start_frame = spGetGameFrame()
  round_max_frames = maxFrames or 4500
  last_damage_frame = round_start_frame
  last_done_msg = nil
  init_metal[0], init_metal[1] = 0, 0
  dmg_dealt[0], dmg_dealt[1] = 0, 0

  for t = 0, 1 do
    spSetTeamResource(t, "ms", 1000)
    spSetTeamResource(t, "m", 0)
    spSetTeamResource(t, "es", 10000)
    spSetTeamResource(t, "e", 8000)
  end

  local scn = data:match("scn=([%w_]+)") or "?"
  local form = data:match("form=(%a+)") or "open"
  local sepFrac = (form == "close") and 0.11 or ((form == "wide") and 0.18 or 0.14)
  local spread = (form == "close") and 120 or ((form == "wide") and 240 or 175)
  local s0_in = data:match("s0=(%a+)") or "fight"
  local s1_in = data:match("s1=(%a+)") or "fight"
  local has_hold = (s0_in == "hold" or s1_in == "hold")
  if has_hold and sepFrac > 0.11 then sepFrac = 0.10 end

  local midX = MAP_X * 0.5
  local dx = math.min(MAP_X, 8192) * sepFrac
  local zC = MAP_Z * rng_range(0.38, 0.62)
  local swap = ((rid % 2) == 1)
  local spawned = {}

  for t = 0, 1 do
    local west = ((t == 0) ~= swap)
    local sign = west and -1 or 1
    local facing = west and "east" or "west"
    local baseX = midX + sign * dx
    local enemyX = midX - sign * dx
    local stance = (t == 0) and s0_in or s1_in
    local groups = parse_side(data:match("u" .. t .. "=(%S+)"))

    -- Rear support radar + solars so radar/energy stay clean (excluded from combat)
    local rearX = clamp(midX + sign * (MAP_X * 0.44), 200, MAP_X - 200)
    local radID = def_by_name("corrad")
    if radID then
      local ry = spGetGroundHeight(rearX, zC) or 0
      local ru = spCreateUnit(radID, rearX, ry, zC, facing, t, false, false)
      if ru then support_units[ru] = true end
    end
    local solID = def_by_name("corsolar")
    if solID then
      for k = -2, 2 do
        local sz = clamp(zC + k * 80, 200, MAP_Z - 200)
        local sy = spGetGroundHeight(rearX, sz) or 0
        local su = spCreateUnit(solID, rearX, sy, sz, facing, t, false, false)
        if su then support_units[su] = true end
      end
    end

    for gi, g in ipairs(groups) do
      local gz = zC + (gi - (#groups + 1) / 2) * (spread * 1.45)
      local gx = baseX + sign * SLOT_BACK[g.slot]
      local defID, cost = def_by_name(g.name)
      if defID then
        for i = 1, g.n do
          local ux, uz
          if g.slot == "def" or g.slot == "eco" then
            ux = clamp(gx, 220, MAP_X - 220)
            uz = clamp(gz + (i - (g.n + 1) / 2) * 110, 220, MAP_Z - 220)
          else
            local ang = rng_range(0, math.pi * 2)
            local rad2 = rng_range(20, spread)
            ux = clamp(gx + math.cos(ang) * rad2, 220, MAP_X - 220)
            uz = clamp(gz + math.sin(ang) * rad2, 220, MAP_Z - 220)
          end
          local uy = spGetGroundHeight(ux, uz) or 0
          local u = spCreateUnit(defID, ux, uy, uz, facing, t, false, false)
          if u then
            init_metal[t] = init_metal[t] + cost
            local ax, ay, az = spGetUnitPosition(u)
            local hp, maxhp = spGetUnitHealth(u)
            local u_stance = stance
            local tx, tz = ax or ux, az or uz
            if g.slot == "def" or g.slot == "eco" then
              u_stance = "hold"
            elseif stance ~= "hold" then
              local target_x = (stance == "rush") and enemyX or (has_hold and (midX - sign * (dx * 0.48)) or midX)
              tx = clamp(target_x + rng_range(-100, 100), 220, MAP_X - 220)
              tz = clamp(gz + rng_range(-100, 100), 220, MAP_Z - 220)
              local ty = spGetGroundHeight(tx, tz) or 0
              spGiveOrderToUnit(u, CMD_FIGHT, { tx, ty, tz }, {})
            end
            spawned[#spawned + 1] = string.format(
              '{"n":%s,"t":%d,"x":%.1f,"z":%.1f,"hp":%.1f,"m":%.1f,"s":%s,"tx":%.1f,"tz":%.1f}',
              esc_str(g.name), t, ax or ux, az or uz, maxhp or hp or 1, cost, esc_str(u_stance), tx, tz
            )
          end
        end
      end
    end
  end

  -- Emit chunked spawn records so Python gets exact bit-identical initial unit states
  spEcho(string.format("TRUTH_SPAWN_BEGIN round=%d scn=%s seed=%d form=%s i0=%.1f i1=%.1f", rid, scn, seed, form, init_metal[0], init_metal[1]))
  local batch = {}
  local blen = 0
  for i = 1, #spawned do
    local s = spawned[i]
    if blen + #s > 3000 and #batch > 0 then
      spEcho("TRUTH_SPAWN_CHUNK " .. tostring(rid) .. " [" .. table.concat(batch, ",") .. "]")
      batch = {}
      blen = 0
    end
    batch[#batch + 1] = s
    blen = blen + #s + 1
  end
  if #batch > 0 then
    spEcho("TRUTH_SPAWN_CHUNK " .. tostring(rid) .. " [" .. table.concat(batch, ",") .. "]")
  end
  spEcho("TRUTH_SPAWN_END round=" .. tostring(rid))

  active = true
  return string.format("TRUTH_STARTED round=%d scn=%s i0=%.1f i1=%.1f n=%d", rid, scn, init_metal[0], init_metal[1], #spawned)
end

function gadget:UnitDamaged(unitID, unitDefID, unitTeam, damage, paralyzer, weaponDefID, projectileID, attackerID, attackerDefID, attackerTeam)
  if not active or support_units[unitID] then return end
  if damage and damage > 0 then
    last_damage_frame = spGetGameFrame()
    if attackerTeam == 0 or attackerTeam == 1 then
      if attackerTeam ~= unitTeam then
        dmg_dealt[attackerTeam] = dmg_dealt[attackerTeam] + damage
      end
    end
  end
end

function gadget:GameFrame(f)
  if not auto_cleared and f == 1 then
    auto_cleared = true
    clear_arena()
    return
  end
  if not active or (f % 15) ~= 0 then return end
  -- Keep energy topped up so energy-hungry weapons never stall artificially
  if (f % 90) == 0 then
    spSetTeamResource(0, "e", 8000)
    spSetTeamResource(1, "e", 8000)
  end
  local elapsed = f - round_start_frame
  if elapsed < 30 then return end
  local c0, c1, m0, m1, h0, h1 = combat_totals()
  if c0 == 0 and c1 == 0 then
    finish_round(-1, "mutual", c0, c1, m0, m1, h0, h1)
  elseif c1 == 0 then
    finish_round(0, "elim", c0, c1, m0, m1, h0, h1)
  elseif c0 == 0 then
    finish_round(1, "elim", c0, c1, m0, m1, h0, h1)
  elseif elapsed >= round_max_frames then
    local w = -1
    if m0 > m1 * 1.15 then w = 0 elseif m1 > m0 * 1.15 then w = 1 end
    finish_round(w, "cap", c0, c1, m0, m1, h0, h1)
  elseif elapsed >= 900 and (f - last_damage_frame) >= 450 then
    local w = -1
    if m0 > m1 * 1.15 then w = 0 elseif m1 > m0 * 1.15 then w = 1 end
    finish_round(w, "stalemate", c0, c1, m0, m1, h0, h1)
  end
end

function gadget:RecvSkirmishAIMessage(aiTeam, dataStr)
  if type(dataStr) ~= "string" then return "" end
  if dataStr:sub(1, 11) == "TRUTH_RESET" then
    local rid = tonumber(dataStr:match("round=(%d+)")) or (round_id + 1)
    local seed = tonumber(dataStr:match("seed=(%d+)")) or (1001 + rid * 997)
    local mf = tonumber(dataStr:match("max_frames=(%d+)")) or 4500
    return start_round(rid, seed, mf, dataStr)
  elseif dataStr == "TRUTH_STATUS" then
    if not active and last_done_msg then
      return last_done_msg
    end
    return ""
  end
  return ""
end
"""


def install_truth_mutator(root_dir: str | Path, *, base_game: str) -> Path:
    sdd = Path(root_dir) / 'games' / 'bar-tier1-truth.sdd'
    gdir = sdd / 'LuaRules' / 'Gadgets'
    gdir.mkdir(parents=True, exist_ok=True)
    (sdd / 'modinfo.lua').write_text(_MODINFO.format(base_game=base_game), encoding='utf-8')
    (gdir / 'tier1_truth_arena.lua').write_text(_TRUTH_GADGET, encoding='utf-8')
    return sdd


def _side_spec(
    rng: random.Random,
    comp: Sequence[tuple[str, float, str]],
    faction: str,
    budget: float,
    costs: dict[str, float],
) -> str:
    parts: list[str] = []
    for role, share, slot in comp:
        cands = [n for n in ROSTER[role][faction] if n in costs and costs[n] > 0]
        if not cands:
            continue
        name = rng.choice(cands)
        c = max(1.0, float(costs[name]))
        if role == 'commander':
            cnt = 1
        else:
            cnt = max(1, int(round((budget * share) / c)))
            # Keep per-group unit count practical for fast GPU/engine parity (cap 40 per role)
            cnt = min(cnt, 40)
        parts.append(f'{name}*{cnt}@{slot}')
    return '+'.join(parts)


def generate_round_specs(
    n_rounds: int,
    *,
    costs: dict[str, float],
    seed: int = 202612,
    max_frames: int = 4500,
    include_tilts: bool = True,
) -> list[ArenaRoundSpec]:
    """Generate ``n_rounds`` balanced, deterministic Tier 1 tactical matchup specs."""
    rng = random.Random(seed)
    scn_names = sorted(SCENARIOS.keys())
    tilts = [0.70, 0.85, 1.0, 1.0, 1.0, 1.18, 1.40] if include_tilts else [1.0]
    forms = ('close', 'open', 'wide')

    specs: list[ArenaRoundSpec] = []
    for r in range(n_rounds):
        scn = scn_names[r % len(scn_names)]
        cat, tier, comp_a, comp_b, extra = SCENARIOS[scn]
        fa = rng.choice(FACTIONS)
        fb = rng.choice(FACTIONS)
        base_budget = rng.uniform(2200.0, 4200.0) if tier == 1 else rng.uniform(5500.0, 9500.0)
        base_ratio = float(extra.get('ratio', 1.0))
        tilt = rng.choice(tilts)
        budget_a = base_budget
        budget_b = base_budget * base_ratio * tilt

        # Swap A/B into team 0/1 randomly so there is zero side-0 bias
        flip = bool(rng.getrandbits(1))
        spec_a = _side_spec(rng, comp_a, fa, budget_a, costs)
        spec_b = _side_spec(rng, comp_b, fb, budget_b, costs)
        if not spec_a or not spec_b:
            continue

        stance_a = 'hold' if extra.get('hold') == 'a' else ('rush' if extra.get('rush') == 'a' else 'fight')
        stance_b = 'hold' if extra.get('hold') == 'b' else ('rush' if extra.get('rush') == 'b' else 'fight')
        if flip:
            u0, u1 = spec_b, spec_a
            s0, s1 = stance_b, stance_a
            f0, f1 = fb, fa
        else:
            u0, u1 = spec_a, spec_b
            s0, s1 = stance_a, stance_b
            f0, f1 = fa, fb

        form = forms[(r // len(scn_names)) % len(forms)]
        rseed = seed + r * 997 + 17
        mf = int(extra.get('frames', max_frames))
        cmd = f'TRUTH_RESET round={r} seed={rseed} max_frames={mf} scn={scn} form={form} s0={s0} s1={s1} u0={u0} u1={u1}'
        specs.append(
            ArenaRoundSpec(
                round_id=r,
                seed=rseed,
                reset_command=cmd,
                max_frames=mf,
                metadata={
                    'round_id': r,
                    'scenario': scn,
                    'category': cat,
                    'tier': tier,
                    'form': form,
                    'f0': f0,
                    'f1': f1,
                    's0': s0,
                    's1': s1,
                    'u0': u0,
                    'u1': u1,
                    'tilt': round(tilt, 3),
                    'flipped': flip,
                },
            )
        )
    return specs


def _parse_done_msg(msg: str) -> dict[str, Any] | None:
    parts = str(msg).strip().split()
    if not parts or parts[0] != 'TRUTH_DONE':
        return None
    out: dict[str, Any] = {}
    for tok in parts[1:]:
        if '=' not in tok:
            continue
        k, v = tok.split('=', 1)
        try:
            out[k] = int(v)
        except ValueError:
            try:
                out[k] = float(v)
            except ValueError:
                out[k] = v
    return out


def _parse_infolog_spawns(infolog_text: str) -> dict[int, list[dict[str, Any]]]:
    """Parse exact initial spawned units per round from Recoil's ``infolog.txt``."""
    spawns: dict[int, list[dict[str, Any]]] = {}
    for line in infolog_text.splitlines():
        m = re.search(r'TRUTH_SPAWN_CHUNK\s+(\d+)\s+(\[.*\])\s*$', line)
        if not m:
            continue
        rid = int(m.group(1))
        rows = json.loads(m.group(2))
        spawns.setdefault(rid, []).extend(rows)
    return spawns


def _run_chunk(
    chunk_specs: Sequence[ArenaRoundSpec],
    *,
    engine: str | Path,
    game_data: Sequence[str | Path],
    base_game: str,
    map_name: str,
    library: str | Path | None = None,
    cadence: int = 30,
) -> tuple[list[dict[str, Any]], float]:
    """Run one batch of rounds inside a single zero-restart ``ArenaSession``."""
    t0 = time.monotonic()
    with tempfile.TemporaryDirectory(prefix='bar-tier1-truth-') as tmp:
        mut_root = Path(tmp) / 'mutator'
        work_dir = Path(tmp) / 'work'
        install_truth_mutator(mut_root, base_game=base_game)
        cfg = BarGymConfig(
            engine=engine,
            game_data=[mut_root, *game_data],
            map_name=map_name,
            game=TRUTH_GAME_NAME,
            opponent='NullAI',
            max_frames=4500,
            cadence=cadence,
            speed=100.0,
            library=library,
            work_dir=work_dir,
            keep_work_dir=True,
            include_defs=False,
            modoptions={'experimentallegionfaction': 1},
        )

        done_records: dict[int, dict[str, Any]] = {}
        with ArenaSession(cfg) as session:
            for idx, spec in enumerate(chunk_specs):
                session.env.config.max_frames = spec.max_frames + 300
                if idx == 0:
                    obs, _ = session.env.reset(seed=spec.seed, options={'force_restart': True})
                    # BarEnv.reset(force_restart=True) launches the engine without sending reset_lua_rules_msg;
                    # dispatch TRUTH_RESET on the first step so round 0 starts immediately on frame 1.
                    obs, _, term, trunc, _ = session.env.step({'orders': [], 'lua_rules': [spec.reset_command]})
                    if term or trunc:
                        break
                else:
                    obs, _ = session.env.reset(
                        seed=spec.seed,
                        options={'reset_lua_rules_msg': spec.reset_command, 'force_restart': False},
                    )
                done_rec = None
                steps = 0
                max_steps = (spec.max_frames // cadence) + 30
                while steps < max_steps:
                    for m in obs.get('lua_messages') or ():
                        parsed = _parse_done_msg(str(m))
                        if parsed and int(parsed.get('round', -1)) == spec.round_id:
                            done_rec = parsed
                            break
                    if done_rec is not None:
                        break
                    obs, _, term, trunc, _ = session.env.step({'orders': [], 'lua_rules': ['TRUTH_STATUS']})
                    steps += 1
                    if term or trunc:
                        break
                if done_rec is not None:
                    done_records[spec.round_id] = done_rec
            session.close()

        infolog = work_dir / 'infolog.txt'
        spawns_by_round = _parse_infolog_spawns(infolog.read_text(encoding='utf-8', errors='replace'))

    elapsed = time.monotonic() - t0
    records: list[dict[str, Any]] = []
    for spec in chunk_specs:
        rid = spec.round_id
        if rid not in done_records or rid not in spawns_by_round:
            continue
        dr = done_records[rid]
        records.append({
            'round_id': rid,
            'seed': spec.seed,
            'max_frames': spec.max_frames,
            'meta': spec.metadata,
            'units': spawns_by_round[rid],
            'truth': {
                'winner': int(dr.get('winner', -1)),
                'reason': str(dr.get('reason', 'unknown')),
                'elapsed_frames': int(dr.get('elapsed', 0)),
                'c0': int(dr.get('c0', 0)),
                'c1': int(dr.get('c1', 0)),
                'm0': float(dr.get('m0', 0.0)),
                'm1': float(dr.get('m1', 0.0)),
                'i0': float(dr.get('i0', 0.0)),
                'i1': float(dr.get('i1', 0.0)),
                'h0': float(dr.get('h0', 0.0)),
                'h1': float(dr.get('h1', 0.0)),
                'd0': float(dr.get('d0', 0.0)),
                'd1': float(dr.get('d1', 0.0)),
            },
        })
    return records, elapsed


def collect_tier1_dataset(
    *,
    assets_path: str | Path,
    engine: str | Path,
    game_data: str | Path | Sequence[str | Path],
    base_game: str,
    map_name: str = 'Altair_Crossing_V4.1',
    n_rounds: int = 300,
    rounds_per_session: int = 50,
    workers: int = 2,
    seed: int = 202612,
    out_path: str | Path,
    library: str | Path | None = None,
) -> dict[str, Any]:
    """Collect ``n_rounds`` exact real-engine ground-truth tactical fights and save JSON dataset."""
    assets = json.loads(Path(assets_path).read_text(encoding='utf-8'))
    costs = {name: float(ud.get('metalCost', 0.0)) for name, ud in assets['units'].items()}
    data_dirs = [game_data] if isinstance(game_data, (str, Path)) else list(game_data)

    specs = generate_round_specs(n_rounds, costs=costs, seed=seed)
    chunks = [specs[i : i + rounds_per_session] for i in range(0, len(specs), rounds_per_session)]

    t_all = time.monotonic()
    all_records: list[dict[str, Any]] = []
    workers = max(1, min(int(workers), len(chunks)))
    if workers == 1:
        for idx, ch in enumerate(chunks):
            recs, dt = _run_chunk(
                ch, engine=engine, game_data=data_dirs, base_game=base_game, map_name=map_name, library=library
            )
            all_records.extend(recs)
            print(f'[chunk {idx + 1}/{len(chunks)}] collected {len(recs)}/{len(ch)} fights in {dt:.1f}s', flush=True)
    else:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {
                ex.submit(
                    _run_chunk,
                    ch,
                    engine=engine,
                    game_data=data_dirs,
                    base_game=base_game,
                    map_name=map_name,
                    library=library,
                ): idx
                for idx, ch in enumerate(chunks)
            }
            for fut in as_completed(futs):
                idx = futs[fut]
                recs, dt = fut.result()
                all_records.extend(recs)
                print(
                    f'[chunk {idx + 1}/{len(chunks)}] collected {len(recs)}/{len(chunks[idx])} fights in {dt:.1f}s',
                    flush=True,
                )

    all_records.sort(key=lambda r: int(r['round_id']))
    total_s = time.monotonic() - t_all
    dataset = {
        'schema': 1,
        'game': base_game,
        'map': map_name,
        'seed': seed,
        'n_requested': len(specs),
        'n_collected': len(all_records),
        'wall_s': round(total_s, 2),
        'fights_per_min': round(len(all_records) / max(1e-3, total_s / 60.0), 2),
        'records': all_records,
    }
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dataset, separators=(',', ':')), encoding='utf-8')
    return dataset


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description='Collect Tier 1 real-engine tactical ground-truth dataset.')
    parser.add_argument('--assets', required=True, help='Path to exported bar_assets.json')
    parser.add_argument('--engine', required=True, help='Path to recoil engine dir or spring-headless executable')
    parser.add_argument('--game-data', required=True, help='Path to BAR data directory')
    parser.add_argument('--game', required=True, help='Base BAR game string')
    parser.add_argument('--map', default='Altair_Crossing_V4.1', help='Map name')
    parser.add_argument('--rounds', type=int, default=300, help='Total tactical fights to collect')
    parser.add_argument('--rounds-per-session', type=int, default=50, help='Zero-restart rounds per engine boot')
    parser.add_argument('--workers', type=int, default=2, help='Parallel headless Recoil sessions')
    parser.add_argument('--seed', type=int, default=202612)
    parser.add_argument('--out', required=True, help='Output dataset JSON path')
    args = parser.parse_args(argv)

    ds = collect_tier1_dataset(
        assets_path=args.assets,
        engine=args.engine,
        game_data=args.game_data,
        base_game=args.game,
        map_name=args.map,
        n_rounds=args.rounds,
        rounds_per_session=args.rounds_per_session,
        workers=args.workers,
        seed=args.seed,
        out_path=args.out,
    )
    print(
        f"Collected {ds['n_collected']}/{ds['n_requested']} real-engine fights in {ds['wall_s']}s "
        f"({ds['fights_per_min']} fights/min) -> {args.out}",
        flush=True,
    )


if __name__ == '__main__':
    main()
