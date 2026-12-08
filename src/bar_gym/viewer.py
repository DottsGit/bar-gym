"""Zero-dependency live web tactical visualizer for active ``bar-gym`` headless simulations.

Usage::

    from bar_gym import BarEnv, BarGymConfig, LiveViewer

    with LiveViewer(port=8788, target_speed=2.0) as viewer, BarEnv(cfg) as env:
        print("Watch live at:", viewer.url)
        obs, info = env.reset()
        viewer.set_map(info["map_info"])
        done = False
        while not done:
            action = policy(obs)
            viewer.push(obs, actions=action, info=info)
            obs, reward, term, trunc, info = env.step(action)
            done = term or trunc
"""
from __future__ import annotations

import json
import math
import threading
import time
from collections import deque
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import unquote

from bar_gym.icons import BarIconArchive


def _classify_unit_def(d: dict[str, Any]) -> str:
    name = str(d.get('name', ''))
    if 'com' in name[3:] and not d.get('isBuilding'):
        return 'commander'
    if d.get('isFactory'):
        return 'factory'
    if 'mex' in name or 'moho' in name or float(d.get('extractsMetal') or 0) > 0:
        return 'extractor'
    if d.get('isBuilding'):
        if d.get('weapons'):
            return 'defense'
        if any(p in name[3:] for p in ('win', 'sol', 'fus', 'geo', 'tide')):
            return 'energy'
        return 'building'
    if d.get('buildOptions') or d.get('isBuilder'):
        return 'builder'
    return 'army'


def _cluster_metal_spots(metal_cells: list[list[float]]) -> list[list[float]]:
    """Lightweight BFS clustering of 16x16 metal cells into [world_x, world_z, richness] spots."""
    if not metal_cells:
        return []
    grid: dict[tuple[int, int], float] = {(int(c[0]), int(c[1])): float(c[2]) for c in metal_cells if len(c) >= 3 and c[2] > 0}
    visited: set[tuple[int, int]] = set()
    spots: list[list[float]] = []
    for cell in grid:
        if cell in visited:
            continue
        q = deque([cell])
        visited.add(cell)
        wx = wz = total = 0.0
        while q:
            cx, cz = q.popleft()
            val = grid[(cx, cz)]
            wx += (cx + 0.5) * 16.0 * val
            wz += (cz + 0.5) * 16.0 * val
            total += val
            for dx in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    nb = (cx + dx, cz + dz)
                    if nb in grid and nb not in visited:
                        visited.add(nb)
                        q.append(nb)
        if total > 0:
            spots.append([round(wx / total, 1), round(wz / total, 1), round(total, 1)])
    return spots


_HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>bar-gym Live Tactical Viewer</title>
<style>
  :root {
    --bg: #0b1018; --panel: #121a26; --border: #233044; --fg: #e5edf7;
    --muted: #8ea0b8; --accent: #38bdf8; --good: #22c55e; --warn: #f59e0b; --bad: #ef4444;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
         background: var(--bg); color: var(--fg); display: flex; flex-direction: column; height: 100vh; overflow: hidden; }
  header { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px;
           padding: 8px 14px; background: var(--panel); border-bottom: 1px solid var(--border); font-size: 13px; }
  .brand { font-weight: 700; letter-spacing: 0.03em; display: flex; align-items: center; gap: 8px; }
  .dot { width: 9px; height: 9px; border-radius: 50%; background: var(--good); box-shadow: 0 0 8px var(--good); }
  .dot.paused { background: var(--warn); box-shadow: 0 0 8px var(--warn); }
  .controls { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
  button, select { background: #1a2536; color: var(--fg); border: 1px solid var(--border);
                   border-radius: 6px; padding: 5px 10px; font-size: 12px; cursor: pointer; }
  button:hover { border-color: var(--accent); }
  button.active { background: #0c4a6e; border-color: var(--accent); }
  .metrics { display: flex; gap: 14px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px; }
  .m-val { color: var(--accent); font-weight: 600; }
  main { flex: 1; display: grid; grid-template-columns: 1fr 310px; min-height: 0; }
  @media (max-width: 900px) { main { grid-template-columns: 1fr; grid-template-rows: 1fr 240px; } }
  .canvas-wrap { position: relative; background: #070b11; overflow: hidden; display: flex; align-items: center; justify-content: center; }
  canvas#map { width: 100%; height: 100%; display: block; cursor: crosshair; }
  .overlay-legend { position: absolute; bottom: 10px; left: 10px; background: rgba(11,16,24,0.85);
                    border: 1px solid var(--border); border-radius: 6px; padding: 6px 10px; font-size: 11px;
                    display: flex; gap: 10px; flex-wrap: wrap; pointer-events: none; }
  .leg { display: flex; align-items: center; gap: 4px; }
  .sw { width: 9px; height: 9px; border-radius: 2px; display: inline-block; }
  aside { background: var(--panel); border-left: 1px solid var(--border); padding: 10px 12px;
          overflow-y: auto; display: flex; flex-direction: column; gap: 10px; font-size: 12px; }
  .card { background: #0e1520; border: 1px solid var(--border); border-radius: 8px; padding: 8px 10px; }
  .card h3 { margin: 0 0 6px 0; font-size: 11px; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); }
  .grid2 { display: grid; grid-template-columns: 1fr 1fr; gap: 6px; font-family: ui-monospace, monospace; font-size: 12px; }
  .bar-bg { height: 7px; background: #1e293b; border-radius: 4px; overflow: hidden; margin-top: 3px; }
  .bar-fg { height: 100%; transition: width 0.12s; }
  canvas.spark { width: 100%; height: 68px; display: block; }
  .orders { font-family: ui-monospace, monospace; font-size: 11px; max-height: 120px; overflow-y: auto; line-height: 1.45; color: #cbd5e1; }
  .inspect { font-family: ui-monospace, monospace; font-size: 11px; color: #cbd5e1; min-height: 48px; display: flex; gap: 8px; align-items: center; }
  .inspect img { width: 32px; height: 32px; flex-shrink: 0; image-rendering: auto; }
  .roster-grid { display: flex; flex-wrap: wrap; gap: 5px; max-height: 136px; overflow-y: auto; }
  .roster-chip { display: inline-flex; align-items: center; gap: 4px; background: #141f30; border: 1px solid var(--border);
                 border-radius: 5px; padding: 2px 6px; font-size: 11px; font-family: ui-monospace, monospace; }
  .roster-chip.foe { border-color: rgba(239, 68, 68, 0.45); background: rgba(127, 29, 29, 0.25); }
  .roster-chip img { width: 16px; height: 16px; }
  .roster-sub { font-size: 10px; color: var(--muted); margin: 4px 0 3px 0; text-transform: uppercase; letter-spacing: 0.05em; }
  input[type=range] { width: 76px; accent-color: var(--accent); vertical-align: middle; }
</style>
</head>
<body>
<header>
  <div class="brand"><span id="statusDot" class="dot"></span><span>bar-gym Live Tactical Viewer</span><span id="mapTitle" style="color:var(--muted);font-weight:400">Connecting...</span></div>
  <div class="metrics">
    <div>Clock <span id="clock" class="m-val">00:00</span></div>
    <div>Frame <span id="frame" class="m-val">0</span></div>
    <div>Sim <span id="simSpeed" class="m-val">0.0x</span></div>
    <div>Units <span id="unitCounts" class="m-val">0 / 0</span></div>
  </div>
  <div class="controls">
    <button id="btnPause">Pause</button>
    <button id="btnStep">Step +1</button>
    <label style="color:var(--muted);font-size:12px">Speed
      <select id="speedSel">
        <option value="0.5">0.5x</option>
        <option value="1">1x</option>
        <option value="2" selected>2x</option>
        <option value="4">4x</option>
        <option value="10">10x</option>
        <option value="0">Max (Uncapped)</option>
      </select>
    </label>
    <label style="color:var(--muted);font-size:12px">Icons
      <input id="iconScale" type="range" min="0.7" max="2.0" step="0.05" value="1.25" />
    </label>
    <button id="btnOrders" class="active">Orders</button>
    <button id="btnTerrain" class="active">Terrain</button>
  </div>
</header>
<main>
  <div class="canvas-wrap">
    <canvas id="map"></canvas>
    <div class="overlay-legend">
      <span class="leg"><span class="sw" style="background:#38bdf8"></span>Own (BAR Icons)</span>
      <span class="leg"><span class="sw" style="background:#4ade80"></span>Ally</span>
      <span class="leg"><span class="sw" style="background:#ef4444"></span>Enemy (LOS)</span>
      <span class="leg"><span class="sw" style="background:#f59e0b;border-radius:50%"></span>Radar Blip</span>
      <span class="leg" style="color:var(--muted)">Hover any unit for details</span>
    </div>
  </div>
  <aside>
    <div class="card">
      <h3>Economy</h3>
      <div class="grid2">
        <div>Metal <span id="mInc" style="color:#38bdf8">+0.0</span> / <span id="mUse" style="color:#94a3b8">-0.0</span></div>
        <div style="text-align:right" id="mStore">0 / 1000</div>
      </div>
      <div class="bar-bg"><div id="mBar" class="bar-fg" style="width:0%;background:#38bdf8"></div></div>
      <div class="grid2" style="margin-top:8px">
        <div>Energy <span id="eInc" style="color:#facc15">+0.0</span> / <span id="eUse" style="color:#94a3b8">-0.0</span></div>
        <div style="text-align:right" id="eStore">0 / 1000</div>
      </div>
      <div class="bar-bg"><div id="eBar" class="bar-fg" style="width:0%;background:#facc15"></div></div>
      <div class="grid2" style="margin-top:8px;color:var(--muted)">
        <div>Wind <span id="wind" style="color:var(--fg)">0</span></div>
        <div style="text-align:right">Dmg <span id="dmg" style="color:#22c55e">0</span> / <span id="rcv" style="color:#ef4444">0</span></div>
      </div>
    </div>
    <div class="card">
      <h3>Unit Roster</h3>
      <div class="roster-sub">Own Units</div>
      <div id="rosterOwn" class="roster-grid"></div>
      <div class="roster-sub" style="margin-top:6px">Enemy Visible</div>
      <div id="rosterFoe" class="roster-grid"></div>
    </div>
    <div class="card">
      <h3>Income &amp; Army Timeline</h3>
      <canvas id="spark" class="spark"></canvas>
    </div>
    <div class="card">
      <h3>Unit Inspector (Hover Map)</h3>
      <div id="inspect" class="inspect">Move cursor over any unit to inspect icon, name, HP, and command.</div>
    </div>
    <div class="card">
      <h3>Recent Orders</h3>
      <div id="orders" class="orders">Waiting for active simulation...</div>
    </div>
  </aside>
</main>
<script>
let mapData = null, state = null, showOrders = true, showTerrain = true;
let iconScale = 1.25;
let hoverWorld = null, terrainCanvas = null;
const canvas = document.getElementById('map');
const ctx = canvas.getContext('2d');
const spark = document.getElementById('spark');
const sctx = spark.getContext('2d');

const ROLE_COLORS = {
  commander: '#38bdf8', factory: '#60a5fa', extractor: '#22d3ee',
  energy: '#facc15', defense: '#a78bfa', builder: '#34d399',
  building: '#64748b', army: '#93c5fd'
};
const TEAM_COLORS = { 0: '#38bdf8', 1: '#4ade80', 2: '#ef4444', 3: '#f59e0b' };
const Z_ORDER = { building: 0, extractor: 1, energy: 1, defense: 2, army: 3, builder: 4, factory: 5, commander: 6 };

// Real BAR icon loader + GL_MODULATE RGB-multiply team tint cache
const rawIcons = new Map();
const tintedCache = new Map();
const tintedUrlCache = new Map();

function ensureRawIcon(iconPath) {
  if (!iconPath) return null;
  let rec = rawIcons.get(iconPath);
  if (rec) return rec.ready ? rec.img : null;
  const img = new Image();
  rec = { img, ready: false };
  rawIcons.set(iconPath, rec);
  img.onload = () => { rec.ready = true; draw(); if (state) updateRoster(state.units || []); };
  img.src = '/api/icon/' + encodeURIComponent(iconPath);
  return null;
}

function tintIconCanvas(img, hexColor) {
  const sz = 64;
  const off = document.createElement('canvas');
  off.width = sz; off.height = sz;
  const c = off.getContext('2d');
  c.drawImage(img, 0, 0, sz, sz);
  const id = c.getImageData(0, 0, sz, sz);
  const d = id.data;
  const tr = parseInt(hexColor.slice(1, 3), 16) / 255;
  const tg = parseInt(hexColor.slice(3, 5), 16) / 255;
  const tb = parseInt(hexColor.slice(5, 7), 16) / 255;
  // Exact GL_MODULATE multiply: preserves crisp dark BAR outlines + shades white interiors cleanly
  for (let i = 0; i < d.length; i += 4) {
    if (d[i + 3] === 0) continue;
    d[i]     = Math.round(d[i]     * tr);
    d[i + 1] = Math.round(d[i + 1] * tg);
    d[i + 2] = Math.round(d[i + 2] * tb);
  }
  c.putImageData(id, 0, 0);
  return off;
}

function getTintedIcon(iconPath, hexColor) {
  const img = ensureRawIcon(iconPath);
  if (!img) return null;
  const key = iconPath + '|' + hexColor;
  let off = tintedCache.get(key);
  if (!off) {
    off = tintIconCanvas(img, hexColor);
    tintedCache.set(key, off);
  }
  return off;
}

function getTintedDataUrl(iconPath, hexColor) {
  const key = iconPath + '|' + hexColor;
  let url = tintedUrlCache.get(key);
  if (url) return url;
  const off = getTintedIcon(iconPath, hexColor);
  if (!off) return '';
  url = off.toDataURL();
  tintedUrlCache.set(key, url);
  return url;
}

function unitIconPx(def) {
  // Scale BAR's native icontypes.lua relative sizes (0.53 for Tick .. 1.84 for Commander) into
  // glanceable screen pixels so every unit silhouette is immediately recognizable at a glance.
  const relSize = (def && def.icon_size) ? def.icon_size : 0.9;
  return Math.max(12, Math.min(44, (7.5 + 12.5 * relSize) * iconScale));
}

function buildTerrainCanvas(m) {
  if (!m || !m.elevation || !m.elevation.data) return null;
  const {w, h, min, max, data} = m.elevation;
  const off = document.createElement('canvas');
  off.width = w; off.height = h;
  const c = off.getContext('2d');
  const img = c.createImageData(w, h);
  const span = Math.max(1, max - min);
  for (let i = 0; i < data.length; i++) {
    const v = data[i];
    const t = Math.max(0, Math.min(1, (v - min) / span));
    let r, g, b;
    if (v < 0) { r = 12; g = 34 + t * 40; b = 62 + t * 55; }
    else { r = 18 + t * 42; g = 28 + t * 52; b = 36 + t * 38; }
    img.data[i*4] = r; img.data[i*4+1] = g; img.data[i*4+2] = b; img.data[i*4+3] = 255;
  }
  c.putImageData(img, 0, 0);
  return off;
}

function getTransform() {
  if (!mapData || !mapData.map_size) return {ox:0, oy:0, scale:1, w:1, h:1};
  const [mw, mh] = mapData.map_size;
  const pad = 16;
  const aw = canvas.width - pad * 2, ah = canvas.height - pad * 2;
  const scale = Math.min(aw / mw, ah / mh);
  const ox = (canvas.width - mw * scale) / 2;
  const oy = (canvas.height - mh * scale) / 2;
  return {ox, oy, scale, mw, mh};
}

function draw() {
  const rect = canvas.parentElement.getBoundingClientRect();
  if (canvas.width !== Math.floor(rect.width) || canvas.height !== Math.floor(rect.height)) {
    canvas.width = Math.max(200, Math.floor(rect.width));
    canvas.height = Math.max(200, Math.floor(rect.height));
  }
  ctx.fillStyle = '#070b11';
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  if (!mapData || !mapData.map_size) return;

  const {ox, oy, scale, mw, mh} = getTransform();
  const sx = x => ox + x * scale;
  const sy = z => oy + z * scale;

  ctx.save();
  ctx.fillStyle = '#111926';
  ctx.fillRect(ox, oy, mw * scale, mh * scale);
  if (showTerrain && terrainCanvas) {
    ctx.imageSmoothingEnabled = true;
    ctx.drawImage(terrainCanvas, ox, oy, mw * scale, mh * scale);
  }
  ctx.strokeStyle = '#2a3a52';
  ctx.lineWidth = 1.5;
  ctx.strokeRect(ox, oy, mw * scale, mh * scale);

  // Metal spots
  for (const sp of (mapData.spots || [])) {
    ctx.beginPath();
    ctx.arc(sx(sp[0]), sy(sp[1]), Math.max(2.5, 40 * scale), 0, Math.PI * 2);
    ctx.strokeStyle = 'rgba(34, 211, 238, 0.35)';
    ctx.lineWidth = 1;
    ctx.stroke();
  }

  if (state && state.units) {
    // Draw unit command target lines first
    if (showOrders) {
      ctx.lineWidth = 1;
      for (const u of state.units) {
        if (u.rel === 0 && u.cmd !== 0 && (u.p1 > 0 || u.p3 > 0)) {
          ctx.beginPath();
          ctx.moveTo(sx(u.x), sy(u.z));
          ctx.lineTo(sx(u.p1), sy(u.p3));
          ctx.strokeStyle = u.cmd < 0 ? 'rgba(52, 211, 153, 0.45)' :
                            (u.cmd === 16 || u.cmd === 20) ? 'rgba(248, 113, 113, 0.5)' : 'rgba(147, 197, 253, 0.32)';
          ctx.stroke();
        }
      }
      // Recent dispatched order flashes
      for (const a of (state.last_actions || [])) {
        if (a.point && a.point.length >= 2) {
          ctx.beginPath();
          ctx.arc(sx(a.point[0]), sy(a.point[1]), 8, 0, Math.PI * 2);
          ctx.strokeStyle = 'rgba(250, 204, 21, 0.85)';
          ctx.lineWidth = 1.5;
          ctx.stroke();
        }
      }
    }

    // Damage impact pulses
    for (const d of (state.damage || [])) {
      ctx.beginPath();
      ctx.arc(sx(d.x), sy(d.z), Math.min(18, 5 + Math.sqrt(d.damage || 10) * 0.4), 0, Math.PI * 2);
      ctx.fillStyle = 'rgba(239, 68, 68, 0.35)';
      ctx.fill();
      ctx.strokeStyle = '#ef4444';
      ctx.stroke();
    }

    // Units (z-ordered like BAR: eco/buildings -> army/builders -> factories -> commanders on top)
    let hovered = null, bestD2 = (26 / Math.max(scale, 1e-4)) ** 2;
    const defs = mapData.defs || {};
    const sorted = state.units.slice().sort((a, b) => {
      const ra = (defs[String(a.def)] || {}).role || 'army';
      const rb = (defs[String(b.def)] || {}).role || 'army';
      return (Z_ORDER[ra] || 3) - (Z_ORDER[rb] || 3);
    });
    for (const u of sorted) {
      const def = defs[String(u.def)] || {};
      const role = def.role || 'army';
      const x = sx(u.x), y = sy(u.z);
      if (hoverWorld) {
        const dx = u.x - hoverWorld[0], dz = u.z - hoverWorld[1];
        const d2 = dx*dx + dz*dz;
        if (d2 < bestD2) { bestD2 = d2; hovered = {u, def}; }
      }
      if (u.rel === 3) {
        ctx.beginPath(); ctx.arc(x, y, Math.max(3.5, 3.8 * iconScale), 0, Math.PI * 2);
        ctx.fillStyle = 'rgba(245, 158, 11, 0.9)'; ctx.fill();
        ctx.strokeStyle = '#0b1018'; ctx.lineWidth = 1; ctx.stroke();
        continue;
      }
      const teamCol = TEAM_COLORS[u.rel] || '#93c5fd';
      const sprite = def.icon ? getTintedIcon(def.icon, teamCol) : null;
      const underBuild = (u.build !== undefined && u.build < 0.99);
      let halfR = 6;
      if (sprite) {
        const px = unitIconPx(def);
        halfR = px * 0.5;
        ctx.save();
        if (underBuild) ctx.globalAlpha = 0.62;
        ctx.imageSmoothingEnabled = true;
        ctx.drawImage(sprite, x - halfR, y - halfR, px, px);
        ctx.restore();
        if (underBuild) {
          ctx.beginPath();
          ctx.arc(x, y, halfR + 1.5, -Math.PI / 2, -Math.PI / 2 + Math.PI * 2 * Math.max(0.05, u.build));
          ctx.strokeStyle = '#fde047'; ctx.lineWidth = 1.6; ctx.stroke();
        }
      } else {
        const col = u.rel === 2 ? '#ef4444' : u.rel === 1 ? '#4ade80' : (ROLE_COLORS[role] || '#93c5fd');
        const r = (role === 'commander' ? 7 : role === 'factory' ? 6.5 : 4) * iconScale;
        halfR = r;
        ctx.fillStyle = col;
        ctx.beginPath(); ctx.arc(x, y, r, 0, Math.PI * 2); ctx.fill();
        ctx.strokeStyle = '#0b1018'; ctx.lineWidth = 1; ctx.stroke();
      }
      // HP bar when damaged
      if (u.hp > 0 && u.maxhp > 0 && u.hp < u.maxhp * 0.98) {
        const frac = Math.max(0, Math.min(1, u.hp / u.maxhp));
        const bw = Math.max(12, halfR * 1.6);
        ctx.fillStyle = '#000'; ctx.fillRect(x - bw / 2, y - halfR - 5, bw, 3);
        ctx.fillStyle = frac > 0.5 ? '#22c55e' : frac > 0.25 ? '#f59e0b' : '#ef4444';
        ctx.fillRect(x - bw / 2, y - halfR - 5, bw * frac, 3);
      }
    }
    if (hovered) {
      const {u, def} = hovered;
      const relStr = ['Own', 'Ally', 'Enemy (LOS)', 'Radar Blip'][u.rel] || u.rel;
      const col = TEAM_COLORS[u.rel] || '#93c5fd';
      const url = def.icon ? getTintedDataUrl(def.icon, col) : '';
      const imgTag = url ? `<img src="${url}" />` : '';
      const label = def.human && def.human !== def.name ? `${def.human} <span style="color:var(--muted)">(${def.name})</span>` : (def.name || ('def#'+u.def));
      document.getElementById('inspect').innerHTML =
        `${imgTag}<div><b>${label}</b> · ${relStr} #${u.id}<br>` +
        `HP: ${Math.round(u.hp)}/${Math.round(u.maxhp)} · Build: ${Math.round((u.build||0)*100)}%<br>` +
        `Cmd: ${u.cmd} (q=${u.qlen}) @ (${Math.round(u.x)}, ${Math.round(u.z)})</div>`;
    }
  }
  ctx.restore();
}

function updateRoster(units) {
  const defs = (mapData && mapData.defs) || {};
  const countsOwn = new Map(), countsFoe = new Map();
  for (const u of (units || [])) {
    if (u.rel === 0) countsOwn.set(u.def, (countsOwn.get(u.def) || 0) + 1);
    else if (u.rel === 2) countsFoe.set(u.def, (countsFoe.get(u.def) || 0) + 1);
  }
  const renderList = (map, col, cls) => {
    const items = Array.from(map.entries()).sort((a, b) => b[1] - a[1]);
    if (!items.length) return '<span style="color:var(--muted);font-size:11px">None visible</span>';
    return items.slice(0, 18).map(([did, cnt]) => {
      const d = defs[String(did)] || {};
      const url = d.icon ? getTintedDataUrl(d.icon, col) : '';
      const nm = d.human || d.name || ('#' + did);
      return `<span class="roster-chip ${cls}" title="${d.name || ''}">${url ? `<img src="${url}"/>` : ''}<span>${cnt}× ${nm}</span></span>`;
    }).join('');
  };
  document.getElementById('rosterOwn').innerHTML = renderList(countsOwn, TEAM_COLORS[0], '');
  document.getElementById('rosterFoe').innerHTML = renderList(countsFoe, TEAM_COLORS[2], 'foe');
}

function drawSpark(hist) {
  const rect = spark.getBoundingClientRect();
  spark.width = Math.max(200, Math.floor(rect.width));
  spark.height = 68;
  sctx.clearRect(0, 0, spark.width, spark.height);
  if (!hist || hist.length < 2) return;
  const maxM = Math.max(10, ...hist.map(h => h.mi || 0));
  const maxA = Math.max(5, ...hist.map(h => h.army || 0));
  const plot = (fn, maxV, color) => {
    sctx.beginPath();
    hist.forEach((h, i) => {
      const x = (i / (hist.length - 1)) * spark.width;
      const y = spark.height - 6 - (Math.min(maxV, fn(h)) / maxV) * (spark.height - 12);
      if (i === 0) sctx.moveTo(x, y); else sctx.lineTo(x, y);
    });
    sctx.strokeStyle = color; sctx.lineWidth = 1.6; sctx.stroke();
  };
  plot(h => h.mi || 0, maxM, '#38bdf8');
  plot(h => h.army || 0, maxA, '#22c55e');
  sctx.font = '10px monospace';
  sctx.fillStyle = '#38bdf8'; sctx.fillText('M/s (max '+maxM.toFixed(0)+')', 4, 11);
  sctx.fillStyle = '#22c55e'; sctx.fillText('Army (max '+maxA+')', 110, 11);
}

canvas.addEventListener('mousemove', e => {
  const r = canvas.getBoundingClientRect();
  const {ox, oy, scale} = getTransform();
  hoverWorld = [(e.clientX - r.left - ox) / scale, (e.clientY - r.top - oy) / scale];
  draw();
});
canvas.addEventListener('mouseleave', () => { hoverWorld = null; });

async function postControl(body) {
  await fetch('/api/control', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)});
}
document.getElementById('btnPause').onclick = () => postControl({paused: !(state && state.paused)});
document.getElementById('btnStep').onclick = () => postControl({step_once: true});
document.getElementById('speedSel').onchange = e => postControl({target_speed: parseFloat(e.target.value)});
document.getElementById('iconScale').oninput = e => { iconScale = parseFloat(e.target.value); draw(); };
document.getElementById('btnOrders').onclick = e => { showOrders = !showOrders; e.target.classList.toggle('active', showOrders); draw(); };
document.getElementById('btnTerrain').onclick = e => { showTerrain = !showTerrain; e.target.classList.toggle('active', showTerrain); draw(); };

let mapGen = -1;
async function poll() {
  try {
    const r = await fetch('/api/state');
    if (r.ok) {
      const s = await r.json();
      state = s;
      if (s.map_gen !== mapGen && s.map_gen > 0) {
        const mr = await fetch('/api/map');
        if (mr.ok) {
          mapData = await mr.json();
          mapGen = s.map_gen;
          terrainCanvas = buildTerrainCanvas(mapData);
          document.getElementById('mapTitle').textContent = `${mapData.map || ''} (${s.episode_label || ''})`;
        }
      }
      const secs = Math.floor((s.frame || 0) / 30);
      document.getElementById('clock').textContent = `${String(Math.floor(secs/60)).padStart(2,'0')}:${String(secs%60).padStart(2,'0')}`;
      document.getElementById('frame').textContent = s.frame || 0;
      document.getElementById('simSpeed').textContent = `${(s.sim_speed || 0).toFixed(1)}x`;
      const own = (s.units || []).filter(u => u.rel === 0).length;
      const foe = (s.units || []).filter(u => u.rel === 2 || u.rel === 3).length;
      document.getElementById('unitCounts').textContent = `${own} own / ${foe} foe`;
      document.getElementById('statusDot').className = 'dot' + (s.paused ? ' paused' : '');
      document.getElementById('btnPause').textContent = s.paused ? 'Resume' : 'Pause';

      const res = s.resources || [];
      if (res.length >= 10) {
        document.getElementById('mInc').textContent = '+' + res[3].toFixed(1);
        document.getElementById('mUse').textContent = '-' + res[4].toFixed(1);
        document.getElementById('mStore').textContent = `${Math.round(res[0])} / ${Math.round(res[1])}`;
        document.getElementById('mBar').style.width = `${Math.min(100, (res[0] / Math.max(1, res[1])) * 100)}%`;
        document.getElementById('eInc').textContent = '+' + res[8].toFixed(0);
        document.getElementById('eUse').textContent = '-' + res[9].toFixed(0);
        document.getElementById('eStore').textContent = `${Math.round(res[5])} / ${Math.round(res[6])}`;
        document.getElementById('eBar').style.width = `${Math.min(100, (res[5] / Math.max(1, res[6])) * 100)}%`;
      }
      document.getElementById('wind').textContent = (s.wind || 0).toFixed(1);
      const st = s.stats || {};
      document.getElementById('dmg').textContent = Math.round(st.dealt || 0);
      document.getElementById('rcv').textContent = Math.round(st.received || 0);
      if (s.order_log && s.order_log.length) {
        document.getElementById('orders').innerHTML = s.order_log.slice(-14).reverse().join('<br>');
      }
      draw();
      updateRoster(s.units || []);
      drawSpark(s.history || []);
    }
  } catch (e) {}
  setTimeout(poll, 120);
}
poll();
</script>
</body>
</html>
"""


class LiveViewer:
    """Zero-dependency localhost HTTP live tactical dashboard for an active ``BarEnv``.

    Call ``viewer.set_map(info['map_info'])`` after ``env.reset()`` and
    ``viewer.push(obs, actions=actions, info=info)`` on every ``env.step()``.
    Optionally throttles the simulation loop to ``target_speed`` (e.g., ``2.0`` for
    watchable 2x real-time) and supports interactive Pause / Step +1 / Speed changes
    directly from the browser UI.
    """

    def __init__(
        self,
        host: str = '127.0.0.1',
        port: int = 8788,
        target_speed: float = 0.0,
        episode_label: str = 'Live BarGym',
        game_data: str | Path | None = None,
    ) -> None:
        self.host = host
        self._icons = BarIconArchive(game_data=game_data)
        self._lock = threading.Lock()
        self._map_payload: dict[str, Any] = {}
        self._map_gen: int = 0
        self._def_names: dict[int, str] = {}
        self._def_roles: dict[int, str] = {}
        self._state: dict[str, Any] = {
            'frame': 0, 'units': [], 'resources': [], 'damage': [], 'stats': {},
            'wind': 0.0, 'sim_speed': 0.0, 'paused': False, 'map_gen': 0,
            'history': [], 'order_log': [], 'last_actions': [], 'episode_label': episode_label,
        }
        self._history: deque[dict[str, Any]] = deque(maxlen=240)
        self._order_log: deque[str] = deque(maxlen=40)
        self._episode_label = episode_label
        self._paused = False
        self._step_once = False
        self._target_speed = max(0.0, float(target_speed))
        self._last_frame = 0
        self._last_wall = time.monotonic()
        self._ema_speed = 0.0
        self._closed = False

        viewer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                pass

            def _send_json(self, obj: Any, status: int = 200) -> None:
                data = json.dumps(obj, separators=(',', ':')).encode('utf-8')
                self.send_response(status)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(data)))
                self.send_header('Cache-Control', 'no-store')
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self) -> None:
                if self.path == '/' or self.path.startswith('/?'):
                    body = _HTML_PAGE.encode('utf-8')
                    self.send_response(HTTPStatus.OK)
                    self.send_header('Content-Type', 'text/html; charset=utf-8')
                    self.send_header('Content-Length', str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                elif self.path == '/api/map':
                    with viewer._lock:
                        payload = dict(viewer._map_payload)
                    self._send_json(payload)
                elif self.path == '/api/state':
                    with viewer._lock:
                        payload = dict(viewer._state)
                    self._send_json(payload)
                elif self.path.startswith('/api/icon/'):
                    rel = unquote(self.path[len('/api/icon/'):])
                    png = viewer._icons.get_png(rel)
                    if png is None:
                        self.send_error(HTTPStatus.NOT_FOUND)
                        return
                    self.send_response(HTTPStatus.OK)
                    self.send_header('Content-Type', 'image/png')
                    self.send_header('Content-Length', str(len(png)))
                    self.send_header('Cache-Control', 'public, max-age=86400')
                    self.end_headers()
                    self.wfile.write(png)
                else:
                    self.send_error(HTTPStatus.NOT_FOUND)

            def do_POST(self) -> None:
                if self.path != '/api/control':
                    self.send_error(HTTPStatus.NOT_FOUND)
                    return
                n = int(self.headers.get('Content-Length', '0') or 0)
                raw = self.rfile.read(n) if n > 0 else b'{}'
                try:
                    cmd = json.loads(raw.decode('utf-8'))
                except Exception:
                    self._send_json({'ok': False}, status=400)
                    return
                with viewer._lock:
                    if 'paused' in cmd:
                        viewer._paused = bool(cmd['paused'])
                        viewer._state['paused'] = viewer._paused
                    if cmd.get('step_once'):
                        viewer._step_once = True
                        viewer._paused = True
                        viewer._state['paused'] = True
                    if 'target_speed' in cmd:
                        viewer._target_speed = max(0.0, float(cmd['target_speed']))
                self._send_json({'ok': True})

        self._server = ThreadingHTTPServer((host, int(port)), Handler)
        self.port = int(self._server.server_port)
        self.url = f'http://{host}:{self.port}'
        self._thread = threading.Thread(target=self._server.serve_forever, name='bar-gym-viewer', daemon=True)
        self._thread.start()

    def set_map(self, map_info: dict[str, Any], episode_label: str | None = None) -> None:
        compact_defs: dict[str, dict[str, Any]] = {}
        def_names: dict[int, str] = {}
        def_roles: dict[int, str] = {}
        for k, d in (map_info.get('defs') or {}).items():
            role = _classify_unit_def(d)
            uname = str(d.get('name', ''))
            icon_path, icon_size, human_name = self._icons.unit_info(uname)
            compact_defs[str(k)] = {
                'name': uname,
                'human': human_name,
                'role': role,
                'icon': icon_path,
                'icon_size': round(icon_size, 3),
            }
            if str(k).isdigit():
                def_names[int(k)] = human_name or uname
                def_roles[int(k)] = role
        spots = _cluster_metal_spots(map_info.get('metal') or [])
        with self._lock:
            self._map_gen += 1
            self._def_names = def_names
            self._def_roles = def_roles
            self._history.clear()
            self._order_log.clear()
            self._last_frame = 0
            self._last_wall = time.monotonic()
            self._ema_speed = 0.0
            if episode_label is not None:
                self._episode_label = episode_label
            self._map_payload = {
                'map': map_info.get('map', ''),
                'map_size': map_info.get('map_size', [4096, 4096]),
                'defs': compact_defs,
                'spots': spots,
                'elevation': map_info.get('elevation'),
            }
            self._state['map_gen'] = self._map_gen
            self._state['episode_label'] = self._episode_label

    def push(
        self,
        obs: dict[str, Any],
        actions: list[dict[str, Any]] | None = None,
        info: dict[str, Any] | None = None,
    ) -> None:
        frame = int(obs.get('frame', 0))
        now = time.monotonic()
        dt_wall = max(1e-4, now - self._last_wall)
        dt_sim = max(0, frame - self._last_frame) / 30.0
        inst_speed = dt_sim / dt_wall if dt_sim > 0 else self._ema_speed
        self._ema_speed = inst_speed if self._ema_speed <= 0 else (0.7 * self._ema_speed + 0.3 * inst_speed)
        self._last_frame = frame
        self._last_wall = now

        compact_units = [
            {
                'id': u['id'], 'def': u['def'], 'rel': u['rel'],
                'x': round(float(u['x']), 1), 'z': round(float(u['z']), 1),
                'hp': round(float(u.get('hp', -1)), 0), 'maxhp': round(float(u.get('maxhp', -1)), 0),
                'build': round(float(u.get('build', 1)), 2),
                'cmd': int(u.get('cmd', 0)), 'qlen': int(u.get('qlen', 0)),
                'p1': round(float(u.get('p1', 0)), 1), 'p3': round(float(u.get('p3', 0)), 1),
            }
            for u in obs.get('units', ())
        ]
        res = [round(float(v), 2) for v in (obs.get('resources') or [])[:10]]
        army_cnt = sum(1 for u in obs.get('units', ()) if u.get('rel') == 0 and self._def_roles.get(int(u['def'])) == 'army')

        with self._lock:
            if not self._history or frame - self._history[-1]['f'] >= 90:
                self._history.append({'f': frame, 'mi': res[3] if len(res) > 3 else 0.0, 'army': army_cnt})
            for a in (actions or ()):
                cmd = int(a.get('command', 0))
                n_u = len(a.get('units') or ())
                if cmd < 0:
                    label = f"BUILD {self._def_names.get(-cmd, -cmd)}"
                else:
                    label = {10: 'MOVE', 16: 'FIGHT', 15: 'PATROL', 20: 'ATTACK', 25: 'GUARD',
                             40: 'REPAIR', 90: 'RECLAIM', 115: 'REPEAT'}.get(cmd, f'CMD {cmd}')
                secs = frame // 30
                self._order_log.append(f"[{secs//60:02d}:{secs%60:02d}] {label} ({n_u}u)")
            self._state = {
                'frame': frame,
                'units': compact_units,
                'resources': res,
                'damage': obs.get('damage') or [],
                'stats': obs.get('stats') or {},
                'wind': round(float(obs.get('wind') or 0.0), 1),
                'sim_speed': round(self._ema_speed, 2),
                'paused': self._paused,
                'map_gen': self._map_gen,
                'history': list(self._history),
                'order_log': list(self._order_log),
                'last_actions': [{'point': a['point']} for a in (actions or ()) if a.get('point')],
                'episode_label': self._episode_label,
            }
            target_speed = self._target_speed

        # Respect UI pause / step-once / speed throttle
        while not self._closed:
            with self._lock:
                if not self._paused:
                    break
                if self._step_once:
                    self._step_once = False
                    break
            time.sleep(0.05)

        if target_speed > 0 and dt_sim > 0:
            want_wall = dt_sim / target_speed
            rem = want_wall - (time.monotonic() - now)
            if rem > 0.002:
                time.sleep(min(rem, 1.0))

    def close(self) -> None:
        self._closed = True
        self._server.shutdown()
        self._server.server_close()

    def __enter__(self) -> 'LiveViewer':
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()
