"""Self-contained map viewer (no libraries, works from a double click)."""
import json
from pathlib import Path

from .biomes import BIOMES, MAIN

LAYERS = ["combined", "plates", "biomes", "geography", "elevation", "temperature",
          "temperature_july", "temperature_january", "moisture",
          "moisture_july", "moisture_january"]


def write_viewer(folder, info):
    """Write viewer.html and refresh the list of detailed maps next to it."""
    folder = Path(folder)
    info["layers"] = LAYERS
    info["legend"] = [[n.capitalize(), "rgb%s" % (BIOMES[n][0],)]
                      for n in MAIN if n != "shallows"]
    (folder / "info.json").write_text(json.dumps(info), encoding="utf-8")
    (folder / "viewer.html").write_text(
        TEMPLATE.replace("__INFO__", json.dumps(info)), encoding="utf-8")
    maps = [json.loads(f.read_text(encoding="utf-8"))
            for f in sorted(folder.parent.glob("*/info.json"))]
    keys = ("name", "left", "top", "width", "height",
            "worldWidth", "worldHeight", "scale")
    listing = [{k: m[k] for k in keys} for m in maps]
    (folder.parent / "maps.js").write_text(
        "window.MAPS=" + json.dumps(listing) + ";", encoding="utf-8")


TEMPLATE = """<!doctype html>
<html><head><meta charset="utf-8"><title>Fantasy map</title>
<style>
html,body{margin:0;height:100%;overflow:hidden;background:#141420;font:14px sans-serif}
canvas{display:block;cursor:grab;touch-action:none}
#bar{position:fixed;top:10px;left:10px;display:flex;gap:6px;align-items:center;flex-wrap:wrap}
button,select{height:34px;min-width:36px;cursor:pointer}
.box{color:#fff;background:#000b;padding:6px 10px;border-radius:4px}
#legend{position:fixed;right:10px;bottom:10px;display:none}
#legend i{display:inline-block;width:12px;height:12px;margin-right:6px}
#sel{position:fixed;left:10px;bottom:10px;display:none}
#cmd{font-family:monospace;user-select:all;margin-right:8px}
</style></head><body>
<canvas id="c"></canvas>
<div id="bar"><button id="in">+</button><button id="out">&minus;</button>
<button id="fit">Fit</button><select id="layer"></select>
<button id="grid">Grid</button><button id="key">Legend</button>
<button id="pick">Select region</button>
<button id="measure">Measure</button><span id="info" class="box"></span></div>
<div id="legend" class="box"></div>
<div id="sel" class="box"><span id="cmd"></span><button id="copy">Copy</button></div>
<script src="../maps.js"></script>
<script>
const M = __INFO__;
const $ = id => document.getElementById(id);
const c = $("c"), g = c.getContext("2d"), cache = new Map();
const dpr = () => window.devicePixelRatio || 1;
let s = 1, ox = 0, oy = 0, drag = null, box = null, picking = false;
let grid = false, layer = "detail", mouse = null, measuring = false, points = [];
const radius = M.km / (2 * Math.PI), rad = Math.PI / 180;
// great-circle distance in km between two map points
function distance(a, b) {
  const p1 = lat(a[1]) * rad, p2 = lat(b[1]) * rad;
  const h = Math.sin((p2 - p1) / 2) ** 2 +
    Math.cos(p1) * Math.cos(p2) * Math.sin((lon(b[0]) - lon(a[0])) * rad / 2) ** 2;
  return 2 * radius * Math.asin(Math.min(1, Math.sqrt(h)));
}
const km = v => v < 10 ? v.toFixed(1) + " km" : Math.round(v).toLocaleString("en") + " km";
// scale bar: horizontal distance at the latitude of the screen center
function scaleBar() {
  const mid = Math.max(-85, Math.min(85, lat((c.height / 2 - oy) / s)));
  const perPixel = M.km * Math.cos(mid * rad) / M.worldWidth / s;
  const target = perPixel * 140 * dpr(), unit = 10 ** Math.floor(Math.log10(target));
  const length = [5, 2, 1].map(k => k * unit).find(v => v <= target);
  const w = length / perPixel, x = c.width / 2 - w / 2, y = c.height - 24 * dpr();
  g.fillStyle = "#000b"; g.fillRect(x - 12, y - 24 * dpr(), w + 24, 38 * dpr());
  g.fillStyle = "#fff"; g.strokeStyle = "#fff"; g.lineWidth = 2 * dpr();
  g.beginPath(); g.moveTo(x, y - 6 * dpr()); g.lineTo(x, y); g.lineTo(x + w, y);
  g.lineTo(x + w, y - 6 * dpr()); g.stroke();
  g.font = 12 * dpr() + "px sans-serif"; g.textAlign = "center";
  g.fillText(km(length) + " (at lat " + Math.round(mid) + "\u00b0)", c.width / 2, y - 9 * dpr());
  g.textAlign = "left";
}
function ruler() {
  if (!points.length) return;
  const end = points[1] || mouse || points[0];
  const a = [ox + points[0][0] * s, oy + points[0][1] * s];
  const b = [ox + end[0] * s, oy + end[1] * s];
  g.strokeStyle = "#ff5050"; g.lineWidth = 3 * dpr();
  g.beginPath(); g.moveTo(...a); g.lineTo(...b); g.stroke();
  g.font = "bold " + 14 * dpr() + "px sans-serif";
  g.fillStyle = "#fff"; g.shadowColor = "#000"; g.shadowBlur = 4;
  g.fillText(km(distance(points[0], end)), b[0] + 8, b[1] - 8);
  g.shadowBlur = 0;
}

// map pixel <-> degrees (the map may be a region of the planet)
const lon = px => (M.left + px) / M.worldWidth * 360 - 180;
const lat = py => 90 - (M.top + py) / M.worldHeight * 180;
const pxOfLon = v => (v + 180) / 360 * M.worldWidth - M.left;
const pyOfLat = v => (90 - v) / 180 * M.worldHeight - M.top;
const toMap = e => [(e.clientX * dpr() - ox) / s, (e.clientY * dpr() - oy) / s];

function fitScale() { return Math.min(c.width / M.width, c.height / M.height); }
function fit() {
  s = fitScale();
  ox = (c.width - M.width * s) / 2; oy = (c.height - M.height * s) / 2;
  draw();
}
function zoom(f, x = c.width / 2, y = c.height / 2) {
  const n = Math.min(2, Math.max(fitScale() / 2, s * f));
  ox = x - (x - ox) * n / s; oy = y - (y - oy) * n / s; s = n;
  draw();
}
function image(src) {
  let img = cache.get(src);
  if (!img) {
    img = new Image(); img.onload = draw; img.src = src; cache.set(src, img);
  }
  return img.complete && img.naturalWidth ? img : null;
}
function level(z) {
  const size = M.tile * 2 ** (M.maxZoom - z);   // tile side in full-res pixels
  const x0 = Math.max(0, Math.floor(-ox / s / size));
  const y0 = Math.max(0, Math.floor(-oy / s / size));
  const x1 = Math.min(Math.ceil(M.width / size), Math.ceil((c.width - ox) / s / size));
  const y1 = Math.min(Math.ceil(M.height / size), Math.ceil((c.height - oy) / s / size));
  for (let x = x0; x < x1; x++)
    for (let y = y0; y < y1; y++) {
      const img = image("tiles/" + z + "/" + x + "/" + y + ".jpg");
      if (img) g.drawImage(img, ox + x * size * s, oy + y * size * s,
                           size * s + 0.5, size * s + 0.5);
    }
}
function drawGrid() {
  const degPx = 360 / M.worldWidth * 90 / s;   // degrees per 90 screen pixels
  const step = [0.5, 1, 2, 5, 10, 15, 30].find(v => v >= degPx) || 30;
  g.strokeStyle = "#0007"; g.fillStyle = "#fff"; g.lineWidth = 1;
  g.font = 12 * dpr() + "px sans-serif"; g.shadowColor = "#000"; g.shadowBlur = 3;
  for (let v = Math.ceil(lon(0) / step) * step; v <= lon(M.width); v += step) {
    const x = ox + pxOfLon(v) * s;
    g.beginPath(); g.moveTo(x, oy); g.lineTo(x, oy + M.height * s); g.stroke();
    g.fillText(+v.toFixed(1) + "\u00b0", x + 3, c.height - 6);
  }
  for (let v = Math.ceil(lat(M.height) / step) * step; v <= lat(0); v += step) {
    const y = oy + pyOfLat(v) * s;
    g.beginPath(); g.moveTo(ox, y); g.lineTo(ox + M.width * s, y); g.stroke();
    g.fillText(+v.toFixed(1) + "\u00b0", c.width - 40 * dpr(), y - 3);
  }
  g.shadowBlur = 0;
}
// outlines of more detailed maps inside this one (click to open them)
function deeper() {
  const k = m => M.worldWidth / m.worldWidth;
  return (window.MAPS || []).filter(m => m.scale > M.scale).map(m => ({
    name: m.name, x: m.left * k(m) - M.left, y: m.top * k(m) - M.top,
    w: m.width * k(m), h: m.height * k(m)}));
}
function draw() {
  g.clearRect(0, 0, c.width, c.height);
  g.save(); g.beginPath(); g.rect(ox, oy, M.width * s, M.height * s); g.clip();
  if (layer === "detail") {
    const z = Math.max(0, Math.min(M.maxZoom, M.maxZoom + Math.ceil(Math.log2(s))));
    level(0);              // shown while sharper tiles load
    if (z > 0) level(z);
  } else {                 // world layers: one image covering the whole planet
    const img = image("../../" + layer + ".png");
    if (img) g.drawImage(img, ox - M.left * s, oy - M.top * s,
                         M.worldWidth * s, M.worldHeight * s);
  }
  g.restore();
  if (grid) drawGrid();
  g.lineWidth = 2 * dpr(); g.strokeStyle = "#ffd24a"; g.fillStyle = "#ffd24a";
  g.font = 12 * dpr() + "px sans-serif";
  for (const r of deeper()) {
    g.strokeRect(ox + r.x * s, oy + r.y * s, r.w * s, r.h * s);
    g.fillText(r.name, ox + r.x * s + 4, oy + r.y * s + 14 * dpr());
  }
  if (box) g.strokeRect(ox + box[0] * s, oy + box[1] * s,
                        (box[2] - box[0]) * s, (box[3] - box[1]) * s);
  ruler();
  scaleBar();
  status();
}
function status() {
  let text = "Zoom " + Math.round(s * 100) + "%";
  if (mouse) text += " | lon " + lon(mouse[0]).toFixed(2) + ", lat " + lat(mouse[1]).toFixed(2);
  $("info").textContent = text;
}
function command() {
  const x = [box[0], box[2]].map(v => Math.min(M.width, Math.max(0, v))).sort((a, b) => a - b);
  const y = [box[1], box[3]].map(v => Math.min(M.height, Math.max(0, v))).sort((a, b) => a - b);
  $("cmd").textContent = ["python generate.py --region", lon(x[0]).toFixed(1),
    lat(y[1]).toFixed(1), lon(x[1]).toFixed(1), lat(y[0]).toFixed(1),
    "--scale", Math.max(30, M.scale * 3)].join(" ") + M.seedArg;
  $("sel").style.display = "block";
}
function resize() {
  c.width = Math.round(innerWidth * dpr()); c.height = Math.round(innerHeight * dpr());
  c.style.width = innerWidth + "px"; c.style.height = innerHeight + "px";
  fit();
}
c.addEventListener("wheel", e => {
  e.preventDefault();
  zoom(e.deltaY < 0 ? 1.25 : 0.8, e.clientX * dpr(), e.clientY * dpr());
}, {passive: false});
c.addEventListener("pointerdown", e => {
  drag = {e: e, from: toMap(e), moved: false, select: picking || e.shiftKey};
  c.setPointerCapture(e.pointerId);
});
c.addEventListener("pointermove", e => {
  mouse = toMap(e);
  if (!drag) return points.length === 1 ? draw() : status();
  const dx = e.clientX - drag.e.clientX, dy = e.clientY - drag.e.clientY;
  if (Math.abs(dx) + Math.abs(dy) > 2) drag.moved = true;
  if (drag.select) box = [...drag.from, ...mouse];
  else { ox += dx * dpr(); oy += dy * dpr(); drag.e = e; }
  draw();
});
c.addEventListener("pointerup", e => {
  if (drag && drag.select && drag.moved) command();
  else if (drag && !drag.moved && measuring) {
    if (points.length > 1) points = [];
    points.push(toMap(e)); draw();
  } else if (drag && !drag.moved) {
    const [x, y] = toMap(e);
    const r = deeper().find(r => x >= r.x && y >= r.y && x <= r.x + r.w && y <= r.y + r.h);
    if (r) location.href = "../" + r.name + "/viewer.html";
  }
  drag = null;
});
c.addEventListener("dblclick", e => zoom(2, e.clientX * dpr(), e.clientY * dpr()));
for (const name of ["detail", ...M.layers]) $("layer").add(new Option(name, name));
$("layer").onchange = e => { layer = e.target.value; draw(); };
$("legend").innerHTML = M.legend.map(l => '<div><i style="background:' + l[1] + '"></i>' + l[0] + "</div>").join("");
$("in").onclick = () => zoom(1.5);
$("out").onclick = () => zoom(1 / 1.5);
$("fit").onclick = fit;
$("grid").onclick = () => { grid = !grid; draw(); };
$("key").onclick = () => { const l = $("legend").style; l.display = l.display === "block" ? "none" : "block"; };
$("pick").onclick = () => {
  picking = !picking; box = null; $("sel").style.display = "none";
  $("pick").textContent = picking ? "Cancel selection" : "Select region";
  draw();
};
$("measure").onclick = () => {
  measuring = !measuring; points = [];
  $("measure").textContent = measuring ? "Stop measuring" : "Measure";
  draw();
};
$("copy").onclick = () => navigator.clipboard.writeText($("cmd").textContent);
addEventListener("resize", resize);
resize();
</script></body></html>
"""
