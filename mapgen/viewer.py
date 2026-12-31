"""Self-contained map viewer (no libraries, works from a double click)."""
import json
from pathlib import Path

from .biomes import BIOMES, MAIN

LAYERS = ["combined", "plates", "winds_july", "winds_january", "changes", "biomes", "geography", "elevation", "temperature",
          "temperature_july", "temperature_january", "moisture",
          "moisture_july", "moisture_january"]


def write_viewer(folder, info):
    """Write viewer.html and refresh the list of detailed maps next to it."""
    folder = Path(folder)
    info["layers"] = LAYERS
    shapes = json.loads(Path(__file__).with_name("shapes.json").read_text(encoding="utf-8"))
    info["legend"] = [[n.capitalize(), "rgb%s" % (BIOMES[n][0],)]
                      for n in MAIN if n != "shallows"]
    (folder / "info.json").write_text(json.dumps(info), encoding="utf-8")
    (folder / "viewer.html").write_text(
        TEMPLATE.replace("__INFO__", json.dumps(info))
        .replace("__SHAPES__", json.dumps(shapes, separators=(",", ":"))), encoding="utf-8")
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
<button id="measure">Measure</button>
<button id="icons">Hide icons</button><button id="note">Add note</button>
<button id="save">Save notes</button><button id="load">Load notes</button>
<button id="png">Export PNG</button><input id="file" type="file" accept=".json" hidden><select id="shapes"></select><span id="info" class="box"></span></div>
<div id="legend" class="box"></div>
<div id="sel" class="box"><span id="cmd"></span><button id="copy">Copy</button></div>
<script src="../maps.js"></script>
<script>
const M = __INFO__;
const SHAPES = __SHAPES__;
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
  g.font = 12 * dpr() + "px sans-serif";
  const label = km(length) + " (at lat " + Math.round(mid) + "\\u00b0)";
  const boxW = Math.max(w, g.measureText(label).width) + 24;
  g.fillStyle = "#000b"; g.fillRect(c.width / 2 - boxW / 2, y - 24 * dpr(), boxW, 38 * dpr());
  g.fillStyle = "#fff"; g.strokeStyle = "#fff"; g.lineWidth = 2 * dpr();
  g.beginPath(); g.moveTo(x, y - 6 * dpr()); g.lineTo(x, y); g.lineTo(x + w, y);
  g.lineTo(x + w, y - 6 * dpr()); g.stroke();
  g.font = 12 * dpr() + "px sans-serif"; g.textAlign = "center";
  g.fillText(label, c.width / 2, y - 9 * dpr());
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

let showIcons = true, placed = [];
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
function level(z, ext) {
  const size = M.tile * 2 ** (M.maxZoom - z);   // tile side in full-res pixels
  const x0 = Math.max(0, Math.floor(-ox / s / size));
  const y0 = Math.max(0, Math.floor(-oy / s / size));
  const x1 = Math.min(Math.ceil(M.width / size), Math.ceil((c.width - ox) / s / size));
  const y1 = Math.min(Math.ceil(M.height / size), Math.ceil((c.height - oy) / s / size));
  for (let x = x0; x < x1; x++)
    for (let y = y0; y < y1; y++) {
      const img = image("tiles/" + z + "/" + x + "/" + y + ext);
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
// Comparison silhouettes. A shape is rotated on the sphere from its real place
// to the chosen one, so it keeps its true size at any latitude.
const vec = (lo, la) => [Math.cos(la * rad) * Math.cos(lo * rad),
  Math.cos(la * rad) * Math.sin(lo * rad), Math.sin(la * rad)];
function centre(rings) {
  const sum = [0, 0, 0];
  for (const ring of rings) for (const p of ring) vec(...p).forEach((v, i) => sum[i] += v);
  return [Math.atan2(sum[1], sum[0]) / rad, Math.atan2(sum[2], Math.hypot(sum[0], sum[1])) / rad];
}
// Real outlines are in Earth degrees: on another planet the same kilometres span
// a different angle, so every point is moved along its direction from the centre.
function rescale(p, from) {
  const c0 = vec(0, from[1]), v = vec(p[0] - from[0], p[1]);
  const dot = Math.max(-1, Math.min(1, v[0] * c0[0] + v[1] * c0[1] + v[2] * c0[2]));
  const side = v.map((n, i) => n - dot * c0[i]), len = Math.hypot(...side);
  if (len < 1e-12) return c0;
  const t = Math.acos(dot) * 40075 / M.km;
  return c0.map((n, i) => n * Math.cos(t) + side[i] / len * Math.sin(t));
}
function project(shape) {
  const la0 = shape.from[1] * rad, la1 = shape.at[1] * rad;
  return SHAPES[shape.name].map(ring => ring.map(([lo, la]) => {
    let [x, y, z] = rescale([lo, la], shape.from);
    // tilt around the east-west axis: latitude of the centre la0 -> la1
    const a = la1 - la0, cs = Math.cos(a), sn = Math.sin(a);
    const cl = Math.cos(la0), sl = Math.sin(la0);
    const nx = x * cs - z * sn, nz = x * sn + z * cs;
    const lon2 = shape.at[0] + Math.atan2(y, nx) / rad;
    return [ox + pxOfLon(lon2) * s, oy + pyOfLat(Math.asin(Math.max(-1, Math.min(1, nz))) / rad) * s];
  }));
}
function outline(shape) {
  const path = new Path2D();
  for (const ring of project(shape)) {
    ring.forEach((p, i) => i ? path.lineTo(...p) : path.moveTo(...p));
    path.closePath();
  }
  return path;
}
function drawShapes() {
  g.lineWidth = 1.5 * dpr(); g.strokeStyle = "#fff"; g.fillStyle = "#ff3d7f66";
  g.font = "bold " + 13 * dpr() + "px sans-serif";
  for (const shape of placed) {
    const path = outline(shape);
    g.fill(path); g.stroke(path);
    g.save(); g.fillStyle = "#fff"; g.shadowColor = "#000"; g.shadowBlur = 4;
    g.textAlign = "center";
    g.fillText(shape.name, ox + pxOfLon(shape.at[0]) * s, oy + pyOfLat(shape.at[1]) * s);
    g.restore();
  }
}
const shapeAt = e => [...placed].reverse().find(p =>
  g.isPointInPath(outline(p), e.clientX * dpr(), e.clientY * dpr()));
// Notes: stored by longitude and latitude, shared by all the maps of this world.
const NOTES_KEY = "notes:" + location.pathname.split("/detail/")[0];
let notes = [], noting = false;
try { notes = JSON.parse(localStorage.getItem(NOTES_KEY)) || []; } catch (e) {}
function keepNotes() {
  try { localStorage.setItem(NOTES_KEY, JSON.stringify(notes)); } catch (e) {}
  draw();
}
const notePos = n => [ox + pxOfLon(n.lon) * s, oy + pyOfLat(n.lat) * s];
const noteAt = e => notes.find(n => {
  const p = notePos(n);
  return Math.hypot(p[0] - e.clientX * dpr(), p[1] - e.clientY * dpr()) < 10 * dpr();
});
function addNote(e) {
  const [x, y] = toMap(e), text = prompt("Note text:");
  if (text) { notes.push({lon: lon(x), lat: lat(y), text: text}); keepNotes(); }
}
function editNote(note) {
  const text = prompt("Edit the note (leave empty to delete it):", note.text);
  if (text === null) return;
  if (text) note.text = text; else notes = notes.filter(n => n !== note);
  keepNotes();
}
function drawNotes() {
  g.font = "bold " + 13 * dpr() + "px sans-serif";
  for (const n of notes) {
    const [x, y] = notePos(n);
    g.beginPath(); g.arc(x, y, 6 * dpr(), 0, 7);
    g.fillStyle = "#e53935"; g.fill(); g.lineWidth = 2 * dpr(); g.strokeStyle = "#fff"; g.stroke();
    g.save(); g.fillStyle = "#fff"; g.shadowColor = "#000"; g.shadowBlur = 4;
    g.fillText(n.text, x + 10 * dpr(), y + 4 * dpr()); g.restore();
  }
}
function download(name, href) {
  const a = document.createElement("a");
  a.download = name; a.href = href; a.click();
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
    level(0, ".jpg");      // shown while sharper tiles load
    if (z > 0) level(z, ".jpg");
    if (showIcons) level(z, ".png");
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
  drawShapes();
  drawNotes();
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
  if (!drag.select && !measuring && !noting) drag.shape = shapeAt(e);
  c.setPointerCapture(e.pointerId);
});
c.addEventListener("pointermove", e => {
  mouse = toMap(e);
  if (!drag) return points.length === 1 ? draw() : status();
  const dx = e.clientX - drag.e.clientX, dy = e.clientY - drag.e.clientY;
  if (Math.abs(dx) + Math.abs(dy) > 2) drag.moved = true;
  if (drag.shape) {
    const now = mouse, before = toMap(drag.e);
    drag.shape.at[0] += lon(now[0]) - lon(before[0]);
    drag.shape.at[1] = Math.max(-85, Math.min(85, drag.shape.at[1] + lat(now[1]) - lat(before[1])));
    drag.e = e;
  } else if (drag.select) box = [...drag.from, ...mouse];
  else { ox += dx * dpr(); oy += dy * dpr(); drag.e = e; }
  draw();
});
c.addEventListener("pointerup", e => {
  if (drag && drag.select && drag.moved) command();
  else if (drag && !drag.moved && noteAt(e)) editNote(noteAt(e));
  else if (drag && !drag.moved && noting) addNote(e);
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
c.addEventListener("dblclick", e => {
  const shape = shapeAt(e);
  if (shape) { placed = placed.filter(p => p !== shape); draw(); }
  else zoom(2, e.clientX * dpr(), e.clientY * dpr());
});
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
for (const name of ["Compare size...", ...Object.keys(SHAPES), "Remove all"])
  $("shapes").add(new Option(name, name));
$("shapes").onchange = e => {
  const name = e.target.value;
  if (name === "Remove all") placed = [];
  else if (SHAPES[name]) {
    const at = [lon((c.width / 2 - ox) / s), Math.max(-80, Math.min(80, lat((c.height / 2 - oy) / s)))];
    placed.push({name: name, from: centre(SHAPES[name]), at: at});
  }
  e.target.selectedIndex = 0;
  draw();
};
$("icons").onclick = () => {
  showIcons = !showIcons;
  $("icons").textContent = showIcons ? "Hide icons" : "Show icons";
  draw();
};
$("note").onclick = () => {
  noting = !noting;
  $("note").textContent = noting ? "Stop adding" : "Add note";
};
$("save").onclick = () => download("notes.json",
  "data:application/json," + encodeURIComponent(JSON.stringify(notes, null, 1)));
$("load").onclick = () => $("file").click();
$("file").onchange = async e => {
  try {
    const data = JSON.parse(await e.target.files[0].text());
    notes = data.filter(n => isFinite(n.lon) && isFinite(n.lat) && n.text);
    keepNotes();
  } catch (error) { alert("Not a notes file"); }
  e.target.value = "";
};
$("png").onclick = () => {
  try { download(M.name + ".png", c.toDataURL("image/png")); }
  catch (error) {
    alert("The browser blocks exporting from a local file. Run: python generate.py --view");
  }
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
