"""Self-contained pan and zoom viewer (no libraries, works from a double click)."""

VIEWER = """<!doctype html>
<html><head><meta charset="utf-8"><title>Fantasy map</title>
<style>
html,body{margin:0;height:100%;overflow:hidden;background:#141420;font:14px sans-serif}
canvas{display:block;cursor:grab;touch-action:none}
#bar{position:fixed;top:10px;left:10px;display:flex;gap:6px;align-items:center}
button{font-size:18px;min-width:36px;height:34px;cursor:pointer}
#info{color:#fff;background:#0009;padding:6px 10px;border-radius:4px}
</style></head><body>
<canvas id="c"></canvas>
<div id="bar"><button id="in">+</button><button id="out">&minus;</button>
<button id="fit">Fit</button><span id="info"></span></div>
<script>
const M = __INFO__;
const c = document.getElementById("c"), g = c.getContext("2d");
const dpr = () => window.devicePixelRatio || 1;
const cache = new Map();
let s = 1, ox = 0, oy = 0, last = null;

function fitScale() { return Math.min(c.width / M.width, c.height / M.height); }
function fit() {
  s = fitScale();
  ox = (c.width - M.width * s) / 2; oy = (c.height - M.height * s) / 2;
  draw();
}
function zoom(f, x = c.width / 2, y = c.height / 2) {
  const n = Math.min(4, Math.max(fitScale() / 2, s * f));
  ox = x - (x - ox) * n / s; oy = y - (y - oy) * n / s; s = n;
  draw();
}
function tile(z, x, y) {
  const key = z + "/" + x + "/" + y;
  let img = cache.get(key);
  if (!img) {
    img = new Image(); img.onload = draw; img.src = "tiles/" + key + ".jpg";
    cache.set(key, img);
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
      const img = tile(z, x, y);
      if (img) g.drawImage(img, ox + x * size * s, oy + y * size * s,
                           size * s + 0.5, size * s + 0.5);
    }
}
function draw() {
  g.clearRect(0, 0, c.width, c.height);
  g.save(); g.beginPath();
  g.rect(ox, oy, M.width * s, M.height * s); g.clip();
  const z = Math.max(0, Math.min(M.maxZoom, M.maxZoom + Math.ceil(Math.log2(s))));
  level(0);              // blurry background while sharp tiles load
  if (z > 0) level(z);
  g.restore();
  document.getElementById("info").textContent =
    "Zoom " + Math.round(s * 100) + "% - wheel to zoom, drag to move";
}
function resize() {
  const r = window.devicePixelRatio || 1;
  c.width = Math.round(innerWidth * r); c.height = Math.round(innerHeight * r);
  c.style.width = innerWidth + "px"; c.style.height = innerHeight + "px";
  fit();
}
c.addEventListener("wheel", e => {
  e.preventDefault(); zoom(e.deltaY < 0 ? 1.25 : 0.8, e.clientX * dpr(), e.clientY * dpr());
}, {passive: false});
c.addEventListener("pointerdown", e => { last = e; c.setPointerCapture(e.pointerId); });
c.addEventListener("pointermove", e => {
  if (!last) return;
  ox += (e.clientX - last.clientX) * dpr(); oy += (e.clientY - last.clientY) * dpr();
  last = e; draw();
});
c.addEventListener("pointerup", () => last = null);
c.addEventListener("dblclick", e => zoom(2, e.clientX * dpr(), e.clientY * dpr()));
document.getElementById("in").onclick = () => zoom(1.5);
document.getElementById("out").onclick = () => zoom(1 / 1.5);
document.getElementById("fit").onclick = fit;
addEventListener("resize", resize);
resize();
</script></body></html>
"""
