"""Generate a self-contained HTML tool to pick a 4-point region on the plate.

Embeds the 12 end-frame JPEGs as base64. User clicks 4 corners on one frame,
flips through all 12 (Prev/Next or arrow keys) to confirm the quad lands on the
seam region in every pass, then copies the coords (in full-res 1280x720 px) back.
No server / no display needed — just open the HTML in any browser.
"""
from __future__ import annotations

import base64
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "approaches/visual_grind_grading/outputs"
SEL = OUT / "frames_endsel"
choices = json.loads((OUT / "p0_endframe_choices.json").read_text())

imgs = []
for i in range(12):
    p = f"pass_{i:02d}"
    f = next(SEL.glob(f"{p}_f*.jpg"))
    b64 = base64.b64encode(f.read_bytes()).decode()
    imgs.append({"label": f"{p} ({f.name})", "data": f"data:image/jpeg;base64,{b64}"})

html = """<!doctype html><html><head><meta charset=utf-8>
<title>Plate region picker</title>
<style>
 body{font-family:monospace;margin:12px;background:#222;color:#eee}
 #wrap{position:relative;display:inline-block}
 canvas{border:1px solid #555;cursor:crosshair}
 button{font-family:monospace;margin:4px;padding:6px 10px}
 #out{width:760px;height:60px;background:#111;color:#0f0;font-size:14px}
 #lab{font-size:16px;margin:6px 0}
</style></head><body>
<h3>Click 4 corners of the seam/plate region. Use Prev/Next (or arrow keys) to
check the quad lands on every pass. Then copy the line below back to chat.</h3>
<div id=lab></div>
<div>
 <button onclick=prev()>&larr; Prev</button>
 <button onclick=next_()>Next &rarr;</button>
 <button onclick=reset()>Reset points</button>
 <span> points: <b id=npts>0</b>/4</span>
</div>
<div id=wrap><canvas id=c></canvas></div>
<div><textarea id=out readonly></textarea></div>
<script>
const IMGS = __IMGS__;
const DW = 1000;                       // display width
let scale = 1, cur = 0, pts = [];
const c = document.getElementById('c'), ctx = c.getContext('2d');
const im = new Image();
function load(){
  im.onload = ()=>{ scale = DW/im.naturalWidth; c.width = DW; c.height = im.naturalHeight*scale; draw(); };
  im.src = IMGS[cur].data;
  document.getElementById('lab').textContent = IMGS[cur].label + '   (frame '+(cur+1)+'/12)';
}
function draw(){
  ctx.drawImage(im,0,0,c.width,c.height);
  ctx.lineWidth=2; ctx.strokeStyle='#f00'; ctx.fillStyle='#ff0';
  if(pts.length){ ctx.beginPath(); ctx.moveTo(pts[0][0]*scale,pts[0][1]*scale);
    for(let i=1;i<pts.length;i++) ctx.lineTo(pts[i][0]*scale,pts[i][1]*scale);
    if(pts.length===4) ctx.closePath(); ctx.stroke(); }
  for(const p of pts){ ctx.beginPath(); ctx.arc(p[0]*scale,p[1]*scale,4,0,7); ctx.fill(); }
  document.getElementById('npts').textContent = pts.length;
  document.getElementById('out').value = pts.length===4 ?
    'POINTS_1280x720 = '+JSON.stringify(pts) : '(click '+(4-pts.length)+' more point(s))';
}
c.onclick = e=>{ if(pts.length>=4) return; const r=c.getBoundingClientRect();
  pts.push([Math.round((e.clientX-r.left)/scale), Math.round((e.clientY-r.top)/scale)]); draw(); };
function prev(){ cur=(cur+11)%12; load(); }
function next_(){ cur=(cur+1)%12; load(); }
function reset(){ pts=[]; draw(); }
document.onkeydown = e=>{ if(e.key==='ArrowLeft')prev(); if(e.key==='ArrowRight')next_(); };
load();
</script></body></html>"""
html = html.replace("__IMGS__", json.dumps(imgs))
outp = OUT / "plate_region_picker.html"
outp.write_text(html)
print("wrote", outp, f"({outp.stat().st_size/1e6:.1f} MB)")
