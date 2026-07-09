"""N-point polygon clicker to relabel ROI = the WHOLE seam (not the 4-pt sub-segment).

Click as many vertices as needed to outline the full seam; Undo / Close / Reset
buttons; flip through all 12 passes (Prev/Next or arrows) to confirm the polygon
covers the seam in each. Copy the POLY line back to chat. Self-contained HTML.
"""
from __future__ import annotations

import base64
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "approaches/visual_grind_grading/outputs"
SEL = OUT / "frames_endsel"

imgs = []
for i in range(12):
    p = f"pass_{i:02d}"
    f = next(SEL.glob(f"{p}_f*.jpg"))
    b64 = base64.b64encode(f.read_bytes()).decode()
    imgs.append({"label": f"{p} ({f.name})", "data": f"data:image/jpeg;base64,{b64}"})

html = """<!doctype html><html><head><meta charset=utf-8><title>Seam polygon picker</title>
<style>
 body{font-family:monospace;margin:12px;background:#222;color:#eee}
 canvas{border:1px solid #555;cursor:crosshair}
 button{font-family:monospace;margin:4px;padding:6px 10px}
 #out{width:900px;height:54px;background:#111;color:#0f0;font-size:13px}
 #lab{font-size:16px;margin:6px 0}
</style></head><body>
<h3>Outline the WHOLE seam (click vertices). Undo/Close/Reset. Prev/Next (or arrows)
to check the polygon covers the seam in every pass. Copy the bottom line to chat.</h3>
<div id=lab></div>
<div>
 <button onclick=prev()>&larr; Prev</button><button onclick=next_()>Next &rarr;</button>
 <button onclick=undo()>Undo pt</button><button onclick=closep()>Close polygon</button>
 <button onclick=reset()>Reset</button>
 <span> pts: <b id=npts>0</b>  closed: <b id=cl>no</b></span>
</div>
<canvas id=c></canvas>
<div><textarea id=out readonly></textarea></div>
<script>
const IMGS=__IMGS__, DW=1000; let scale=1,cur=0,pts=[],closed=false;
const c=document.getElementById('c'),ctx=c.getContext('2d'),im=new Image();
function load(){ im.onload=()=>{scale=DW/im.naturalWidth;c.width=DW;c.height=im.naturalHeight*scale;draw();};
  im.src=IMGS[cur].data; document.getElementById('lab').textContent=IMGS[cur].label+'  (frame '+(cur+1)+'/12)';}
function draw(){ ctx.drawImage(im,0,0,c.width,c.height);
  ctx.lineWidth=2;ctx.strokeStyle='#f00';ctx.fillStyle='#ff0';
  if(pts.length){ctx.beginPath();ctx.moveTo(pts[0][0]*scale,pts[0][1]*scale);
   for(let i=1;i<pts.length;i++)ctx.lineTo(pts[i][0]*scale,pts[i][1]*scale);
   if(closed)ctx.closePath();ctx.stroke();}
  for(const p of pts){ctx.beginPath();ctx.arc(p[0]*scale,p[1]*scale,4,0,7);ctx.fill();}
  document.getElementById('npts').textContent=pts.length;
  document.getElementById('cl').textContent=closed?'yes':'no';
  document.getElementById('out').value=(closed&&pts.length>=3)?
    'POLY_1280x720 = '+JSON.stringify(pts):'(click vertices, then Close polygon)';}
c.onclick=e=>{ if(closed)return; const r=c.getBoundingClientRect();
  pts.push([Math.round((e.clientX-r.left)/scale),Math.round((e.clientY-r.top)/scale)]);draw();};
function undo(){pts.pop();closed=false;draw();}
function closep(){if(pts.length>=3)closed=true;draw();}
function reset(){pts=[];closed=false;draw();}
function prev(){cur=(cur+11)%12;load();} function next_(){cur=(cur+1)%12;load();}
document.onkeydown=e=>{if(e.key==='ArrowLeft')prev();if(e.key==='ArrowRight')next_();};
load();
</script></body></html>"""
html = html.replace("__IMGS__", json.dumps(imgs))
outp = OUT / "seam_polygon_picker.html"
outp.write_text(html)
print("wrote", outp, f"({outp.stat().st_size/1e6:.1f} MB)")
