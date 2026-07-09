"""PHASE 1 (STOP GATE 1): patchify a sample of the Sandpaper WTB images per the
grind patch schema, and emit a single self-contained interactive HTML viewer so the
signal (does texture look progressively finer rough->fine?) can be eyeballed BEFORE
the full dataset is materialized.

Does NOT write the final NPZ dataset or any docs. Output: reports/sandpaper_patch_preview.html
plus a small json of the config/stats.

Run:  nice -n 10 .venv/bin/python approaches/visual_grind_grading/sandpaper/sp1_patchify_preview.py
"""
from __future__ import annotations

import base64
import json
from pathlib import Path

import cv2
import numpy as np

import sp_common as C

OUT_HTML = C.ROOT / "reports/sandpaper_patch_preview.html"
OUT_JSON = C.ROOT / "reports/sandpaper_patch_preview.json"

PREVIEW_IMGS_PER_GRIT = 6      # span the 3 height bands (2 per band)
GALLERY_CAP = 40               # patches embedded per grit
VIEW = 128                     # display patch px
SCHEMA_H, SCHEMA_W = 20, 41    # grind native seam-band shape (for texture-survival strip)
OVERLAY_W = 560                # source-overlay display width


def b64(bgr, ext=".jpg", q=88):
    enc = [int(cv2.IMWRITE_JPEG_QUALITY), q] if ext == ".jpg" else []
    ok, buf = cv2.imencode(ext, bgr, enc)
    return "data:image/{};base64,{}".format("jpeg" if ext == ".jpg" else "png",
                                            base64.b64encode(buf).decode())


def band_of(idx1, n):  # 1-based image index -> band 0/1/2 (57 = 3 bands of 19)
    per = max(1, round(n / 3))
    return min(2, (idx1 - 1) // per)


def pick_preview(paths):
    """2 images per band, spread."""
    n = len(paths)
    by_band = {0: [], 1: [], 2: []}
    for i, p in enumerate(paths):
        by_band[band_of(i + 1, n)].append((i, p))
    sel = []
    for b in (0, 1, 2):
        grp = by_band[b]
        if grp:
            for k in (len(grp) // 3, 2 * len(grp) // 3):
                sel.append(grp[min(k, len(grp) - 1)])
    # de-dup, keep order
    seen, out = set(), []
    for i, p in sel:
        if i not in seen:
            seen.add(i); out.append((i, p))
    return out


def process_grit(grit):
    paths = C.img_paths(grit)
    ra, sq = C.grit_ra(grit)
    prev = pick_preview(paths)
    kept, overlays = [], []
    n_cand = n_low = n_dark = 0
    for rank, (idx, path) in enumerate(prev):
        bgr = cv2.imread(path)
        if bgr is None:
            continue
        h, w = bgr.shape[:2]
        ymask = C.yellow_mask(bgr)
        coords = C.tile_coords(w, h)
        # overlay (downsample source, draw grid)
        scale = OVERLAY_W / w
        ov = cv2.resize(bgr, (OVERLAY_W, int(h * scale)), interpolation=cv2.INTER_AREA)
        img_kept = []
        for (x, y) in coords:
            n_cand += 1
            mc = ymask[y:y + C.NATIVE_PATCH, x:x + C.NATIVE_PATCH]
            bc = bgr[y:y + C.NATIVE_PATCH, x:x + C.NATIVE_PATCH]
            yf = float(mc.mean())
            keep = yf >= C.YELLOW_FRAC_KEEP
            v = float(cv2.cvtColor(bc, cv2.COLOR_BGR2HSV)[..., 2].mean()) if keep else 0.0
            if keep and not (C.V_LO <= v <= C.V_HI):
                keep = False; n_dark += 1
            elif not keep:
                n_low += 1
            col = (60, 200, 60) if keep else (60, 60, 220)
            p0 = (int(x * scale), int(y * scale))
            p1 = (int((x + C.NATIVE_PATCH) * scale), int((y + C.NATIVE_PATCH) * scale))
            cv2.rectangle(ov, p0, p1, col, 1)
            if keep:
                img_kept.append(dict(x=x, y=y, yf=round(yf, 3), v=round(v, 1),
                                     src=Path(path).name,
                                     view=cv2.resize(bc, (VIEW, VIEW), interpolation=cv2.INTER_AREA),
                                     schema=cv2.resize(bc, (SCHEMA_W, SCHEMA_H), interpolation=cv2.INTER_AREA)))
        overlays.append(dict(src=Path(path).name, band=band_of(idx + 1, len(paths)),
                             n_kept=len(img_kept), n_cand=len(coords), b64=b64(ov)))
        kept.extend(img_kept)
    # mean patch (schema shape) over kept
    meanp = None
    if kept:
        meanp = np.mean([k["schema"].astype(np.float32) for k in kept], 0).astype(np.uint8)
        meanp = cv2.resize(meanp, (VIEW, VIEW // 2), interpolation=cv2.INTER_NEAREST)
    # representative = kept patch nearest image center of the mid-band overlay
    rep = kept[len(kept) // 2]["view"] if kept else None
    return dict(grit=grit, ord=C.ORD[grit], ra=ra, sq=sq, n_img=len(paths),
                n_cand=n_cand, n_kept=len(kept), n_low=n_low, n_dark=n_dark,
                overlays=overlays, kept=kept, meanp=meanp, rep=rep)


def render(results):
    ra_vals = [r["ra"] for r in results if not np.isnan(r["ra"])]
    css = """
    body{font-family:-apple-system,Segoe UI,Roboto,sans-serif;margin:0;background:#12141a;color:#e6e8ee}
    header{padding:18px 24px;background:#1b1e27;border-bottom:1px solid #2b2f3a}
    h1{margin:0 0 4px;font-size:20px} .sub{color:#9aa0ad;font-size:13px}
    .wrap{padding:18px 24px;max-width:1500px;margin:0 auto}
    table{border-collapse:collapse;font-size:13px;margin:8px 0} td,th{border:1px solid #2b2f3a;padding:4px 10px;text-align:center}
    th{background:#232733} .flag{color:#ffcf6b}
    .bar{display:flex;gap:6px;flex-wrap:wrap;margin:14px 0}
    button{background:#232733;color:#cfd3dc;border:1px solid #363b48;padding:7px 13px;border-radius:6px;cursor:pointer;font-size:13px}
    button.active{background:#3a6df0;color:#fff;border-color:#3a6df0}
    .prog{display:flex;gap:2px;align-items:flex-end;overflow-x:auto;padding:10px 0;background:#0e1015;border-radius:8px}
    .prog figure{margin:0;text-align:center} .prog img{width:150px;height:150px;object-fit:cover;border:1px solid #2b2f3a;display:block}
    .prog figcaption{font-size:11px;color:#9aa0ad;padding:3px} .prog .ra{color:#7fd1ff}
    section.grit{display:none;margin-top:16px} section.grit.show{display:block}
    .h2{font-size:16px;margin:18px 0 8px;border-left:3px solid #3a6df0;padding-left:8px}
    .ovs{display:flex;gap:14px;flex-wrap:wrap} .ovs figure{margin:0} .ovs img{max-width:100%;border:1px solid #2b2f3a}
    .ovs figcaption{font-size:11px;color:#9aa0ad}
    .gal{display:flex;flex-wrap:wrap;gap:4px;margin-top:6px}
    .gal .p{position:relative} .gal img{width:96px;height:96px;object-fit:cover;border:1px solid #2b2f3a;display:block}
    .gal .p:hover .tip{display:block}
    .tip{display:none;position:absolute;bottom:100%;left:0;background:#000;color:#fff;font-size:10px;padding:4px 6px;border-radius:4px;white-space:nowrap;z-index:9}
    .schema{display:flex;flex-wrap:wrap;gap:3px;margin-top:6px}
    .schema img{width:82px;height:40px;image-rendering:pixelated;border:1px solid #2b2f3a}
    .drop{color:#ff8a8a} .keep{color:#84e29a} .legend{font-size:12px;color:#9aa0ad;margin:6px 0}
    code{background:#232733;padding:1px 5px;border-radius:4px;color:#a9e6c0}
    """
    # progression strip: representative patch per grit rough->fine
    prog = "".join(
        f'<figure><img src="{r["rep"]}"><figcaption>{r["grit"]} · ord {r["ord"]}<br>'
        f'<span class="ra">Ra {"n/a" if np.isnan(r["ra"]) else f"{r['ra']:.0f}um"}</span></figcaption></figure>'
        for r in results)
    # ordinal/Ra table
    rows = "".join(
        f'<tr><td>{r["grit"]}</td><td>{r["ord"]}</td>'
        f'<td>{"—" if np.isnan(r["ra"]) else f"{r['ra']:.1f}"}</td>'
        f'<td>{"—" if np.isnan(r["sq"]) else f"{r['sq']:.1f}"}</td>'
        f'<td>{r["n_img"]}</td><td>{r["n_cand"]}</td>'
        f'<td class="keep">{r["n_kept"]}</td>'
        f'<td class="drop">{r["n_low"]}</td><td class="drop">{r["n_dark"]}</td></tr>'
        for r in results)
    # per-grit sections
    secs = []
    for r in results:
        ovs = "".join(
            f'<figure><img src="{o["b64"]}"><figcaption>{o["src"]} · band {o["band"]} · '
            f'kept {o["n_kept"]}/{o["n_cand"]}</figcaption></figure>' for o in r["overlays"])
        step = max(1, len(r["kept"]) // GALLERY_CAP)
        sample = r["kept"][::step][:GALLERY_CAP]
        gal = "".join(
            f'<div class="p"><img src="{b64(k["view"])}">'
            f'<span class="tip">{r["grit"]} ord{r["ord"]} Ra{"n/a" if np.isnan(r["ra"]) else f"{r['ra']:.0f}"} · '
            f'{k["src"]} · xy({k["x"]},{k["y"]}) yf{k["yf"]} V{k["v"]}</span></div>' for k in sample)
        schema = "".join(f'<img src="{b64(k["schema"], ".png")}">' for k in sample[:24])
        mean_html = f'<img src="{b64(r["meanp"], ".png")}" style="width:150px;height:75px;border:1px solid #2b2f3a">' if r["meanp"] is not None else ""
        secs.append(f"""
        <section class="grit" data-grit="{r['grit']}">
          <div class="h2">{r['grit']} — ordinal {r['ord']} — Ra {"n/a (no CSV)" if np.isnan(r['ra']) else f"{r['ra']:.1f} um"} · Sq {"n/a" if np.isnan(r['sq']) else f"{r['sq']:.1f} um"}</div>
          <div class="legend">Kept <span class="keep">{r['n_kept']}</span> · dropped low-yellow <span class="drop">{r['n_low']}</span> · dropped shadow/blown <span class="drop">{r['n_dark']}</span> · of {r['n_cand']} candidates (from {len(r['overlays'])} preview images). Mean patch: {mean_html}</div>
          <div class="h2" style="border-color:#5a5">Where patches come from (green=kept, red=dropped)</div>
          <div class="ovs">{ovs}</div>
          <div class="h2" style="border-color:#5a5">Kept patches (hover = metadata)</div>
          <div class="gal">{gal}</div>
          <div class="h2" style="border-color:#a76">Same patches at grind schema shape (20x41) — does texture survive the target tensor?</div>
          <div class="schema">{schema}</div>
        </section>""")
    body = f"""
    <header>
      <h1>Sandpaper WTB &rarr; grind patch schema — Phase 1 preview (STOP GATE 1)</h1>
      <div class="sub">7 grits · ordinal = fineness rank (higher = finer/smoother, matches grind pass polarity) ·
      real Ra ground truth (HIROX, plane-detrended) · patch {C.NATIVE_PATCH}px native, stride {C.STRIDE}px ·
      keep if &ge;{int(C.YELLOW_FRAC_KEEP*100)}% yellow-sample &amp; not shadow/blown.</div>
    </header>
    <div class="wrap">
      <p class="flag">&#9873; FLAG (decide at gate): (1) source images are 8688&times;5792 (~6.8&times; the grind 1280&times;720),
      so native 20&times;41 is a meaningless speck — patches are tiled at {C.NATIVE_PATCH}px native to keep grit texture.
      See the "20&times;41 schema shape" strip in each section to judge whether the target tensor keeps the signal.
      (2) 7 grits vs grind's 6-pass range. (3) P80 has NO Ra CSV (ordinal only).</p>

      <div class="h2">Progression — representative patch per grit, rough &rarr; fine (the whole point: does it look progressively finer?)</div>
      <div class="prog">{prog}</div>

      <table>
        <tr><th>grit</th><th>ordinal</th><th>Ra (um)</th><th>Sq (um)</th><th>#imgs</th><th>#cand</th><th>#kept</th><th>drop low-yel</th><th>drop shadow</th></tr>
        {rows}
      </table>
      <div class="legend">Ra decreases as grit gets finer (rough P40 &rarr; fine P240). "cand/kept" are from {PREVIEW_IMGS_PER_GRIT} preview images/grit; full set = ~57 imgs/grit (materialized in Phase 2).</div>

      <div class="bar">
        <button data-f="__all" class="active">All grits</button>
        {"".join(f'<button data-f="{r["grit"]}">{r["grit"]} (ord {r["ord"]})</button>' for r in results)}
      </div>
      {"".join(secs)}
    </div>
    <script>
    const btns=[...document.querySelectorAll('.bar button')],secs=[...document.querySelectorAll('section.grit')];
    function show(f){{btns.forEach(b=>b.classList.toggle('active',b.dataset.f===f));
      secs.forEach(s=>s.classList.toggle('show',f==='__all'||s.dataset.grit===f));}}
    btns.forEach(b=>b.onclick=()=>show(b.dataset.f)); show('__all');
    </script>"""
    html = f"<!doctype html><html><head><meta charset='utf-8'><title>Sandpaper patch preview</title><style>{css}</style></head><body>{body}</body></html>"
    OUT_HTML.write_text(html)


def main():
    print(f"patch={C.NATIVE_PATCH} stride={C.STRIDE} keep>={C.YELLOW_FRAC_KEEP} preview_imgs/grit={PREVIEW_IMGS_PER_GRIT}")
    results = []
    for g in C.GRITS:
        r = process_grit(g)
        print(f"{g:5s} ord{r['ord']} Ra={r['ra']:.1f} kept={r['n_kept']}/{r['n_cand']} "
              f"(drop low-yel {r['n_low']}, shadow {r['n_dark']}) over {len(r['overlays'])} imgs")
        results.append(r)
    render(results)
    stats = [dict(grit=r["grit"], ord=r["ord"], ra=r["ra"], sq=r["sq"], n_img=r["n_img"],
                  n_cand=r["n_cand"], n_kept=r["n_kept"], n_low=r["n_low"], n_dark=r["n_dark"])
             for r in results]
    OUT_JSON.write_text(json.dumps(dict(
        config=dict(native_patch=C.NATIVE_PATCH, stride=C.STRIDE, yellow_frac_keep=C.YELLOW_FRAC_KEEP,
                    schema_shape=[SCHEMA_H, SCHEMA_W], preview_imgs_per_grit=PREVIEW_IMGS_PER_GRIT),
        grits=stats), indent=2))
    kb = OUT_HTML.stat().st_size / 1024
    print(f"\nwrote {OUT_HTML}  ({kb:.0f} KB)\nwrote {OUT_JSON}")


if __name__ == "__main__":
    main()
