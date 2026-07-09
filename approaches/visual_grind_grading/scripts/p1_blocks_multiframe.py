"""Seam ROI -> overlapping square blocks along y, sampled over multiple usable
frames per pass. Honest replication: FRAMES are the independent unit (blocks from
one frame share its lighting). Reports usable-frame counts per pass and the
within-regime ordering with frames as the unit, seam vs same-shape table.

Caveat that no amount of sampling fixes: 1 session per pass, so pass index is
confounded with session-level nuisance. The within-regime test only removes the
big 0-5 vs 6-11 lighting/equipment step.
"""
from __future__ import annotations

import json
import importlib.util
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from grind.io_mcap import read_images  # noqa: E402

OUT = ROOT / "approaches/visual_grind_grading/outputs"
spec = importlib.util.spec_from_file_location("v2", Path(__file__).parent / "p0_confound_v2.py")
v2 = importlib.util.module_from_spec(spec); spec.loader.exec_module(v2)

SEAM = np.float32([[600, 409], [623, 410], [621, 520], [584, 515]])
TABLE = SEAM + np.float32([[230, 0]] * 4)
RW, RH = 90, 300
DST = np.float32([[0, 0], [RW, 0], [RW, RH], [0, RH]])
BLK, BSTRIDE = 90, 30                  # overlapping 90x90 squares along y
MAXF = 20                              # cap usable frames per pass


def warp(img, quad):
    return cv2.warpPerspective(img, cv2.getPerspectiveTransform(quad, DST), (RW, RH))


def usable(seamwarp) -> bool:
    g = cv2.cvtColor(seamwarp, cv2.COLOR_BGR2GRAY)
    b = seamwarp[..., 0].astype(int); r = seamwarp[..., 2].astype(int)
    dark = (g < 45).mean(); spark = (g > 250).mean()
    glow_core = ((b - r > 80) & (g > 180)).mean()
    return dark < 0.30 and spark < 0.05 and glow_core < 0.30


def blocks(warpimg):
    out = []
    for y0 in range(0, RH - BLK + 1, BSTRIDE):
        out.append(warpimg[y0:y0 + BLK, :, :])
    return out


def collect():
    summ = json.loads((ROOT / "data/processed/02_build_summary.json").read_text())
    sess = {r["pass"]: r["session"] for r in summ}
    rows = []         # (region, pass, frame_uid, block_id, feats)
    counts = {}
    for i in range(12):
        p = f"pass_{i:02d}"
        st = read_images(ROOT / "rosbags" / sess[p], "/cam_watch/color/image_raw")
        usable_idx = [j for j in range(len(st.log_t))
                      if usable(warp(cv2.cvtColor(st.images[j], cv2.COLOR_RGB2BGR), SEAM))]
        # spread the cap across the session
        if len(usable_idx) > MAXF:
            sel = np.linspace(0, len(usable_idx) - 1, MAXF).round().astype(int)
            usable_idx = [usable_idx[k] for k in sel]
        counts[p] = len(usable_idx)
        for j in usable_idx:
            bgr = cv2.cvtColor(st.images[j], cv2.COLOR_RGB2BGR)
            for rname, quad in (("seam", SEAM), ("table", TABLE)):
                w = warp(bgr, quad)
                for bid, blk in enumerate(blocks(w)):
                    rows.append((rname, i, f"{i}_{j}", bid, v2.patch_features(blk)))
    return rows, counts


def lopo_frames(rows, region, gset, idx):
    """Frame is the unit: average a frame's blocks, LOPO over passes, Spearman."""
    from collections import defaultdict
    acc = defaultdict(list); passof = {}
    for rn, pi, uid, bid, f in rows:
        if rn == region and pi in gset:
            acc[uid].append(f); passof[uid] = pi
    uids = list(acc); X = np.array([np.mean(acc[u], 0) for u in uids])[:, idx]
    passes = np.array([passof[u] for u in uids])
    from scipy.stats import spearmanr
    uniq = np.unique(passes); preds = np.full(len(uids), np.nan)
    if len(uniq) < 3:
        return np.nan, len(uids)
    for q in uniq:
        tr, te = passes != q, passes == q
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
        Xtr, Xte = (X[tr] - mu) / sd, (X[te] - mu) / sd
        A = Xtr.T @ Xtr + 10.0 * np.eye(Xtr.shape[1])
        w = np.linalg.solve(A, Xtr.T @ (passes[tr] - passes[tr].mean()))
        preds[te] = Xte @ w + passes[tr].mean()
    return spearmanr(preds, passes).statistic, len(uids)


def main():
    rows, counts = collect()
    print("usable frames per pass:", {k: counts[k] for k in sorted(counts)})
    groups = {"all(0-11)": set(range(12)), "early(0-5)": set(range(6)), "late(6-11)": set(range(6, 12))}
    sets = {"color": v2.COLOR_IDX, "texture": v2.TEX_IDX}
    print(f"\n{'region':7s} {'group':11s} {'set':8s} {'rho(frame-unit)':>16s} {'n_frames':>9s}")
    res = {"usable_frames": counts, "rho": {}}
    for region in ("seam", "table"):
        for gname, gset in groups.items():
            for sname, idx in sets.items():
                rho, n = lopo_frames(rows, region, gset, idx)
                res["rho"][f"{region}/{gname}/{sname}"] = None if np.isnan(rho) else round(float(rho), 3)
                print(f"{region:7s} {gname:11s} {sname:8s} {rho:>+16.3f} {n:>9d}")
        print()
    (OUT / "p1_blocks_multiframe_results.json").write_text(json.dumps(res, indent=2))
    print("wrote", OUT / "p1_blocks_multiframe_results.json")


if __name__ == "__main__":
    main()
