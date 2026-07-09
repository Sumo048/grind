"""PHASE 2: materialize the Sandpaper WTB patch dataset in the grind patch schema.

Output NPZ is a drop-in for scripts/shared_grading (SupCon p18/p23/p24, RNC p25,
native-overlap regression p21/p22): keys seam_X/P/U + plate_X/P/U with the same
dtypes/semantics. Patches are 64x64 (AREA-downsampled from 256px native tiles; Enc's
AdaptiveAvgPool2d makes the size a no-op edit). Extra aligned metadata arrays are added
alongside (consumers ignore unknown npz keys):
    <region>_Ra <region>_Sq <region>_angle <region>_band <region>_src
    <region>_x <region>_y <region>_grit <region>_isfoam
seam = sandpaper sample ; plate = styrofoam foam control (is_foam=True).

Ra: PER-GRIT (no image<->heightmap registration exists; 1 HIROX 1x10mm scan per grit
vs 57 DSLR photos). Broadcast to every patch of the grit. P80 = NaN.

Run:  nice -n 10 .venv/bin/python approaches/visual_grind_grading/sandpaper/sp2_build_npz.py
"""
from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

import sp_common as C

STORE = 64                        # stored patch side (px), square
SEAM_CAP_PER_IMG = 40             # cap sample patches per image (dense grid on ~uniform
                                  # sandpaper is redundant; keeps arr()->float ~grind-scale
                                  # so the loader doesn't OOM). ~15k total across 397 imgs.
FOAM_CAP_PER_IMG = 8              # cap foam control patches per image (easy negative)
OUT_NPZ = C.ROOT / "approaches/visual_grind_grading/sandpaper/sandpaper_patches_64.npz"
OUT_STATS = C.ROOT / "approaches/visual_grind_grading/sandpaper/sandpaper_patches_64_stats.json"


def _resize(crop):
    return cv2.resize(crop, (STORE, STORE), interpolation=cv2.INTER_AREA)  # AREA = box, no alias


def process_image(args):
    grit, path = args
    ordv = C.ORD[grit]
    ra, sq = _RA[grit]
    stem = Path(path).stem
    ab = C.angle_band(stem)
    bgr = cv2.imread(path)
    if bgr is None:
        return grit, [], []
    h, w = bgr.shape[:2]
    ym = C.yellow_mask(bgr)
    fm = C.foam_mask(bgr)
    coords = C.tile_coords(w, h)
    seam, foam = [], []
    for (x, y) in coords:
        bc = bgr[y:y + C.NATIVE_PATCH, x:x + C.NATIVE_PATCH]
        yc = ym[y:y + C.NATIVE_PATCH, x:x + C.NATIVE_PATCH]
        if yc.mean() >= C.YELLOW_FRAC_KEEP:
            if C.sample_clean(bc):                          # rejects blue-tape/foam/shadow
                seam.append((_resize(bc), x, y))
            continue                                        # near-yellow -> never foam control
        fc = fm[y:y + C.NATIVE_PATCH, x:x + C.NATIVE_PATCH]
        if fc.mean() >= C.YELLOW_FRAC_KEEP:                 # reuse same 0.70 coverage rule
            foam.append((_resize(bc), x, y))
    # cap per image (deterministic: evenly spaced across the grid)
    def cap(lst, k):
        if len(lst) <= k:
            return lst
        idx = np.linspace(0, len(lst) - 1, k).round().astype(int)
        return [lst[i] for i in idx]
    seam = cap(seam, SEAM_CAP_PER_IMG)
    foam = cap(foam, FOAM_CAP_PER_IMG)

    def pack(lst, isfoam):
        return [dict(X=X, grit=grit, ord=ordv, U=f"{ordv}_{stem}", ra=ra, sq=sq,
                     angle=ab["angle"], band=ab["band"], src=Path(path).name,
                     x=int(px), y=int(py), isfoam=isfoam) for (X, px, py) in lst]

    return grit, pack(seam, False), pack(foam, True)


def build(records, region):
    if not records:
        return {}
    X = np.stack([r["X"] for r in records]).astype(np.uint8)
    return {
        f"{region}_X": X,
        f"{region}_P": np.array([r["ord"] for r in records], np.int64),
        f"{region}_U": np.array([r["U"] for r in records]),
        f"{region}_Ra": np.array([r["ra"] for r in records], np.float32),
        f"{region}_Sq": np.array([r["sq"] for r in records], np.float32),
        f"{region}_angle": np.array([r["angle"] for r in records], np.int8),
        f"{region}_band": np.array([r["band"] for r in records], np.int8),
        f"{region}_src": np.array([r["src"] for r in records]),
        f"{region}_grit": np.array([r["grit"] for r in records]),
        f"{region}_x": np.array([r["x"] for r in records], np.int32),
        f"{region}_y": np.array([r["y"] for r in records], np.int32),
        f"{region}_isfoam": np.array([r["isfoam"] for r in records], bool),
    }


_RA = {}  # populated in main, read by workers via fork


def main():
    global _RA
    _RA = C.all_ra()
    tasks = [(g, p) for g in C.GRITS for p in C.img_paths(g)]
    print(f"images={len(tasks)}  patch=64 (AREA from {C.NATIVE_PATCH}px)  stride={C.STRIDE}")
    seam_all, foam_all = [], []
    with ProcessPoolExecutor(max_workers=4) as ex:
        for grit, seam, foam in ex.map(process_image, tasks):
            seam_all.extend(seam); foam_all.extend(foam)
    print(f"seam(sample)={len(seam_all)}  plate(foam)={len(foam_all)}")

    d = {}
    d.update(build(seam_all, "seam"))
    d.update(build(foam_all, "plate"))
    d["meta"] = json.dumps(dict(
        source="Sandpaper WTB benchmark (Mendeley hcgcnm269w)",
        schema="grind WIDE_PATCH_DATASET; drop-in for shared_grading (SupCon/RNC/native-overlap)",
        store_px=STORE, native_tile=C.NATIVE_PATCH, stride=C.STRIDE, downsample="INTER_AREA",
        keep_rule=(f">= {C.YELLOW_FRAC_KEEP} yellow-sample coverage, V in [{C.V_LO},{C.V_HI}], "
                   f"blue-tape < {C.BLUE_MAX} & foam < {C.FOAM_MAX} (purity gate)"),
        grit_to_ordinal=C.ORD, polarity="higher ordinal = finer = smoother = more-ground (matches grind)",
        ra="PER-GRIT (no image-heightmap registration); P80=NaN", ra_units="um",
        regions={"seam": "sandpaper sample", "plate": "styrofoam foam control (easy negative)"},
        angle_band_source="P80/180DegreePositions Initial.csv (rig identical across grits [INFERRED])"))
    np.savez_compressed(OUT_NPZ, **d)

    # ---- stats report ----
    def counts(records, key):
        out = {}
        for r in records:
            out[r[key]] = out.get(r[key], 0) + 1
        return out
    per_grit = counts(seam_all, "grit")
    per_angle = counts(seam_all, "angle")
    per_band = counts(seam_all, "band")
    ra_cov = {g: (None if np.isnan(_RA[g][0]) else round(_RA[g][0], 2)) for g in C.GRITS}
    stats = dict(
        seam_total=len(seam_all), foam_total=len(foam_all),
        per_grit={g: per_grit.get(g, 0) for g in C.GRITS},
        per_angle={int(k): per_angle[k] for k in sorted(per_angle)},
        per_band={int(k): per_band[k] for k in sorted(per_band)},
        ra_per_grit_um=ra_cov, ra_missing=["P80"],
        npz_mb=round(OUT_NPZ.stat().st_size / 1e6, 1))
    OUT_STATS.write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))
    print(f"\nwrote {OUT_NPZ} ({stats['npz_mb']} MB)\nwrote {OUT_STATS}")


if __name__ == "__main__":
    main()
