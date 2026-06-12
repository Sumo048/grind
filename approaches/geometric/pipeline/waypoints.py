"""Emit + validate waypoint JSON per CONTRACT.md (frozen schema 1.0)."""

from __future__ import annotations

import json

import numpy as np

from .cloud import ObjectFrame
from .coverage import MIN_WP_SCORE, Waypoint
from .segment import occupied_area_m2


def build_document(wps: list[Waypoint], frame: ObjectFrame, pass_id: str,
                   session: str, tau: float, n_clusters: int,
                   flagged_area_fraction: float) -> dict:
    raw = np.array([max(w.roughness, MIN_WP_SCORE) for w in wps])
    dwell = raw / raw.mean() if len(raw) else raw
    return {
        "schema_version": "1.0",
        "approach": "geometric",
        "source_pass": pass_id,
        "source_session": session,
        "frame": {
            "name": "object",
            "base_frame": "ur20_base",
            "T_base_object": {
                "origin_m": frame.origin.tolist(),
                "x_axis": frame.x_axis.tolist(),
                "y_axis": frame.y_axis.tolist(),
                "z_axis": frame.z_axis.tolist(),
            },
        },
        "roughness": {
            "definition": ("per-point geometric roughness: combined local normal "
                           "variance + local quadric residual "
                           "(see approaches/geometric/reports/)"),
            "units": ("dimensionless (robust z vs frozen pass_00 calibration); "
                      "raw components in reports/02_roughness.md"),
            "threshold_used": tau,
        },
        "dwell": {
            "definition": ("dwell_weight is dimensionless, proportional to local "
                           "roughness, normalized so the mean over all waypoints "
                           "in this file is 1.0"),
            "usage": ("controller multiplies its nominal per-waypoint dwell time "
                      "by dwell_weight"),
        },
        "stats": {
            "n_waypoints": len(wps),
            "n_clusters": n_clusters,
            "flagged_area_fraction": flagged_area_fraction,
        },
        "waypoints": [
            {
                "order": i,
                "position_m": [float(x) for x in w.position],
                "normal": [float(x) for x in w.normal],
                "cluster_id": int(w.cluster_id),
                "roughness": float(w.roughness),
                "dwell_weight": float(dwell[i]),
            }
            for i, w in enumerate(wps)
        ],
    }


def validate(doc: dict) -> list[str]:
    """Check the CONTRACT.md guarantees; returns list of violations."""
    errs = []
    wps = doc["waypoints"]
    if [w["order"] for w in wps] != list(range(len(wps))):
        errs.append("order not dense 0..n-1")
    seen, prev = set(), None
    for w in wps:
        c = w["cluster_id"]
        if c != prev and c in seen:
            errs.append(f"cluster {c} interleaved")
            break
        seen.add(c)
        prev = c
    for w in wps:
        v = np.array(w["position_m"] + w["normal"] +
                     [w["roughness"], w["dwell_weight"]])
        if not np.all(np.isfinite(v)):
            errs.append(f"non-finite values at order {w['order']}")
            break
        n = np.array(w["normal"])
        if abs(np.linalg.norm(n) - 1) > 1e-6:
            errs.append(f"non-unit normal at order {w['order']}")
            break
        if n[2] <= 0:
            errs.append(f"normal not +z oriented at order {w['order']}")
            break
        if w["dwell_weight"] <= 0:
            errs.append(f"non-positive dwell at order {w['order']}")
            break
    if wps:
        mean_dwell = float(np.mean([w["dwell_weight"] for w in wps]))
        if abs(mean_dwell - 1.0) > 1e-6:
            errs.append(f"mean dwell {mean_dwell} != 1.0")
    return errs


def write(doc: dict, path: str) -> None:
    errs = validate(doc)
    if errs:
        raise ValueError(f"contract violations: {errs}")
    with open(path, "w") as f:
        json.dump(doc, f, indent=1, allow_nan=False)


def flagged_area_fraction(pts_obj: np.ndarray, labels: np.ndarray) -> float:
    total = occupied_area_m2(pts_obj[:, :2])
    fl = occupied_area_m2(pts_obj[labels >= 0, :2])
    return fl / total if total > 0 else 0.0
