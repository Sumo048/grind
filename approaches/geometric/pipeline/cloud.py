"""Load per-pass contact point clouds from the frozen surface dataset.

The only available "scan" of the workpiece is the grinder-tooltip contact
trajectory (tip_xyz) — TCP path scatter, NOT an independent surface scan
(reports/03_go_no_go.md §b). Everything downstream inherits that caveat:
"geometric roughness" here measures the height texture of the tool path over
the surface, contaminated by FK noise (sub-mm) and tool-path variation.

All geometry is expressed in the OBJECT frame defined in CONTRACT.md:
x = canonical u_axis, y = canonical v_axis, z = canonical normal,
origin = canonical origin (all from surface_dataset.zarr/canonical attrs).
"""

from __future__ import annotations

import dataclasses

import numpy as np
import zarr

ZARR_PATH = "data/processed/surface_dataset.zarr"
PASSES = ("pass_00", "pass_01", "pass_02")


@dataclasses.dataclass
class ObjectFrame:
    origin: np.ndarray   # (3,) in ur20_base
    x_axis: np.ndarray   # (3,) = canonical u_axis
    y_axis: np.ndarray   # (3,) = canonical v_axis
    z_axis: np.ndarray   # (3,) = canonical normal
    patch_m: float
    uv_min: np.ndarray   # (2,) patch-grid origin in (u, v)

    @property
    def rotation(self) -> np.ndarray:
        """Columns are object axes in base frame: p_base = origin + R @ p_obj."""
        return np.stack([self.x_axis, self.y_axis, self.z_axis], axis=1)

    def to_object(self, pts_base: np.ndarray) -> np.ndarray:
        return (pts_base - self.origin) @ self.rotation

    def patch_ids(self, pts_obj: np.ndarray) -> np.ndarray:
        """(iu, iv) patch indices matching the shared layer's grid."""
        return np.floor((pts_obj[:, :2] - self.uv_min) / self.patch_m).astype(np.int64)


@dataclasses.dataclass
class PassCloud:
    pass_id: str
    session: str
    pts_obj: np.ndarray        # (N, 3) object frame, contact samples only
    t: np.ndarray              # (N,) s
    label_roughness: np.ndarray  # (N,) force-roughness label (N²·s/m²)
    unstable: np.ndarray       # (N,) bool — label unreliable there
    patch_ids: np.ndarray      # (N, 2) iu, iv
    frame: ObjectFrame

    @property
    def n(self) -> int:
        return len(self.pts_obj)


def load_frame(root: zarr.Group) -> ObjectFrame:
    a = root["canonical"].attrs
    return ObjectFrame(
        origin=np.asarray(a["origin"], float),
        x_axis=np.asarray(a["u_axis"], float),
        y_axis=np.asarray(a["v_axis"], float),
        z_axis=np.asarray(a["normal"], float),
        patch_m=float(a["patch_m"]),
        uv_min=np.asarray(a["uv_min"], float),
    )


def load_pass(pass_id: str, zarr_path: str = ZARR_PATH) -> PassCloud:
    root = zarr.open_group(zarr_path, mode="r")
    frame = load_frame(root)
    g = root[pass_id]
    pts_obj = frame.to_object(np.asarray(g["tip_xyz"]))
    return PassCloud(
        pass_id=pass_id,
        session=str(g.attrs["session"]),
        pts_obj=pts_obj,
        t=np.asarray(g["t"]),
        label_roughness=np.asarray(g["roughness"]),
        unstable=np.asarray(g["unstable"]).astype(bool),
        patch_ids=frame.patch_ids(pts_obj),
        frame=frame,
    )


def load_patches(pass_id: str, zarr_path: str = ZARR_PATH) -> dict[str, np.ndarray]:
    """Shared layer's per-patch table (ground-truth side of the evaluation)."""
    root = zarr.open_group(zarr_path, mode="r")
    pa = root[pass_id]["patches"]
    return {k: np.asarray(pa[k]) for k in pa.array_keys()}
