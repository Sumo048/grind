"""UR20 forward kinematics (standard DH) + calibration against recorded ee_pose.

DH parameters source: Universal Robots, "DH parameters for calculations of
kinematics and dynamics", UR20 column
(https://www.universal-robots.com/articles/ur/application-installation/
 dh-parameters-for-calculations-of-kinematics-and-dynamics/):
    d  = [0.2363, 0, 0, 0.2010, 0.1593, 0.1543]   (m)
    a  = [0, -0.8620, -0.7287, 0, 0, 0]           (m)
    alpha = [pi/2, 0, 0, pi/2, -pi/2, 0]
Joint order: shoulder_pan, shoulder_lift, elbow, wrist_1, wrist_2, wrist_3
(grind.io_mcap.UR20_JOINT_ORDER).

FK output frame: UR "base" convention (z up, rotated pi about z relative to the
ROS base_link). The recorded /ur20/ee_pose lives in `ur20_mount_point`, whose
tf_static to ur20_base_link is identity and base_link->base is Rz(pi) (verified
in the bags). The flange->TCP transform actually used by the controller is
recovered empirically by `calibrate_tcp`.
"""

from __future__ import annotations

import numpy as np

UR20_D = np.array([0.2363, 0.0, 0.0, 0.2010, 0.1593, 0.1543])
UR20_A = np.array([0.0, -0.8620, -0.7287, 0.0, 0.0, 0.0])
UR20_ALPHA = np.array([np.pi / 2, 0.0, 0.0, np.pi / 2, -np.pi / 2, 0.0])


def dh_T(theta: float, d: float, a: float, alpha: float) -> np.ndarray:
    ct, st = np.cos(theta), np.sin(theta)
    ca, sa = np.cos(alpha), np.sin(alpha)
    return np.array([
        [ct, -st * ca,  st * sa, a * ct],
        [st,  ct * ca, -ct * sa, a * st],
        [0.0,      sa,       ca,      d],
        [0.0,     0.0,      0.0,    1.0],
    ])


def fk_flange(q: np.ndarray) -> np.ndarray:
    """q: (6,) joint angles in chain order -> 4x4 T_base_flange (UR base frame)."""
    T = np.eye(4)
    for i in range(6):
        T = T @ dh_T(q[i], UR20_D[i], UR20_A[i], UR20_ALPHA[i])
    return T


def fk_flange_batch(qs: np.ndarray) -> np.ndarray:
    return np.stack([fk_flange(q) for q in qs])


# ---------------------------------------------------------------- transforms

def quat_to_R(q: np.ndarray) -> np.ndarray:
    x, y, z, w = q
    n = x * x + y * y + z * z + w * w
    s = 2.0 / n
    return np.array([
        [1 - s * (y * y + z * z), s * (x * y - z * w),     s * (x * z + y * w)],
        [s * (x * y + z * w),     1 - s * (x * x + z * z), s * (y * z - x * w)],
        [s * (x * z - y * w),     s * (y * z + x * w),     1 - s * (x * x + y * y)],
    ])


def pose_to_T(pos: np.ndarray, quat: np.ndarray) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = quat_to_R(quat)
    T[:3, 3] = pos
    return T


def R_to_rotvec(R: np.ndarray) -> np.ndarray:
    from scipy.spatial.transform import Rotation
    return Rotation.from_matrix(R).as_rotvec()


def mean_SO3(Rs: np.ndarray) -> np.ndarray:
    """Chordal mean of rotation matrices via SVD projection."""
    M = Rs.mean(axis=0)
    U, _, Vt = np.linalg.svd(M)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1
        R = U @ Vt
    return R


ROTZ_PI = np.array([[-1.0, 0, 0, 0], [0, -1.0, 0, 0], [0, 0, 1.0, 0], [0, 0, 0, 1.0]])


def calibrate_tcp(qs: np.ndarray, ee_pos: np.ndarray, ee_quat: np.ndarray,
                  T_mount_base: np.ndarray = ROTZ_PI) -> dict:
    """Recover the constant flange->TCP transform the controller applied.

    Model: T_mount_ee(t) = T_mount_base @ FK(q(t)) @ T_flange_tcp
    With T_mount_base fixed to Rz(pi) (tf_static: mount_point->base_link is
    identity; base_link->base is Rz(pi)), solve T_flange_tcp per sample and
    average. Residual spread measures model validity.
    """
    Bs = []
    for q, p, quat in zip(qs, ee_pos, ee_quat):
        T_fk = T_mount_base @ fk_flange(q)
        T_ee = pose_to_T(p, quat)
        Bs.append(np.linalg.inv(T_fk) @ T_ee)
    Bs = np.stack(Bs)
    t_mean = Bs[:, :3, 3].mean(axis=0)
    t_std = Bs[:, :3, 3].std(axis=0)
    R_mean = mean_SO3(Bs[:, :3, :3])
    # rotation residuals: geodesic angle to mean
    ang = []
    for B in Bs:
        dR = R_mean.T @ B[:3, :3]
        ang.append(np.arccos(np.clip((np.trace(dR) - 1) / 2, -1, 1)))
    T = np.eye(4)
    T[:3, :3] = R_mean
    T[:3, 3] = t_mean
    return {
        "T_flange_tcp": T,
        "trans_std_m": t_std,
        "rot_resid_rad_mean": float(np.mean(ang)),
        "rot_resid_rad_max": float(np.max(ang)),
        "n": len(Bs),
    }


# ---------------------------------------------------------------- resampling

def slerp(q0: np.ndarray, q1: np.ndarray, u: float) -> np.ndarray:
    d = float(np.dot(q0, q1))
    if d < 0:
        q1, d = -q1, -d
    if d > 0.9995:
        out = q0 + u * (q1 - q0)
        return out / np.linalg.norm(out)
    th = np.arccos(np.clip(d, -1, 1))
    return (np.sin((1 - u) * th) * q0 + np.sin(u * th) * q1) / np.sin(th)


def resample_pose(t_src: np.ndarray, pos: np.ndarray, quat: np.ndarray,
                  t_dst: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Linear position interp + slerp at t_dst (ns). t_dst clipped to source span."""
    t_dst = np.clip(t_dst, t_src[0], t_src[-1])
    idx = np.searchsorted(t_src, t_dst, side="right") - 1
    idx = np.clip(idx, 0, len(t_src) - 2)
    u = (t_dst - t_src[idx]) / np.maximum(t_src[idx + 1] - t_src[idx], 1)
    pos_out = pos[idx] + (pos[idx + 1] - pos[idx]) * u[:, None]
    quat_out = np.stack([slerp(quat[i], quat[i + 1], float(ui))
                         for i, ui in zip(idx, u)])
    return pos_out, quat_out
