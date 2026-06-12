"""Typed, streaming extractors for the grinding bags.

Each extractor walks the mcap once and returns numpy arrays. Payloads are
decoded one message at a time; nothing but the output arrays is accumulated.

Timestamps: robot topics carry header stamps consistent with mcap log_time,
but the cam_watch camera clock is ~+1195 s off (see reports/01_bag_audit.md).
We therefore key EVERYTHING on mcap log_time (receive time) and keep header
stamps as auxiliary columns where present.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Callable, Iterator

import numpy as np
from mcap.reader import make_reader
from mcap_ros2.decoder import DecoderFactory

UR20_JOINT_ORDER = [  # kinematic chain order, base -> wrist
    "ur20_shoulder_pan_joint",
    "ur20_shoulder_lift_joint",
    "ur20_elbow_joint",
    "ur20_wrist_1_joint",
    "ur20_wrist_2_joint",
    "ur20_wrist_3_joint",
]


def iter_topic(session_dir: Path, topics: list[str]) -> Iterator[tuple[str, int, object]]:
    """Yield (topic, log_time_ns, decoded_msg) for all messages on `topics`."""
    for mc in sorted(session_dir.glob("*.mcap")):
        with open(mc, "rb") as f:
            reader = make_reader(f, decoder_factories=[DecoderFactory()])
            for _, channel, message, decoded in reader.iter_decoded_messages(topics=topics):
                yield channel.topic, message.log_time, decoded


def _stamp_ns(msg) -> int:
    s = msg.header.stamp
    return int(s.sec) * 1_000_000_000 + int(s.nanosec)


@dataclasses.dataclass
class WrenchStream:
    log_t: np.ndarray      # (n,) ns
    stamp_t: np.ndarray    # (n,) ns, header stamps
    wrench: np.ndarray     # (n, 6) fx fy fz tx ty tz, frame ur20_tool0_controller


@dataclasses.dataclass
class JointStream:
    log_t: np.ndarray
    stamp_t: np.ndarray
    q: np.ndarray          # (n, 6) in UR20_JOINT_ORDER
    qd: np.ndarray
    effort: np.ndarray


@dataclasses.dataclass
class PoseStream:
    log_t: np.ndarray
    stamp_t: np.ndarray
    pos: np.ndarray        # (n, 3)
    quat: np.ndarray       # (n, 4) x y z w, frame ur20_mount_point


@dataclasses.dataclass
class TwistStream:
    log_t: np.ndarray
    stamp_t: np.ndarray
    linear: np.ndarray     # (n, 3)
    angular: np.ndarray    # (n, 3)


@dataclasses.dataclass
class ImageStream:
    log_t: np.ndarray      # (n,) ns -- USE THIS for alignment (camera clock off)
    stamp_t: np.ndarray
    images: np.ndarray     # (n, H, W) or (n, H, W, 3)
    encoding: str
    frame_id: str


def read_wrench(session_dir: Path,
                topic: str = "/ur20/force_torque_sensor_broadcaster/wrench") -> WrenchStream:
    log_t, stamp_t, rows = [], [], []
    for _, t, m in iter_topic(session_dir, [topic]):
        log_t.append(t)
        stamp_t.append(_stamp_ns(m))
        w = m.wrench
        rows.append((w.force.x, w.force.y, w.force.z, w.torque.x, w.torque.y, w.torque.z))
    return WrenchStream(np.array(log_t), np.array(stamp_t), np.array(rows))


def read_joints(session_dir: Path, topic: str = "/ur20/joint_states") -> JointStream:
    log_t, stamp_t, qs, qds, effs = [], [], [], [], []
    order = None
    for _, t, m in iter_topic(session_dir, [topic]):
        if order is None:
            name_to_idx = {n: i for i, n in enumerate(m.name)}
            order = [name_to_idx[n] for n in UR20_JOINT_ORDER]  # name-based: bag order is alphabetical
        log_t.append(t)
        stamp_t.append(_stamp_ns(m))
        qs.append([m.position[i] for i in order])
        qds.append([m.velocity[i] for i in order])
        effs.append([m.effort[i] for i in order])
    return JointStream(np.array(log_t), np.array(stamp_t),
                       np.array(qs), np.array(qds), np.array(effs))


def read_pose(session_dir: Path, topic: str = "/ur20/ee_pose") -> PoseStream:
    log_t, stamp_t, pos, quat = [], [], [], []
    for _, t, m in iter_topic(session_dir, [topic]):
        log_t.append(t)
        stamp_t.append(_stamp_ns(m))
        p, o = m.pose.position, m.pose.orientation
        pos.append((p.x, p.y, p.z))
        quat.append((o.x, o.y, o.z, o.w))
    return PoseStream(np.array(log_t), np.array(stamp_t), np.array(pos), np.array(quat))


def read_twist(session_dir: Path, topic: str = "/ur20/ee_twist") -> TwistStream:
    log_t, stamp_t, lin, ang = [], [], [], []
    for _, t, m in iter_topic(session_dir, [topic]):
        log_t.append(t)
        stamp_t.append(_stamp_ns(m))
        tw = m.twist
        lin.append((tw.linear.x, tw.linear.y, tw.linear.z))
        ang.append((tw.angular.x, tw.angular.y, tw.angular.z))
    return TwistStream(np.array(log_t), np.array(stamp_t), np.array(lin), np.array(ang))


_DTYPES = {"mono8": (np.uint8, 1), "mono16": (np.uint16, 1), "rgb8": (np.uint8, 3)}


def read_images(session_dir: Path, topic: str) -> ImageStream | None:
    log_t, stamp_t, frames = [], [], []
    encoding = frame_id = None
    for _, t, m in iter_topic(session_dir, [topic]):
        encoding, frame_id = m.encoding, m.header.frame_id
        dtype, ch = _DTYPES[m.encoding]
        img = np.frombuffer(bytes(m.data), dtype=dtype)
        img = img.reshape((m.height, m.width, ch)).squeeze()
        log_t.append(t)
        stamp_t.append(_stamp_ns(m))
        frames.append(img)
    if not frames:
        return None
    return ImageStream(np.array(log_t), np.array(stamp_t), np.stack(frames), encoding, frame_id)


@dataclasses.dataclass
class AccelStream:
    log_t: np.ndarray
    stamp_t: np.ndarray
    linear: np.ndarray     # (n, 3) m/s^2, frame ur20_mount_point


def read_accel(session_dir: Path, topic: str = "/ur20/ee_accel") -> AccelStream:
    log_t, stamp_t, lin = [], [], []
    for _, t, m in iter_topic(session_dir, [topic]):
        log_t.append(t)
        stamp_t.append(_stamp_ns(m))
        a = m.accel.linear
        lin.append((a.x, a.y, a.z))
    return AccelStream(np.array(log_t), np.array(stamp_t), np.array(lin))


@dataclasses.dataclass
class AudioStream:
    chunk_log_t: np.ndarray    # (k,) ns, one per chunk
    samples: np.ndarray        # (k, frames_per_chunk, channels) int16
    sample_rate: int
    n_channels: int


def read_audio(session_dir: Path, topic: str = "/audio/raw") -> AudioStream | None:
    log_t, chunks = [], []
    sr = nch = None
    for _, t, m in iter_topic(session_dir, [topic]):
        sr, nch = int(m.sample_rate), int(m.number_of_channels)
        d = np.frombuffer(bytes(m.data), dtype=np.int16).reshape(-1, nch)
        log_t.append(t)
        chunks.append(d)
    if not chunks:
        return None
    return AudioStream(np.array(log_t), np.stack(chunks), sr, nch)


def read_camera_info(session_dir: Path, topic: str) -> dict | None:
    for _, t, m in iter_topic(session_dir, [topic]):
        return {
            "width": int(m.width), "height": int(m.height),
            "K": np.array(m.k).reshape(3, 3),
            "D": np.array(m.d),
            "P": np.array(m.p).reshape(3, 4),
            "R": np.array(m.r).reshape(3, 3),
            "frame_id": m.header.frame_id,
            "distortion_model": m.distortion_model,
        }
    return None


def read_tf_static(session_dir: Path) -> list[dict]:
    out = []
    for _, t, m in iter_topic(session_dir, ["/tf_static"]):
        for tr in m.transforms:
            tl, ro = tr.transform.translation, tr.transform.rotation
            out.append({
                "parent": tr.header.frame_id,
                "child": tr.child_frame_id,
                "xyz": (tl.x, tl.y, tl.z),
                "quat": (ro.x, ro.y, ro.z, ro.w),
            })
    return out


def read_extrinsics(session_dir: Path, topic: str) -> dict | None:
    """RealSense extrinsics msg: rotation (9, row-major) + translation (3)."""
    for _, t, m in iter_topic(session_dir, [topic]):
        return {"R": np.array(m.rotation).reshape(3, 3), "t": np.array(m.translation)}
    return None
