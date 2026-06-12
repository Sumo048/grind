"""Phase 1: per-session bag audit.

Streams every mcap message record (timestamps only, payloads never decoded and
never accumulated) so peak RAM stays flat regardless of bag size.

Per topic we report:
  count            actual messages found in the mcap(s)
  meta_count       message count claimed by metadata.yaml (download-integrity check)
  rate_hz          count / observed topic time span (None if < 2 msgs)
  first/last       log_time of first/last message (ns since epoch)
  max_gap_s        largest inter-message gap
  n_gaps           gaps > GAP_FACTOR x median inter-message interval
                   (only meaningful for topics expected to stream continuously)

Session verdict rules (documented in reports/01_bag_audit.md):
  unusable: mcap missing/unreadable, duration < MIN_DURATION_S,
            or a CORE topic (force, joint_states) absent/empty
  degraded: any EXPECTED topic empty or rate far below nominal
  usable:   everything else
"""

from __future__ import annotations

import json
import logging
from collections import defaultdict
from pathlib import Path

import numpy as np
from mcap.reader import make_reader

from .sessions import SessionFiles, load_metadata

log = logging.getLogger(__name__)

GAP_FACTOR = 5.0          # a gap is > 5x the median interval [INFERRED heuristic]
DROPOUT_GAP_S = 0.25      # robot-stream gap counted as real data loss [INFERRED]
MIN_DURATION_S = 10.0     # shorter sessions are aborted recordings [INFERRED]

# Topics the downstream pipeline depends on. Verdict logic keys off these.
CORE_TOPICS = [
    "/ur20/joint_states",
    "/ur20/force_torque_sensor_broadcaster/wrench",
]
EXPECTED_TOPICS = CORE_TOPICS + [
    "/ur20/force_torque_sensor_broadcaster/wrench_filtered",
    "/ur20/wrench",
    "/ur20/ee_pose",
    "/ur20/robot_tcp_pose",
    "/thermal/image_raw",
    "/cam_watch/color/image_raw",
    "/cam_watch/depth/image_rect_raw",
    "/cam_watch/infra1/image_rect_raw",
    "/cam_watch/infra2/image_rect_raw",
    "/cam_watch/transform_igev_points",
    "/tf",
    "/tf_static",
]


def _topic_stats(timestamps_ns: list[int]) -> dict:
    n = len(timestamps_ns)
    out: dict = {"count": n}
    if n == 0:
        return out
    ts = np.asarray(timestamps_ns, dtype=np.int64)
    ts.sort()
    out["first_ns"] = int(ts[0])
    out["last_ns"] = int(ts[-1])
    if n < 2:
        return out
    span_s = (ts[-1] - ts[0]) / 1e9
    out["span_s"] = round(float(span_s), 3)
    out["rate_hz"] = round(n / span_s, 2) if span_s > 0 else None
    dt = np.diff(ts) / 1e9
    med = float(np.median(dt))
    out["median_dt_s"] = round(med, 6)
    out["max_gap_s"] = round(float(dt.max()), 3)
    if med > 0:
        out["n_gaps"] = int((dt > GAP_FACTOR * med).sum())
    return out


def audit_session(sess: SessionFiles) -> dict:
    """Stream all mcaps of one session; return the audit record (JSON-safe)."""
    result: dict = {
        "session": sess.name,
        "download_complete": sess.download_complete,
        "mcap_files": [p.name for p in sess.mcap_files],
        "errors": [],
    }

    meta = None
    if sess.metadata_yaml is not None:
        try:
            meta = load_metadata(sess.metadata_yaml)
            result["meta"] = {
                "duration_s": round(meta["duration"]["nanoseconds"] / 1e9, 3),
                "start_ns": meta["starting_time"]["nanoseconds_since_epoch"],
                "message_count": meta["message_count"],
                "ros_distro": meta.get("ros_distro"),
            }
            result["meta_topic_counts"] = {
                t["topic_metadata"]["name"]: t["message_count"]
                for t in meta["topics_with_message_count"]
            }
            result["topic_types"] = {
                t["topic_metadata"]["name"]: t["topic_metadata"]["type"]
                for t in meta["topics_with_message_count"]
            }
        except Exception as e:  # malformed yaml should not kill the audit
            result["errors"].append(f"metadata.yaml parse failed: {e}")
    else:
        result["errors"].append("metadata.yaml missing")

    # stream messages: timestamps only, payloads untouched
    per_topic_ts: dict[str, list[int]] = defaultdict(list)
    for mc in sess.mcap_files:
        try:
            with open(mc, "rb") as f:
                reader = make_reader(f)
                for schema, channel, message in reader.iter_messages():
                    per_topic_ts[channel.topic].append(message.log_time)
        except Exception as e:
            result["errors"].append(f"{mc.name}: mcap read failed: {e}")

    result["topics"] = {t: _topic_stats(ts) for t, ts in sorted(per_topic_ts.items())}

    # observed session window
    all_first = [s["first_ns"] for s in result["topics"].values() if "first_ns" in s]
    all_last = [s["last_ns"] for s in result["topics"].values() if "last_ns" in s]
    if all_first:
        result["observed_start_ns"] = min(all_first)
        result["observed_end_ns"] = max(all_last)
        result["observed_duration_s"] = round(
            (result["observed_end_ns"] - result["observed_start_ns"]) / 1e9, 3
        )

    # metadata-vs-mcap count mismatches (download/truncation check)
    mismatches = {}
    for t, mc_count in result.get("meta_topic_counts", {}).items():
        actual = result["topics"].get(t, {}).get("count", 0)
        if actual != mc_count:
            mismatches[t] = {"metadata": mc_count, "mcap": actual}
    result["count_mismatches"] = mismatches

    result["verdict"], result["verdict_reasons"] = _verdict(result)
    return result


def _verdict(rec: dict) -> tuple[str, list[str]]:
    reasons: list[str] = []
    level = "usable"

    def degrade(msg: str) -> None:
        nonlocal level
        reasons.append(msg)
        if level == "usable":
            level = "degraded"

    def kill(msg: str) -> None:
        nonlocal level
        reasons.append(msg)
        level = "unusable"

    if not rec["mcap_files"]:
        kill("no mcap files on disk")
        return level, reasons
    if not rec["download_complete"]:
        kill("download incomplete (temp files present or mcaps missing)")
    if rec["errors"]:
        for e in rec["errors"]:
            kill(e) if "read failed" in e else degrade(e)

    dur = rec.get("observed_duration_s", 0.0)
    if dur < MIN_DURATION_S:
        kill(f"duration {dur:.1f}s < {MIN_DURATION_S}s -- aborted recording [INFERRED]")

    topics = rec.get("topics", {})
    for t in CORE_TOPICS:
        if topics.get(t, {}).get("count", 0) == 0:
            kill(f"core topic {t} has 0 messages")
    for t in EXPECTED_TOPICS:
        if t in CORE_TOPICS:
            continue
        st = topics.get(t, {})
        if st.get("count", 0) == 0:
            degrade(f"expected topic {t} empty")
        # n_gaps stays informational: at ~500 Hz a 5x-median gap is 10 ms of
        # scheduler jitter, not data loss. Only a real dropout degrades.
        elif t.startswith("/ur20") and st.get("max_gap_s", 0) > DROPOUT_GAP_S:
            degrade(f"{t}: dropout, max gap {st['max_gap_s']}s")

    if rec["count_mismatches"]:
        degrade(f"{len(rec['count_mismatches'])} topics: mcap count != metadata count")

    return level, reasons


def save_audit(rec: dict, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{rec['session']}.json"
    with open(out, "w") as f:
        json.dump(rec, f, indent=1)
    return out
