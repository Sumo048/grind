#!/usr/bin/env python
"""Phase 1 entry point: audit every grinding session under the bag root.

Resumable: a session whose audit JSON already exists in data/processed/audit/
is skipped, UNLESS it was previously audited while its download was incomplete
(download_complete=false in the cached JSON) -- then it is re-audited.

Usage:
    .venv/bin/python scripts/01_audit_bags.py [--bag-root rosbags] [--force]

Long-run safe: progress to stdout and logs/01_audit.log; one session at a time;
constant memory (timestamps only are held per session).
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from grind.audit import audit_session, save_audit  # noqa: E402
from grind.sessions import discover_sessions  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bag-root", type=Path, default=REPO / "rosbags")
    ap.add_argument("--out-dir", type=Path, default=REPO / "data/processed/audit")
    ap.add_argument("--force", action="store_true", help="re-audit everything")
    args = ap.parse_args()

    (REPO / "logs").mkdir(exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(REPO / "logs/01_audit.log"),
        ],
    )
    log = logging.getLogger("audit")

    sessions = discover_sessions(args.bag_root)
    if not sessions:
        log.error("no sessions found under %s", args.bag_root)
        return 1
    log.info("found %d session dirs", len(sessions))

    n_done = n_skip = n_incomplete = 0
    for sess in sessions:
        cache = args.out_dir / f"{sess.name}.json"
        if cache.exists() and not args.force:
            prev = json.loads(cache.read_text())
            if prev.get("download_complete"):
                log.info("[skip] %s (already audited)", sess.name)
                n_skip += 1
                continue
            log.info("[redo] %s (previous audit ran on incomplete download)", sess.name)
        if not sess.download_complete:
            log.warning(
                "[incomplete] %s: metadata=%s mcaps=%d/%d temp=%d -- auditing what exists",
                sess.name,
                sess.metadata_yaml is not None,
                len(sess.mcap_files),
                len(sess.expected_mcaps),
                len(sess.temp_files),
            )
            n_incomplete += 1
        t0 = time.time()
        rec = audit_session(sess)
        out = save_audit(rec, args.out_dir)
        log.info(
            "[done] %s verdict=%s (%.1fs) -> %s",
            sess.name,
            rec["verdict"],
            time.time() - t0,
            out.relative_to(REPO),
        )
        n_done += 1

    log.info("audited=%d skipped=%d incomplete=%d", n_done, n_skip, n_incomplete)
    return 0


if __name__ == "__main__":
    sys.exit(main())
