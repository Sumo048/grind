# grind — shared data infrastructure for UR20 robot grinding

Produces spatial waypoints + per-waypoint metadata from human-driven grinding
rosbag2 (mcap) sessions. No ROS installation required; bags are read with
`mcap` + `mcap-ros2-support`.

## Layout

```
src/grind/        library (session discovery, audit, extraction, surface mapping)
scripts/          numbered entry points, one per phase step; all resumable
configs/          topic map, robot/TCP parameters (TCP offset is a PLACEHOLDER — see configs/robot.yaml)
data/processed/   outputs (gitignored)
reports/          per-phase markdown reports
logs/             run logs (gitignored)
rosbags/          raw sessions, read-only, gitignored
```

## Setup

```bash
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -e .
```

## Phase 1 — bag audit

```bash
.venv/bin/python scripts/01_audit_bags.py     # resumable; skips audited sessions
.venv/bin/python scripts/01_write_report.py   # renders reports/01_bag_audit.md
```

## Phase 2 — extraction + surface mapping

```bash
.venv/bin/python scripts/02_build_dataset.py  # resumable; builds surface_dataset.zarr
.venv/bin/python scripts/02_stereo_probe.py   # stereo-IR feasibility probe (option c)
```

Outputs `data/processed/surface_dataset.zarr` (schema: reports/02_schema.md).
Per (pass, surface-patch): force-roughness label, pose, timestamps, and sparse
unregistered vision crops. Robot/TCP params in `configs/robot.yaml` (grinder
TCP offset is a measured-value PLACEHOLDER), thresholds in `configs/extract.yaml`.

## Phase 3 — go / no-go monotonicity check

```bash
.venv/bin/python scripts/03_go_no_go.py       # renders reports/03_go_no_go.md
```
