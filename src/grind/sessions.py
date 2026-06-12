"""Session discovery for the local rosbag2 (mcap) dump.

A session dir looks like:
    rosbags/grinding_YYYYMMDD_HHMMSS/
        metadata.yaml
        grinding_YYYYMMDD_HHMMSS_0.mcap   (one or more parts)

Downloads may be in flight: a session is "complete on disk" only when
metadata.yaml exists, every mcap listed in it exists, and no *.part / *.crdownload
style temp file is present in the dir.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import yaml

TEMP_SUFFIXES = (".part", ".crdownload", ".tmp", ".download")


@dataclasses.dataclass
class SessionFiles:
    name: str
    path: Path
    metadata_yaml: Path | None
    mcap_files: list[Path]
    expected_mcaps: list[str]      # relative_file_paths from metadata.yaml
    temp_files: list[Path]

    @property
    def download_complete(self) -> bool:
        if self.metadata_yaml is None or self.temp_files:
            return False
        have = {p.name for p in self.mcap_files}
        return all(rel in have for rel in self.expected_mcaps)


def load_metadata(metadata_yaml: Path) -> dict:
    with open(metadata_yaml) as f:
        return yaml.safe_load(f)["rosbag2_bagfile_information"]


def discover_sessions(root: Path) -> list[SessionFiles]:
    sessions = []
    for d in sorted(root.glob("grinding_*")):
        if not d.is_dir():
            continue
        meta = d / "metadata.yaml"
        expected: list[str] = []
        if meta.exists():
            try:
                expected = list(load_metadata(meta).get("relative_file_paths", []))
            except Exception:
                expected = []
        sessions.append(
            SessionFiles(
                name=d.name,
                path=d,
                metadata_yaml=meta if meta.exists() else None,
                mcap_files=sorted(d.glob("*.mcap")),
                expected_mcaps=expected,
                temp_files=sorted(
                    p for p in d.iterdir()
                    if p.name.endswith(TEMP_SUFFIXES) or ".mcap" in p.name and not p.name.endswith(".mcap")
                ),
            )
        )
    return sessions
