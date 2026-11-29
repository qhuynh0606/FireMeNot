"""Build a table of every FIgLib image: path, fire event, camera, time, label.

Written by QA for the dataset audit and the evaluate script. The Dataset lead can
build on it (e.g. pass `[r.event_id for r in records]` straight into make_splits).

Expected layout (one folder per fire event, as FIgLib ships it):
    data/figlib/
        20160604_FIRE_rm-n-mobo-c/
            1465065308_-02400.jpg
            ...
            1465065308_+02400.jpg
        20170520_FIRE_lp-s-iqeye/
            ...

Folders nested deeper are fine: the fire event is the folder that directly holds the frames.
"""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass, fields
from datetime import datetime
from pathlib import Path

from src.evaluation.data_checks import FIGLIB_NAME

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


@dataclass(frozen=True)
class ImageRecord:
    path: str          # path to the image, relative to the dataset root
    event_id: str      # fire event (folder name); splits are made on this
    camera: str        # camera name, parsed from the folder name when possible
    timestamp: int     # Unix time the frame was taken (UTC)
    offset_s: int      # seconds from ignition; negative = before the fire
    label: int         # 1 = smoke (offset > 0), 0 = no smoke

    def local_hour(self, tz: str = "America/Los_Angeles") -> int:
        """Hour of day where the camera is. Used for the time-of-day test case."""
        from zoneinfo import ZoneInfo

        return datetime.fromtimestamp(self.timestamp, ZoneInfo(tz)).hour


def time_period(hour: int) -> str:
    """Bucket an hour of day for test case TC-04."""
    if 5 <= hour < 11:
        return "morning"
    if 11 <= hour < 15:
        return "midday"
    if 15 <= hour < 20:
        return "evening"
    return "night"


def camera_from_event(event_id: str) -> str:
    """'20160604_FIRE_rm-n-mobo-c' -> 'rm-n-mobo-c'. Unknown formats return the folder name."""
    marker = "_FIRE_"
    return event_id.split(marker, 1)[1] if marker in event_id else event_id


def build_index(root: str | Path) -> tuple[list[ImageRecord], list[str]]:
    """Walk the dataset folder.

    Returns (records, skipped): records for every correctly named frame, and the
    relative paths of image files whose names didn't match the FIgLib pattern.
    """
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset folder not found: {root}")

    records, skipped = [], []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        rel = path.relative_to(root).as_posix()
        m = FIGLIB_NAME.match(path.name)
        if not m:
            skipped.append(rel)
            continue
        event_id = path.parent.name if path.parent != root else "(root)"
        offset = int(m.group("offset"))
        records.append(ImageRecord(
            path=rel,
            event_id=event_id,
            camera=camera_from_event(event_id),
            timestamp=int(m.group("ts")),
            offset_s=offset,
            label=1 if offset > 0 else 0,
        ))
    return records, skipped


def save_index(records: list[ImageRecord], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[fl.name for fl in fields(ImageRecord)])
        writer.writeheader()
        for r in records:
            writer.writerow(asdict(r))
    return path


def load_index(path: str | Path) -> list[ImageRecord]:
    with Path(path).open(newline="") as f:
        return [
            ImageRecord(
                path=row["path"], event_id=row["event_id"], camera=row["camera"],
                timestamp=int(row["timestamp"]), offset_s=int(row["offset_s"]),
                label=int(row["label"]),
            )
            for row in csv.DictReader(f)
        ]
