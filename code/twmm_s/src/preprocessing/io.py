"""Image-pair discovery and image I/O."""

from __future__ import annotations

import re
from pathlib import Path

from ..config import CT_EXT, PHOTO_EXTS

_PAIR_RE = re.compile("^(\\d+)-(\\d+)$")


def _iter_candidate_files(data_root: Path):
    for entry in sorted(data_root.iterdir()):
        if entry.is_file():
            yield (None, entry)
        elif entry.is_dir() and entry.name.isdigit():
            for g in sorted(entry.iterdir()):
                if g.is_file():
                    yield (int(entry.name), g)


def discover_pairs(
    data_root: str | Path,
    sample_ids: list[int] | None = None,
    face_ids: list[int] | None = None,
) -> list[tuple[int, int, Path, Path]]:
    data_root = Path(data_root)
    found: dict[tuple[int, int], dict[str, Path]] = {}
    for dir_sample, f in _iter_candidate_files(data_root):
        m = _PAIR_RE.match(f.stem)
        if m is None:
            continue
        sample, face = (int(m.group(1)), int(m.group(2)))
        if dir_sample is not None and dir_sample != sample:
            continue
        if sample_ids is not None and sample not in sample_ids:
            continue
        if face_ids is not None and face not in face_ids:
            continue
        slot = found.setdefault((sample, face), {})
        if f.suffix.lower() == CT_EXT:
            slot["ct"] = f
        elif f.suffix.lower() in PHOTO_EXTS:
            slot["photo"] = f
    return [
        (sample, face, slot["ct"], slot["photo"])
        for (sample, face), slot in sorted(found.items())
        if "ct" in slot and "photo" in slot
    ]
