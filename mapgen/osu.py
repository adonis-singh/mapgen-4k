"""Minimal .osu parser for mania 4K charts."""

import re


class Chart:
    def __init__(self, audio_filename: str, notes: list[tuple[int, int, int]], beatmap_id: int, version: str):
        self.audio_filename = audio_filename
        # (start_ms, lane 0-3, end_ms or -1) sorted by start
        self.notes = sorted(notes)
        self.beatmap_id = beatmap_id
        self.version = version


def parse_osu(text: str) -> Chart:
    """Parse a mania .osu file. Raises on anything that is not mania 4K."""
    section = None
    audio = None
    cs = None
    mode = None
    beatmap_id = -1
    version = ""
    notes = []
    for line in text.splitlines():
        line = line.strip().lstrip("\ufeff")
        if not line or line.startswith("//"):
            continue
        m = re.match(r"^\[(\w+)\]$", line)
        if m:
            section = m.group(1)
            continue
        if section in ("General", "Difficulty", "Metadata"):
            if ":" not in line:
                continue
            key, val = line.split(":", 1)
            key, val = key.strip(), val.strip()
            if key == "AudioFilename":
                audio = val
            elif key == "Mode":
                mode = int(val)
            elif key == "CircleSize":
                cs = float(val)
            elif key == "BeatmapID":
                beatmap_id = int(val)
            elif key == "Version":
                version = val
        elif section == "HitObjects":
            parts = line.split(",")
            x = int(parts[0])
            t = int(float(parts[2]))
            obj_type = int(parts[3])
            lane = x * 4 // 512
            if not 0 <= lane <= 3:
                raise ValueError(f"bad lane from x={x}")
            if obj_type & 128:  # mania hold
                end = int(parts[5].split(":", 1)[0])
                notes.append((t, lane, end))
            elif obj_type & 1:
                notes.append((t, lane, -1))
            else:
                raise ValueError(f"unsupported mania object type: {obj_type}")
    if mode != 3 or cs != 4.0:
        raise ValueError(f"not mania 4K (mode={mode}, cs={cs})")
    if audio is None or not notes:
        raise ValueError("missing audio or notes")
    seen = set()
    held_until = [-1] * 4
    for start, lane, end in sorted(notes):
        if start < 0 or (end != -1 and end <= start) or (start, lane) in seen or start < held_until[lane]:
            raise ValueError("invalid, duplicate, or overlapping note")
        seen.add((start, lane))
        held_until[lane] = end
    return Chart(audio, notes, beatmap_id, version)
