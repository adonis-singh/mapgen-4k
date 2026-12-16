"""Parse StepMania/Etterna .sm and .ssc 4K (dance-single) charts into mapgen note/timing format."""

from bisect import bisect_right
from dataclasses import dataclass
import numpy as np


@dataclass
class SMChart:
    title: str
    artist: str
    credit: str
    music: str
    difficulty: str
    meter: int
    description: str
    notes: list[tuple[int, int, int]]  # (start_ms, lane, end_ms; -1 for taps)
    timing: np.ndarray  # [K, 3] float64 [start_ms, beat_len_ms, meter=4.0]


def _strip_comments(text: str) -> str:
    lines = []
    for line in text.splitlines():
        idx = line.find("//")
        if idx >= 0:
            line = line[:idx]
        lines.append(line)
    return "\n".join(lines)


def _iter_msd_tags(text: str):
    """Yield (tag_upper, value_str) pairs from StepMania MSD-formatted text (.sm / .ssc)."""
    clean = _strip_comments(text)
    i, n = 0, len(clean)
    while i < n:
        pos = clean.find("#", i)
        if pos < 0:
            break
        colon = clean.find(":", pos + 1)
        semi_early = clean.find(";", pos + 1)
        if colon < 0 or (0 <= semi_early < colon):
            i = (semi_early + 1) if semi_early >= 0 else n
            continue
        tag = clean[pos + 1 : colon].strip().upper()
        # Scan value until unescaped ';'
        buf = []
        j = colon + 1
        while j < n:
            ch = clean[j]
            if ch == "\\" and j + 1 < n:
                buf.append(clean[j + 1])
                j += 2
                continue
            if ch == ";":
                j += 1
                break
            buf.append(ch)
            j += 1
        yield tag, "".join(buf)
        i = j


def _has_nonzero_pairs(raw: str) -> bool:
    for item in raw.split(","):
        item = item.strip()
        if not item or "=" not in item:
            continue
        _, val = item.split("=", 1)
        try:
            if abs(float(val.strip())) > 1e-4:
                return True
        except ValueError:
            return True
    return False


def _parse_bpms(raw: str, offset_sec: float) -> tuple[list[tuple[float, float, float]], np.ndarray]:
    """Parse #BPMS and #OFFSET into timing segments.

    In StepMania/Etterna, beat 0 occurs at audio time = -offset_sec seconds.
    Returns:
      segments: list of (beat, start_ms, beat_len_ms)
      timing:   [K, 3] float64 array [[start_ms, beat_len_ms, 4.0], ...]
    """
    pairs: dict[float, float] = {}
    for item in raw.split(","):
        item = item.strip()
        if not item or "=" not in item:
            continue
        b_str, bpm_str = item.split("=", 1)
        b = float(b_str.strip())
        bpm = float(bpm_str.strip())
        if not (30.0 <= bpm <= 600.0):
            raise ValueError(f"out-of-range BPM ({bpm:.2f})")
        pairs[round(b, 6)] = bpm
    if not pairs:
        raise ValueError("missing #BPMS")
    ordered = sorted(pairs.items())
    if ordered[0][0] > 0.01:
        raise ValueError(f"first BPM starts after beat 0 ({ordered[0][0]})")

    segments: list[tuple[float, float, float]] = []
    cur_beat = 0.0
    cur_ms = -float(offset_sec) * 1000.0
    cur_blen = 60000.0 / ordered[0][1]
    segments.append((cur_beat, cur_ms, cur_blen))
    for b, bpm in ordered[1:]:
        if b <= cur_beat + 1e-6:
            cur_blen = 60000.0 / bpm
            segments[-1] = (cur_beat, cur_ms, cur_blen)
            continue
        cur_ms = cur_ms + (b - cur_beat) * cur_blen
        cur_beat = b
        cur_blen = 60000.0 / bpm
        segments.append((cur_beat, cur_ms, cur_blen))

    timing = np.array([[s[1], s[2], 4.0] for s in segments], dtype=np.float64)
    return segments, timing


def _beat_to_ms(beat: float, segments: list[tuple[float, float, float]]) -> float:
    idx = max(0, bisect_right(segments, beat + 1e-9, key=lambda x: x[0]) - 1)
    b0, t0, blen = segments[idx]
    return t0 + (beat - b0) * blen


def _parse_notedata_4k(
    notedata: str, segments: list[tuple[float, float, float]]
) -> list[tuple[int, int, int]]:
    measures = notedata.split(",")
    active_hold: list[int | None] = [None, None, None, None]
    notes: list[tuple[int, int, int]] = []
    fakes = 0

    for m_idx, measure in enumerate(measures):
        rows = []
        for raw_line in measure.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            if len(line) != 4:
                raise ValueError(f"non-4K note row: {line!r}")
            rows.append(line)
        n_rows = len(rows)
        if n_rows == 0:
            continue
        for r_idx, row in enumerate(rows):
            if row == "0000":
                continue
            beat = 4.0 * m_idx + 4.0 * (r_idx / n_rows)
            t_ms = int(round(_beat_to_ms(beat, segments)))
            if t_ms < -25:
                raise ValueError(f"note at negative timestamp ({t_ms} ms)")
            if t_ms < 0:
                t_ms = 0
            for lane, ch in enumerate(row):
                if ch == "0" or ch in ("M", "L", "K"):
                    continue
                if ch == "F":
                    fakes += 1
                    continue
                if ch == "1":
                    if active_hold[lane] is not None:
                        raise ValueError(f"tap during active hold on lane {lane}")
                    notes.append((t_ms, lane, -1))
                elif ch in ("2", "4"):
                    if active_hold[lane] is not None:
                        raise ValueError(f"nested hold start on lane {lane}")
                    active_hold[lane] = t_ms
                elif ch == "3":
                    start = active_hold[lane]
                    if start is not None:
                        if t_ms > start:
                            notes.append((start, lane, t_ms))
                        active_hold[lane] = None
                else:
                    raise ValueError(f"unsupported note char {ch!r}")

    if fakes > 0:
        raise ValueError(f"chart contains {fakes} fake notes")
    if not notes:
        raise ValueError("empty chart")
    notes.sort(key=lambda x: (x[0], x[1]))
    return notes


def parse_sm_or_ssc(text: str, is_ssc: bool = False) -> list[SMChart]:
    """Parse all valid 4K (dance-single) charts from a .sm or .ssc file.

    Charts with non-trivial stops/delays/warps/fakes or malformed timing are skipped.
    """
    header: dict[str, str] = {}
    charts_raw: list[dict[str, str]] = []
    in_notedata = False
    cur_block: dict[str, str] = {}

    for tag, val in _iter_msd_tags(text):
        if is_ssc:
            if tag == "NOTEDATA":
                if in_notedata and cur_block:
                    charts_raw.append(cur_block)
                in_notedata = True
                cur_block = {}
            elif in_notedata:
                cur_block[tag] = val
            else:
                header[tag] = val.strip()
        else:
            if tag == "NOTES":
                parts = val.split(":")
                if len(parts) < 6:
                    continue
                charts_raw.append(
                    {
                        "STEPSTYPE": parts[0].strip(),
                        "DESCRIPTION": parts[1].strip(),
                        "DIFFICULTY": parts[2].strip(),
                        "METER": parts[3].strip(),
                        "NOTES": ":".join(parts[5:]),
                    }
                )
            else:
                header[tag] = val.strip()

    if is_ssc and in_notedata and cur_block:
        charts_raw.append(cur_block)

    title = header.get("TITLE", "").strip()
    artist = header.get("ARTIST", "").strip()
    music = header.get("MUSIC", "").strip()
    base_credit = header.get("CREDIT", "").strip()

    out: list[SMChart] = []
    for block in charts_raw:
        if block.get("STEPSTYPE", "").strip().lower() != "dance-single":
            continue
        stops = block.get("STOPS", header.get("STOPS", ""))
        delays = block.get("DELAYS", header.get("DELAYS", ""))
        warps = block.get("WARPS", header.get("WARPS", ""))
        fakes_tag = block.get("FAKES", header.get("FAKES", ""))
        if (
            _has_nonzero_pairs(stops)
            or _has_nonzero_pairs(delays)
            or _has_nonzero_pairs(warps)
            or _has_nonzero_pairs(fakes_tag)
        ):
            continue
        try:
            offset_sec = float(block.get("OFFSET", header.get("OFFSET", "0")).strip() or "0")
            bpms_raw = block.get("BPMS", header.get("BPMS", ""))
            segments, timing = _parse_bpms(bpms_raw, offset_sec)
            notes = _parse_notedata_4k(block.get("NOTES", ""), segments)
            meter_raw = block.get("METER", "0").strip()
            meter = int(float(meter_raw)) if meter_raw else 0
        except ValueError:
            continue
        out.append(
            SMChart(
                title=title,
                artist=artist,
                credit=(block.get("CREDIT", "").strip() or base_credit),
                music=music,
                difficulty=block.get("DIFFICULTY", "").strip(),
                meter=meter,
                description=block.get("DESCRIPTION", "").strip(),
                notes=notes,
                timing=timing,
            )
        )
    return out
