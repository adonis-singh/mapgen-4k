"""Universal 4K chart exporters: Quaver (.qp), osu!mania 4K (.osz), and Etterna/StepMania (.sm zip).

All exporters accept one or more ChartDiff entries for the same audio and bundle them
into a ready-to-import multi-difficulty mapset archive.
"""

from dataclasses import dataclass
import math
from pathlib import Path
import zipfile

import numpy as np

from .events_v7 import GAP, ROW_GAP
from .rhythm import beat_coordinates, beat_to_time

VALID_FORMATS = ("qp", "osz", "sm")
_STORED_SUFFIXES = frozenset({".mp3", ".ogg", ".m4a", ".opus", ".aac", ".flac", ".jpg", ".jpeg", ".webp", ".png"})
MODES = ("easy", "auto", "hard")
OSU_MANIA_4K_X = (64, 192, 320, 448)
SM_TICKS = 48


def parse_formats(raw: str) -> tuple[str, ...]:
    toks = [t.strip().lower() for t in raw.split(",") if t.strip()]
    if not toks or "all" in toks:
        return VALID_FORMATS
    out = []
    for t in toks:
        if t not in VALID_FORMATS:
            raise ValueError(f"unsupported format {t!r}; choose from all, {', '.join(VALID_FORMATS)}")
        if t not in out:
            out.append(t)
    return tuple(out)


def parse_difficulties(single: float | str, multi: str | None) -> list[float] | str:
    if multi is None and single in MODES:
        return single
    if multi is None:
        vals = [float(single)]
    else:
        vals = [float(x.strip()) for x in multi.split(",")]
    if any(not math.isfinite(q) or q <= 0 for q in vals) or len({f"{q:g}" for q in vals}) != len(vals):
        raise ValueError("Enter distinct positive difficulties")
    return vals


def difficulty_label(rating: float) -> str:
    r_str = f"{rating:g}"
    if rating < 9.5:
        tier = "Beginner"
    elif rating < 11.5:
        tier = "Easy"
    elif rating < 14.0:
        tier = "Normal"
    elif rating < 17.5:
        tier = "Hard"
    elif rating < 21.0:
        tier = "Insane"
    else:
        tier = "Expert"
    return f"{tier} ({r_str})"


def style_for_difficulty(
    difficulty: float,
    *,
    nps: float | None = None,
    chord_size: float | None = None,
    hold_ratio: float | None = None,
    jack_ratio: float | None = None,
    stream_ratio: float | None = None,
    quality_tier: float = 1.0,
    max_chord: int | None = None,
) -> tuple[np.ndarray, float, int]:
    """Smooth monotonic 4K difficulty curve calibrated to Quaver 8..24 ratings."""
    d = float(np.clip(difficulty, 8.0, 26.0))
    ev_nps = float(np.interp(d, [8.0, 10.0, 12.0, 14.0, 17.0, 20.0, 24.0], [3.8, 4.6, 5.4, 6.2, 7.4, 8.6, 10.2]))
    c_sz = float(np.interp(d, [8.0, 10.0, 12.0, 14.0, 17.0, 20.0, 24.0], [1.08, 1.12, 1.18, 1.24, 1.35, 1.46, 1.60]))
    h_rat = float(np.interp(d, [8.0, 10.0, 12.0, 14.0, 17.0, 20.0, 24.0], [0.04, 0.045, 0.055, 0.06, 0.07, 0.08, 0.09]))
    j_rat = float(np.interp(d, [8.0, 10.0, 12.0, 14.0, 17.0, 20.0, 24.0], [0.01, 0.015, 0.025, 0.035, 0.055, 0.075, 0.11]))
    s_rat = float(np.interp(d, [8.0, 10.0, 12.0, 14.0, 17.0, 20.0, 24.0], [0.15, 0.22, 0.30, 0.38, 0.48, 0.56, 0.65]))

    use_nps = ev_nps if nps is None else nps
    style = np.array(
        [
            np.log1p(use_nps),
            c_sz if chord_size is None else chord_size,
            h_rat if hold_ratio is None else hold_ratio,
            j_rat if jack_ratio is None else jack_ratio,
            s_rat if stream_ratio is None else stream_ratio,
            quality_tier,
        ],
        dtype=np.float32,
    )
    use_max_chord = max_chord if max_chord is not None else (2 if difficulty <= 13.5 else (3 if difficulty <= 17.5 else 4))
    return style, use_nps, use_max_chord


@dataclass
class ChartDiff:
    name: str
    notes: list[tuple[int, int, int]]  # (start_ms, lane 0..3, end_ms or -1)
    rating: float | None = None


def safe_filename(name: str, default: str = "mapgen") -> str:
    cleaned = "".join("_" if c in '/\\:*?"<>|' or ord(c) < 32 else c for c in name).strip(" .")
    return cleaned or default


def _sm_escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace(":", "\\:").replace(";", "\\;").replace("\n", " ").strip()


def _preview_ms(notes: list[tuple[int, int, int]]) -> int:
    if not notes:
        return 0
    times = sorted(n[0] for n in notes)
    return int(times[len(times) // 3])


def _normalize_notes(notes: list[tuple[int, int, int]]) -> list[tuple[int, int, int]]:
    out = []
    for t, lane, end in sorted(notes, key=lambda x: (int(x[0]), int(x[1]))):
        t_i, l_i, e_i = int(t), int(lane), int(end)
        if not 0 <= l_i <= 3:
            raise ValueError(f"invalid 4K lane {l_i}")
        if e_i != -1 and e_i <= t_i:
            e_i = -1
        out.append((t_i, l_i, e_i))
    return out


def format_qua(
    audio_name: str,
    title: str,
    artist: str,
    diff: ChartDiff,
    timing: np.ndarray,
    creator: str = "mapgen",
    background: str = "",
) -> str:
    notes = _normalize_notes(diff.notes)
    hit_objects = []
    for t, lane, end in notes:
        obj = {"StartTime": t, "Lane": lane + 1}
        if end > t:
            obj["EndTime"] = end
        obj["KeySounds"] = []
        hit_objects.append(obj)
    doc = {
        "AudioFile": audio_name,
        "SongPreviewTime": _preview_ms(notes),
        "BackgroundFile": background,
        "MapId": -1,
        "MapSetId": -1,
        "Mode": "Keys4",
        "Title": title,
        "Artist": artist,
        "Source": "",
        "Tags": "mapgen 4k",
        "Creator": creator,
        "DifficultyName": diff.name,
        "Description": "Generated by mapgen (4K)",
        "EditorLayers": [],
        "CustomAudioSamples": [],
        "SoundEffects": [],
        "TimingPoints": [
            {
                "StartTime": float(t),
                "Bpm": 60000.0 / float(period),
                "Signature": "Triple" if int(round(meter)) == 3 else "Quadruple",
            }
            for t, period, meter in timing
        ],
        "BPMDoesNotAffectScrollVelocity": True,
        "InitialScrollVelocity": 1.0,
        "SliderVelocities": [],
        "HitObjects": hit_objects,
    }
    import yaml
    dumper = getattr(yaml, "CSafeDumper", yaml.SafeDumper)
    return yaml.dump(doc, Dumper=dumper, sort_keys=False, allow_unicode=True)


def format_osu(
    audio_name: str,
    title: str,
    artist: str,
    diff: ChartDiff,
    timing: np.ndarray,
    creator: str = "mapgen",
) -> str:
    notes = _normalize_notes(diff.notes)
    lines = [
        "osu file format v14",
        "",
        "[General]",
        f"AudioFilename: {audio_name}",
        "AudioLeadIn: 0",
        f"PreviewTime: {_preview_ms(notes)}",
        "Countdown: 0",
        "SampleSet: Soft",
        "StackLeniency: 0.7",
        "Mode: 3",
        "LetterboxInBreaks: 0",
        "SpecialStyle: 0",
        "WidescreenStoryboard: 1",
        "",
        "[Editor]",
        "DistanceSpacing: 1",
        "BeatDivisor: 4",
        "GridSize: 4",
        "TimelineZoom: 1",
        "",
        "[Metadata]",
        f"Title:{title}",
        f"TitleUnicode:{title}",
        f"Artist:{artist}",
        f"ArtistUnicode:{artist}",
        f"Creator:{creator}",
        f"Version:{diff.name}",
        "Source:",
        "Tags:mapgen 4k",
        "BeatmapID:-1",
        "BeatmapSetID:-1",
        "",
        "[Difficulty]",
        "HPDrainRate:7.5",
        "CircleSize:4",
        "OverallDifficulty:7.5",
        "ApproachRate:5",
        "SliderMultiplier:1.4",
        "SliderTickRate:1",
        "",
        "[Events]",
        "//Background and Video events",
        "",
        "[TimingPoints]",
    ]
    # osu!mania resets inherited speed at each tempo point. Compensate
    # against the tempo that occupies the most playing time.
    duration = max(max(t, end) for t, _, end in notes)
    spans = {}
    for i, (t, period, _) in enumerate(timing):
        stop = min(duration, timing[i + 1][0]) if i + 1 < len(timing) else duration
        spans[period] = spans.get(period, 0) + max(0, stop - max(0, t))
    base = max(spans, key=spans.get)
    for t, period, meter in timing:
        m_int = max(1, int(round(float(meter))))
        lines.append(f"{float(t):.3f},{float(period):.6f},{m_int},1,0,50,1,0")
        if period != base:
            lines.append(f"{float(t):.3f},{-100 * base / period:.9f},4,1,0,50,0,0")
    lines.extend(["", "[HitObjects]"])
    for t, lane, end in notes:
        x = OSU_MANIA_4K_X[lane]
        if end > t:
            lines.append(f"{x},192,{t},128,0,{end}:0:0:0:0:")
        else:
            lines.append(f"{x},192,{t},1,0,0:0:0:0:")
    return "\n".join(lines) + "\n"


def _sm_difficulty_slot(rating: float | None, idx: int, total: int) -> tuple[str, int]:
    slots = ("Beginner", "Easy", "Medium", "Hard", "Challenge")
    if rating is not None:
        meter = max(1, int(round(rating)))
        if rating < 9.0:
            slot = "Beginner"
        elif rating < 11.5:
            slot = "Easy"
        elif rating < 14.0:
            slot = "Medium"
        elif rating < 17.5:
            slot = "Hard"
        else:
            slot = "Challenge"
        return slot, meter
    return slots[min(idx, len(slots) - 1)], 10 + 2 * idx


def _shift_timing_to_nonnegative(
    all_diffs: list[ChartDiff], timing: np.ndarray
) -> np.ndarray:
    """Shift timing[0, 0] back by whole 4-beat bars if any note precedes timing[0, 0]."""
    shifted = np.asarray(timing, dtype=np.float64).copy()
    first_t = min((min(n[0] for n in d.notes) for d in all_diffs if d.notes), default=float(shifted[0, 0]))
    t0, p0 = float(shifted[0, 0]), float(shifted[0, 1])
    if first_t < t0 - 1.0:
        bars_back = int(math.ceil((t0 - first_t) / (4.0 * p0)))
        shifted[0, 0] = t0 - bars_back * 4.0 * p0
    return shifted


def _timing_to_sm_bpms(timing: np.ndarray) -> tuple[float, str]:
    """Return (offset_sec, bpms_str) matching StepMania's beat_0_ms = -offset_sec * 1000."""
    t0 = float(timing[0, 0])
    offset_sec = -t0 / 1000.0
    pairs = []
    cur_beat = 0.0
    for i in range(len(timing)):
        bpm = 60000.0 / float(timing[i, 1])
        if i > 0:
            prev_p = float(timing[i - 1, 1])
            cur_beat += (float(timing[i, 0]) - float(timing[i - 1, 0])) / prev_p
        pairs.append(f"{cur_beat:.12f}={bpm:.12f}")
    return offset_sec, ",".join(pairs)


def _sm_positions(times, rows, timing):
    """Minimize the worst time shift on StepMania's integer grid, preserving clearance."""
    links = []
    previous = {}
    for i, t in enumerate(times):
        anchor = -1
        for lane, char in rows[t].items():
            if lane in previous:
                j, old = previous[lane]
                if old == "3" or char == "3":
                    anchor = max(anchor, j)
            previous[lane] = i, char
        links.append(anchor)

    # Every edge runs forward. For a given error bound we can compute the latest
    # legal slot for every row in one reverse pass, including across bar lines.
    times = np.asarray(times)
    tick_ms = max(timing[:, 1]) / SM_TICKS
    horizon = times[-1] + (GAP + tick_ms) * len(times)
    beats, _, _ = beat_coordinates([horizon], timing)
    grid = np.arange(math.ceil(beats[0] * SM_TICKS) + 2) / SM_TICKS
    stamp = beat_to_time(grid, timing)
    before_row = (np.searchsorted(stamp, stamp - ROW_GAP, "right")-1).tolist()
    before_hold = (np.searchsorted(stamp, stamp - GAP, "right")-1).tolist()

    def latest(error):
        slots = (np.searchsorted(stamp, times + error, "right")-1).tolist()
        earliest = np.searchsorted(stamp, np.maximum(0, times - error)).tolist()
        for i in reversed(range(len(times))):
            tick = slots[i]
            if tick < earliest[i]:
                return None
            if i:
                slots[i-1] = min(slots[i-1], before_row[tick])
            j = links[i]
            if j >= 0:
                slots[j] = min(slots[j], before_hold[tick])
        return slots

    low, high = -1, math.ceil(tick_ms)
    while latest(high) is None:
        high *= 2
    while high - low > 1:
        mid = (low + high) // 2
        if latest(mid) is None:
            low = mid
        else:
            high = mid
    slots = latest(high)
    # Choose the closest row within each feasible interval, keeping whole chords together.
    right = np.searchsorted(stamp, times).clip(1, len(stamp)-1)
    closest = right - ((times - stamp[right-1]) <= (stamp[right] - times))
    after_row = np.searchsorted(stamp, stamp + ROW_GAP)
    after_hold = np.searchsorted(stamp, stamp + GAP)
    first = np.searchsorted(stamp, 0)
    for i, j in enumerate(links):
        start = after_row[slots[i-1]] if i else first
        if j >= 0:
            start = max(start, after_hold[slots[j]])
        slots[i] = int(max(start, min(slots[i], closest[i])))
    return slots


def _notes_to_sm_measures(notes: list[tuple[int, int, int]], timing: np.ndarray) -> str:
    rows = {}
    for t, lane, end in _normalize_notes(notes):
        row = rows.setdefault(t, {})
        if lane in row:
            raise ValueError(f"Conflicting actions at {t} ms in lane {lane}")
        row[lane] = "2" if end > t else "1"
        if end > t:
            release = rows.setdefault(end, {})
            if lane in release:
                raise ValueError(f"Conflicting actions at {end} ms in lane {lane}")
            release[lane] = "3"
    if not rows:
        return "0000\n0000\n0000\n0000"

    times = sorted(rows)
    positions = _sm_positions(times, rows, timing)
    width = SM_TICKS * 4
    measures = [{} for _ in range(positions[-1] // width + 1)]
    for slot, time in zip(positions, times, strict=True):
        bar, offset = divmod(slot, width)
        measures[bar][offset] = rows[time]
    rendered = []
    for measure in measures:
        stride = math.gcd(SM_TICKS, *measure)
        cells = [["0"] * 4 for _ in range(width // stride)]
        for offset, row in measure.items():
            for lane, char in row.items():
                cells[offset // stride][lane] = char
        rendered.append("\n".join("".join(row) for row in cells))
    return "\n,\n".join(rendered)


def format_sm(
    audio_name: str,
    title: str,
    artist: str,
    diffs: list[ChartDiff],
    timing: np.ndarray,
    creator: str = "mapgen",
) -> str:
    shifted = _shift_timing_to_nonnegative(diffs, timing)
    offset_sec, bpms_str = _timing_to_sm_bpms(shifted)
    preview_s = _preview_ms(diffs[0].notes if diffs else []) / 1000.0

    parts = [
        f"#TITLE:{_sm_escape(title)};",
        "#SUBTITLE:;",
        f"#ARTIST:{_sm_escape(artist)};",
        "#TITLETRANSLIT:;",
        "#SUBTITLETRANSLIT:;",
        "#ARTISTTRANSLIT:;",
        "#GENRE:;",
        f"#CREDIT:{_sm_escape(creator)};",
        f"#MUSIC:{_sm_escape(audio_name)};",
        f"#OFFSET:{offset_sec:.12f};",
        f"#SAMPLESTART:{preview_s:.3f};",
        "#SAMPLELENGTH:15.000;",
        "#SELECTABLE:YES;",
        f"#BPMS:{bpms_str};",
        "#STOPS:;",
        "",
    ]

    used_slots: set[str] = set()
    for idx, diff in enumerate(diffs):
        slot, meter = _sm_difficulty_slot(diff.rating, idx, len(diffs))
        if slot in used_slots:
            slot = "Edit"
        used_slots.add(slot)
        notedata = _notes_to_sm_measures(diff.notes, shifted)
        parts.extend(
            [
                "#NOTES:",
                "     dance-single:",
                f"     {_sm_escape(diff.name)}:",
                f"     {slot}:",
                f"     {meter}:",
                "     0,0,0,0,0:",
                notedata,
                ";",
                "",
            ]
        )
    return "\n".join(parts)


def write_mapset(
    audio_path: Path,
    diffs: list[ChartDiff],
    timing: np.ndarray,
    out_dir: Path,
    title: str,
    artist: str,
    formats: tuple[str, ...] = ("qp",),
    creator: str = "mapgen",
    qp_cover: Path | None = None,
) -> dict[str, Path]:
    """Export one or more 4K difficulties into .qp (Quaver), .osz (osu!mania 4K), and/or .sm zip (Etterna/StepMania)."""
    if not diffs:
        raise ValueError("at least one ChartDiff is required")
    for fmt in formats:
        if fmt not in VALID_FORMATS:
            raise ValueError(f"unsupported export format {fmt!r} (expected one of {VALID_FORMATS})")

    audio_path = Path(audio_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    base = safe_filename(title)
    safe_artist = safe_filename(artist, default="Unknown")
    audio_name = "audio" + audio_path.suffix.lower()
    outputs: dict[str, Path] = {}

    audio_compress = zipfile.ZIP_STORED if audio_path.suffix.lower() in _STORED_SUFFIXES else zipfile.ZIP_DEFLATED

    if "qp" in formats:
        qp_path = out_dir / f"{base}.qp"
        with zipfile.ZipFile(qp_path, "w", zipfile.ZIP_DEFLATED) as z:
            z.write(audio_path, audio_name, compress_type=audio_compress)
            if qp_cover:
                cover_compress = zipfile.ZIP_STORED if qp_cover.suffix.lower() in _STORED_SUFFIXES else zipfile.ZIP_DEFLATED
                z.write(qp_cover, qp_cover.name, compress_type=cover_compress)
            for diff in diffs:
                qua_name = f"{base} [{safe_filename(diff.name, 'diff')}].qua"
                z.writestr(qua_name, format_qua(audio_name, title, artist, diff, timing, creator,
                                              qp_cover.name if qp_cover else ""))
        outputs["qp"] = qp_path

    if "osz" in formats:
        osz_path = out_dir / f"{base}.osz"
        with zipfile.ZipFile(osz_path, "w", zipfile.ZIP_DEFLATED) as z:
            z.write(audio_path, audio_name, compress_type=audio_compress)
            for diff in diffs:
                osu_name = f"{safe_artist} - {base} ({safe_filename(creator)}) [{safe_filename(diff.name, 'diff')}].osu"
                z.writestr(osu_name, format_osu(audio_name, title, artist, diff, timing, creator))
        outputs["osz"] = osz_path

    if "sm" in formats:
        sm_zip = out_dir / f"{base} (StepMania 4K).zip"
        sm_text = format_sm(audio_name, title, artist, diffs, timing, creator)
        with zipfile.ZipFile(sm_zip, "w", zipfile.ZIP_DEFLATED) as z:
            z.write(audio_path, f"{base}/{audio_name}", compress_type=audio_compress)
            z.writestr(f"{base}/{base}.sm", sm_text)
        outputs["sm"] = sm_zip

    return outputs
