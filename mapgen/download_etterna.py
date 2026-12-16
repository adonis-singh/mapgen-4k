"""Download curated high-craft 4K keyboard packs from EtternaOnline's public pack API."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import re
import time
import zipfile

import requests

API_PACKS = "https://api.etternaonline.com/api/packs"
BANNED_TAGS = {
    "pad",
    "vibro",
    "dump",
    "speedcore",
    "joke",
    "meme",
    "rolls",
    "bms",
    "5k",
    "6k",
    "7k",
    "8k",
    "9k",
    "10k",
}
BANNED_NAME_RE = re.compile(
    r"\b(pad|itg|vibro|osu!?mania|o2jam|bms|converter|auto|1-?bit|sv|gimmick|modfile|notitg|stepdwi|dumpass)\b",
    re.IGNORECASE,
)


def _parse_size_mb(size_str: str) -> float:
    if not size_str:
        return 0.0
    m = re.match(r"^\s*([0-9.]+)\s*(KB|MB|GB)\s*$", str(size_str), re.IGNORECASE)
    if not m:
        return 0.0
    val, unit = float(m.group(1)), m.group(2).upper()
    if unit == "GB":
        return val * 1024.0
    if unit == "KB":
        return val / 1024.0
    return val


def _is_curated_4k_pack(pack: dict, min_msd: float, max_msd: float, max_size_mb: float) -> bool:
    if pack.get("contains_nsfw"):
        return False
    if not pack.get("download"):
        return False
    songs = int(pack.get("song_count") or 0)
    if songs < 10:
        return False
    size_mb = _parse_size_mb(pack.get("size", ""))
    if size_mb <= 0 or size_mb > max_size_mb:
        return False
    overall = float(pack.get("overall") or 0.0)
    if not (min_msd <= overall <= max_msd):
        return False
    tags = {t.get("name", "").lower() for t in pack.get("tags", [])}
    key_tags = {t.get("name", "").lower() for t in pack.get("tags", []) if t.get("type") == "keyCount"}
    if "4k" not in key_tags:
        return False
    if "keyboard" not in tags:
        return False
    if tags & BANNED_TAGS:
        return False
    if BANNED_NAME_RE.search(pack.get("name", "")):
        return False
    return True


def fetch_pack_catalog(max_pages: int = 20) -> list[dict]:
    session = requests.Session()
    session.headers.update({"Accept": "application/json", "User-Agent": "mapgen-v4-curated"})
    packs = []
    for page in range(1, max_pages + 1):
        payload = None
        for attempt in range(5):
            try:
                r = session.get(API_PACKS, params={"sort": "-popularity", "page": page}, timeout=(10, 15))
                if r.status_code == 429 or r.status_code >= 500:
                    wait = int(r.headers.get("Retry-After", 10 * (attempt + 1)))
                    r.close()
                    time.sleep(min(65, max(2, wait)))
                    continue
                r.raise_for_status()
                payload = r.json()
                rem = r.headers.get("x-ratelimit-remaining")
                if rem is not None and int(rem) <= 2:
                    time.sleep(5.0)
                break
            except requests.RequestException:
                time.sleep(2.0 * (attempt + 1))
        if payload is None:
            raise RuntimeError(f"failed fetching EtternaOnline catalog page {page}")
        batch = payload.get("data", [])
        if not batch:
            break
        packs.extend(batch)
        last_page = int(payload.get("meta", {}).get("last_page", page))
        if page >= last_page:
            break
        time.sleep(0.15)
    return packs


def select_stratified_packs(
    packs: list[dict],
    target_songs: int,
    min_msd: float = 10.5,
    max_msd: float = 26.0,
    max_size_mb: float = 1200.0,
) -> list[dict]:
    """Select curated 4K keyboard packs stratified across novice/inter, mid-core, and advanced MSD."""
    eligible = [p for p in packs if _is_curated_4k_pack(p, min_msd, max_msd, max_size_mb)]
    buckets = [
        ("novice_inter", 10.5, 18.5, int(round(target_songs * 0.25))),
        ("mid_core", 18.5, 22.5, int(round(target_songs * 0.45))),
        ("advanced_tech", 22.5, 26.01, target_songs - int(round(target_songs * 0.70))),
    ]
    selected = []
    seen_ids = set()
    for b_name, lo, hi, cap in buckets:
        acc = 0
        for p in eligible:
            if p["id"] in seen_ids:
                continue
            ov = float(p.get("overall") or 0.0)
            if not (lo <= ov < hi):
                continue
            p_copy = dict(p)
            p_copy["_bucket"] = b_name
            selected.append(p_copy)
            seen_ids.add(p["id"])
            acc += int(p["song_count"])
            if acc >= cap:
                break
    # Top up from remaining most popular eligible packs if any bucket was sparse
    total_songs = sum(int(p["song_count"]) for p in selected)
    if total_songs < target_songs:
        for p in eligible:
            if p["id"] in seen_ids:
                continue
            p_copy = dict(p)
            p_copy["_bucket"] = "overflow"
            selected.append(p_copy)
            seen_ids.add(p["id"])
            total_songs += int(p["song_count"])
            if total_songs >= target_songs:
                break
    return selected


def _download_pack(pack: dict, out_dir: Path) -> tuple[bool, str]:
    pid = int(pack["id"])
    zip_path = out_dir / f"etterna_{pid}.zip"
    meta_path = out_dir / f"etterna_{pid}.etterna.json"
    meta = {
        "pack_id": pid,
        "name": pack["name"],
        "bucket": pack.get("_bucket", "etterna"),
        "play_count": int(pack.get("play_count") or 0),
        "song_count": int(pack.get("song_count") or 0),
        "overall": float(pack.get("overall") or 0.0),
        "stream": float(pack.get("stream") or 0.0),
        "jumpstream": float(pack.get("jumpstream") or 0.0),
        "handstream": float(pack.get("handstream") or 0.0),
        "jacks": float(pack.get("jacks") or 0.0),
        "chordjacks": float(pack.get("chordjacks") or 0.0),
        "technical": float(pack.get("technical") or 0.0),
        "tags": [t.get("name", "") for t in pack.get("tags", [])],
        "download": pack["download"],
    }
    if zip_path.exists() and meta_path.exists():
        try:
            with zipfile.ZipFile(zip_path):
                pass
            return True, f"cached {pack['name']} ({meta['song_count']} songs)"
        except zipfile.BadZipFile:
            zip_path.unlink(missing_ok=True)

    part = zip_path.with_suffix(".zip.part")
    try:
        with requests.get(
            pack["download"],
            stream=True,
            timeout=(20, 120),
            headers={"User-Agent": "mapgen-v4-curated"},
        ) as r:
            r.raise_for_status()
            with open(part, "wb") as f:
                for chunk in r.iter_content(chunk_size=1 << 20):
                    if chunk:
                        f.write(chunk)
        with zipfile.ZipFile(part):
            pass
        part.replace(zip_path)
        meta_path.write_text(json.dumps(meta, indent=2))
        mb = zip_path.stat().st_size / (1024 * 1024)
        return True, f"ok {pack['name']} ({meta['song_count']} songs, MSD {meta['overall']:.1f}, {mb:.0f} MB)"
    except Exception as exc:
        part.unlink(missing_ok=True)
        return False, f"FAIL {pack['name']}: {exc}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--target-songs", type=int, default=3500)
    ap.add_argument("--min-msd", type=float, default=10.5)
    ap.add_argument("--max-msd", type=float, default=26.0)
    ap.add_argument("--max-size-mb", type=float, default=1200.0)
    ap.add_argument("--max-pages", type=int, default=15)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Fetching top {args.max_pages} pages of EtternaOnline ranked 4K packs...", flush=True)
    catalog = fetch_pack_catalog(max_pages=args.max_pages)
    selected = select_stratified_packs(
        catalog,
        target_songs=args.target_songs,
        min_msd=args.min_msd,
        max_msd=args.max_msd,
        max_size_mb=args.max_size_mb,
    )
    tot_songs = sum(int(p["song_count"]) for p in selected)
    tot_gb = sum(_parse_size_mb(p.get("size", "")) for p in selected) / 1024.0
    print(
        f"Selected {len(selected)} packs (~{tot_songs} songs, ~{tot_gb:.2f} GB) from {len(catalog)} catalog packs:",
        flush=True,
    )
    for p in selected:
        print(
            f"  [{p['_bucket']:13s}] id={p['id']:5d} plays={p['play_count']:6d} "
            f"songs={p['song_count']:3d} MSD={float(p['overall']):4.1f} {p['size']:>9s} | {p['name']}",
            flush=True,
        )
    if args.dry_run:
        return

    ok = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(_download_pack, p, args.out_dir) for p in selected]
        for idx, fut in enumerate(as_completed(futs), 1):
            good, msg = fut.result()
            ok += int(good)
            print(f"[{idx}/{len(selected)}] {msg}", flush=True)
    print(f"Downloaded {ok}/{len(selected)} Etterna packs to {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
