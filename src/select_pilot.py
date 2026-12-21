"""Select paired TCD-TIMIT or single-view GRID recordings from one speaker's recording_metadata.csv."""
import argparse
import csv
import math
from pathlib import Path
import random
from statistics import quantiles

DATA = Path(__file__).resolve().parents[1] / "data"
CAMERAS = ("straightcam", "30degcam")


def select_grid(rows, seed, count):
    """Sample distinct, complete GRID clips in stable utterance order."""
    if count < 1:
        raise ValueError("Count must be positive")
    eligible = {}
    for row in rows:
        uid = row["utterance_id"]
        if not uid or row["camera_angle"] != "single":
            raise ValueError(f"Invalid GRID recording: {row['recording_id']}")
        if (row["decode_status"] != "ok" or row["missing_timestamps"] != "0"
                or int(row["frame_count"]) <= 0 or not row["transcript_path"]
                or not row["audio_path"]):
            continue
        if uid in eligible:
            raise ValueError(f"Duplicate GRID utterance: {uid}")
        eligible[uid] = row
    if len(eligible) < count:
        raise ValueError(f"Only {len(eligible)} eligible GRID clips for {count} requested")
    chosen = random.Random(seed).sample(sorted(eligible), count)
    return [dict(eligible[uid], duration_group="fixed", selection_seed=seed) for uid in chosen]


def select(rows, speaker, seed=42, per_group=None, count=None):
    """Choose the sampling method from the metadata, independent of the local ID."""
    rows = list(rows)
    if not rows or any(r["speaker_id"] != speaker for r in rows):
        raise ValueError("Empty selection source or inconsistent speaker IDs")
    datasets = {r["dataset"] for r in rows}
    if datasets == {"GRID"}:
        if per_group is not None:
            raise ValueError("Use --count for GRID")
        return select_grid(rows, seed, 15 if count is None else count)
    if datasets != {"TCD-TIMIT"} or count is not None:
        raise ValueError("Expected one supported dataset. Use --per-group for TCD-TIMIT")
    per_group = 5 if per_group is None else per_group
    if per_group < 1:
        raise ValueError("Select at least one utterance per duration group.")
    pairs = {}
    for row in rows:
        uid, camera = row["utterance_id"], row["camera_angle"]
        if row["speaker_id"] != speaker or not uid or camera not in CAMERAS:
            raise ValueError(f"Unexpected speaker, utterance or camera in {row['recording_id']}")
        views = pairs.setdefault(uid, {})
        if camera in views:
            raise ValueError(f"Duplicate {camera} recording for {uid}")
        views[camera] = row

    durations = {}
    for uid, views in pairs.items():
        if set(views) != set(CAMERAS):
            raise ValueError(f"Incomplete camera pair for {uid}")
        duration = float(views["straightcam"]["duration_sec"])
        if not math.isfinite(duration) or duration <= 0:
            raise ValueError(f"Invalid duration for {uid}")
        durations[uid] = duration

    if len(pairs) < 3 * per_group:
        raise ValueError(f"Need at least {3 * per_group} paired utterances.")
    low, high = quantiles(durations.values(), n=3, method="inclusive")
    groups = {"short": [], "medium": [], "long": []}
    # Keep equal durations together, even when this makes group sizes uneven.
    for uid in sorted(durations):
        duration = durations[uid]
        group = "short" if duration < low else "medium" if duration <= high else "long"
        groups[group].append(uid)

    rng = random.Random(seed)
    selected = []
    for group, candidates in groups.items():
        if len(candidates) < per_group:
            raise ValueError(f"Only {len(candidates)} {group} utterances available. Requested {per_group}.")
        for uid in rng.sample(candidates, per_group):
            for camera in CAMERAS:
                selected.append(dict(pairs[uid][camera], duration_group=group, selection_seed=seed))
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("speaker", help="Speaker ID, e.g. 01F")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--per-group", type=int, help="TCD-TIMIT per duration group (default 5)")
    parser.add_argument("--count", type=int, help="GRID utterances (default 15)")
    args = parser.parse_args()
    if not args.speaker or not all(c.isalnum() or c in "-_" for c in args.speaker):
        parser.error("Invalid speaker ID")
    source = DATA / "metadata" / args.speaker / "recording_metadata.csv"
    target = DATA / "pilot" / args.speaker / "pilot_selection.csv"
    try:
        with source.open(newline="", encoding="utf-8-sig") as file:
            rows = select(csv.DictReader(file), args.speaker, args.seed, args.per_group, args.count)
    except (OSError, KeyError, ValueError) as error:
        parser.error(str(error))

    # Preserve source paths relative to the original raw and metadata speaker folders.
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len({r['utterance_id'] for r in rows})} utterances, {len(rows)} videos, seed {args.seed}. Saved {target}")


if __name__ == "__main__":
    main()
