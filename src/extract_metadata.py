"""Extract TCD-TIMIT speaker's metadata using FFprobe."""
import argparse
import csv
from fractions import Fraction
import json
from pathlib import Path
import subprocess

DATA = Path(__file__).resolve().parents[1] / "data"


def probe(path, *options):
    result = subprocess.run(
        ["ffprobe", "-v", "error", *options, "-of", "json", str(path)],
        capture_output=True, check=True, encoding="utf-8"
    )
    return json.loads(result.stdout)


def index_companions(root):
    files = {}
    for path in root.rglob("*"):
        suffix = path.suffix.lower()
        if suffix not in {".txt", ".wav", ".mat"} or not path.is_file() or not path.stat().st_size:
            continue
        key = (path.stem.casefold(), suffix)
        files.setdefault(key, []).append(path.relative_to(root))
    return files


def associations(relative, files):
    fields = {"camera_angle": relative.parent.name}
    for suffix, field in [(".txt", "transcript_path"), (".wav", "audio_path"), (".mat", "mat_path")]:
        matches = files.get((relative.stem.casefold(), suffix), [])
        local = [p for p in matches if p.parent == relative.parent]
        candidates = local or matches
        if len(candidates) > 1:
            raise ValueError(f"Ambiguous {suffix} match for {relative}: {candidates}")
        fields[field] = candidates[0].as_posix() if candidates else ""
    fields["transcript_status"] = "txt_found" if fields["transcript_path"] else "unknown"
    return fields


def extract(path, root, speaker, output, files):
    relative = path.relative_to(root)
    info = probe(path, "-show_streams", "-show_format")
    streams = info["streams"]
    video = next(s for s in streams if s["codec_type"] == "video")
    audio = next((s for s in streams if s["codec_type"] == "audio"), {})
    rate = video.get("avg_frame_rate")
    fps = float(Fraction(rate)) if rate not in (None, "0/0", "N/A") else None

    frames = probe(path, "-select_streams", "v:0", "-show_frames",
                   "-show_entries", "frame=best_effort_timestamp_time")["frames"]
    times = [f.get("best_effort_timestamp_time") for f in frames]
    timestamp_path = Path("timestamps") / relative.with_suffix(".csv")
    target = output / timestamp_path
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["frame_index", "timestamp_sec"])
        writer.writerows(enumerate(times))

    return {
        "dataset": "TCD-TIMIT", "speaker_id": speaker,
        "recording_id": f"{speaker}/{relative.with_suffix('').as_posix()}",
        "utterance_id": path.stem, "video_path": relative.as_posix(),
        "frame_rate_raw": rate, "frame_rate_fps": fps,
        "frame_count": len(times), "missing_timestamps": times.count(None),
        "timestamps_csv": timestamp_path.as_posix(),
        "audio_sample_rate_hz": audio.get("sample_rate"),
        "audio_start_sec": audio.get("start_time"),
        "video_width": video.get("width"), "video_height": video.get("height"),
        "duration_sec": info["format"].get("duration"),
        **associations(relative, files),
        "age": "", "sex": "", "clinical_status": "",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Folder containing one speaker's videos")
    parser.add_argument("--speaker-id", help="Defaults to the folder name")
    args = parser.parse_args()
    root = args.folder.resolve()
    speaker = args.speaker_id or root.name
    if not speaker or not all(c.isalnum() or c in "-_" for c in speaker):
        parser.error("Supply --speaker-id using letters, digits, underscores or hyphens")
    videos = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() == ".mp4")
    if not videos:
        parser.error(f"No MP4 files under {root}")
    output = DATA / "metadata" / speaker
    files = index_companions(root)
    rows = []
    for index, path in enumerate(videos, 1):
        print(f"[{index}/{len(videos)}] {path.relative_to(root)}")
        try:
            rows.append(extract(path, root, speaker, output, files))
        except FileNotFoundError as error:
            raise SystemExit(f"{error}. Check that ffprobe is on PATH.") from error
        except subprocess.CalledProcessError as error:
            raise SystemExit(f"{path}: {error.stderr}") from error
    table = output / "recording_metadata.csv"
    with table.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} videos, {len({r['utterance_id'] for r in rows})} distinct stems. {table}")


if __name__ == "__main__":
    main()
