"""Extract one TCD-TIMIT or GRID speaker using FFprobe."""
import wave
from concurrent.futures import ThreadPoolExecutor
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
    return json.loads(result.stdout), result.stderr.strip()


def index_companions(root):
    files = {}
    for path in root.rglob("*"):
        suffix = path.suffix.lower()
        if suffix not in {".align", ".txt", ".wav", ".mat"} or not path.is_file() or not path.stat().st_size:
            continue
        key = (path.stem.casefold(), suffix)
        files.setdefault(key, []).append(path.relative_to(root))
    return files


def associations(relative, files, dataset):
    transcript = ".align" if dataset == "GRID" else ".txt"
    fields = {"camera_angle": "single" if dataset == "GRID" else relative.parent.name}
    for suffix, field in [(transcript, "transcript_path"), (".wav", "audio_path"), (".mat", "mat_path")]:
        matches = files.get((relative.stem.casefold(), suffix), [])
        local = [p for p in matches if p.parent == relative.parent]
        candidates = local or matches
        if len(candidates) > 1:
            raise ValueError(f"Ambiguous {suffix} match for {relative}: {candidates}")
        fields[field] = candidates[0].as_posix() if candidates else ""
    fields["transcript_status"] = transcript[1:] + "_found" if fields["transcript_path"] else "unknown"
    return fields


def extract(path, root, speaker, output, files, dataset, source_id, label):
    relative = path.relative_to(root)
    info, errors = probe(path, "-show_streams", "-show_format", "-show_frames",
                         "-show_entries", "stream:format:frame=media_type,best_effort_timestamp_time")
    streams = info["streams"]
    video = next(s for s in streams if s["codec_type"] == "video")
    audio = next((s for s in streams if s["codec_type"] == "audio"), {})
    rate = video.get("avg_frame_rate")
    fps = float(Fraction(rate)) if rate not in (None, "0/0", "N/A") else None

    times = [f.get("best_effort_timestamp_time") for f in info.get("frames", [])
             if f["media_type"] == "video"]
    companions = associations(relative, files, dataset)
    wav_rate = wav_duration = None
    if companions["audio_path"]:
        with wave.open(str(root / companions["audio_path"])) as wav:
            wav_rate = wav.getframerate()
            wav_duration = wav.getnframes() / wav_rate
    timestamp_path = Path("timestamps") / relative.with_suffix(".csv")
    target = output / timestamp_path
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["frame_index", "timestamp_sec"])
        writer.writerows(enumerate(times))

    return {
        "dataset": dataset, "speaker_id": speaker,
        "source_speaker_id": source_id, "source_speaker_label": label,
        "wav_sample_rate_hz": wav_rate, "wav_duration_sec": wav_duration,
        "decode_status": "review" if errors or not times else "ok",
        "decode_error": " | ".join(errors.splitlines()[:3]),
        "recording_id": f"{speaker}/{relative.with_suffix('').as_posix()}",
        "utterance_id": path.stem, "video_path": relative.as_posix(),
        "frame_rate_raw": rate, "frame_rate_fps": fps,
        "frame_count": len(times), "missing_timestamps": times.count(None),
        "timestamps_csv": timestamp_path.as_posix(),
        "audio_sample_rate_hz": audio.get("sample_rate"),
        "audio_start_sec": audio.get("start_time"),
        "video_width": video.get("width"), "video_height": video.get("height"),
        "duration_sec": info["format"].get("duration"),
        **companions,
        "age": "", "sex": "", "clinical_status": "",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Folder containing one speaker's videos")
    parser.add_argument("--speaker-id", help="Defaults to the folder name")
    parser.add_argument("--dataset", choices=["TCD-TIMIT", "GRID"])
    parser.add_argument("--source-speaker-id", help="Original corpus identifier, e.g. s1")
    parser.add_argument("--source-speaker-label", help="Provider display name, e.g. Talker 1")
    args = parser.parse_args()
    root = args.folder.resolve()
    speaker = args.speaker_id or root.name
    if not speaker or not all(c.isalnum() or c in "-_" for c in speaker):
        parser.error("Supply --speaker-id using letters, digits, underscores or hyphens")
    videos = sorted(p for p in root.rglob("*") if p.suffix.lower() in {".mp4", ".mpg"} and p.is_file())
    if not videos:
        parser.error(f"No MP4 or MPG files under {root}")
    dataset = args.dataset
    if not dataset and all(p.parent.name in {"straightcam", "30degcam"} for p in videos):
        dataset = "TCD-TIMIT"
    if not dataset:
        parser.error("Specify --dataset GRID or --dataset TCD-TIMIT")
    if len({p.suffix.lower() for p in videos}) > 1:
        parser.error("Use a single original video format per speaker folder")
    source_id = args.source_speaker_id
    if dataset == "GRID":
        ids = {p.parent.parent.parent.name for p in videos if p.parent.parent.name == "video"}
        if len(ids) > 1 or (source_id and ids and source_id not in ids):
            parser.error(f"Check the GRID speaker folders: {ids}")
        source_id = source_id or next(iter(ids), None)
        if not source_id:
            parser.error("Supply --source-speaker-id for this GRID folder")
    source_id = source_id or root.name
    label = args.source_speaker_label or source_id
    output = DATA / "metadata" / speaker
    files = index_companions(root)

    def process(path):
        try:
            return extract(path, root, speaker, output, files, dataset, source_id, label)
        except subprocess.CalledProcessError as error:
            raise SystemExit(f"{path}: {error.stderr}") from error

    with ThreadPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(process, videos))
    print(f"Flagged for decode review: {sum(r['decode_status'] == 'review' for r in rows)}")
    table = output / "recording_metadata.csv"
    with table.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} videos, {len({r['utterance_id'] for r in rows})} distinct stems. {table}")


if __name__ == "__main__":
    main()
