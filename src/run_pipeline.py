"""Run extraction, pilot selection and review, resuming completed stages by default."""
import argparse
import csv
from pathlib import Path
import re
import subprocess
import sys

SRC = Path(__file__).resolve().parent
DATA = SRC.parent / "data"


def run(script, *args):
    subprocess.run([sys.executable, SRC / script, *args], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("speaker", help="Local folder name under data/raw/pilot")
    parser.add_argument("--dataset", choices=["GRID", "TCD-TIMIT"])
    parser.add_argument("--source-speaker-id", help="Original ID such as s2")
    parser.add_argument("--source-speaker-label", help="Provider label such as Talker 2")
    parser.add_argument("--seed", type=int, help="Selection seed (default 42)")
    size = parser.add_mutually_exclusive_group()
    size.add_argument("--count", type=int, help="GRID utterances (default 15)")
    size.add_argument("--per-group", type=int, help="TCD-TIMIT per duration group (default 5)")
    parser.add_argument("--prepare-only", action="store_true", help="Prepare playback and exit")
    parser.add_argument("--no-browser", action="store_true", help="Print the local reviewer URL")
    args = parser.parse_args()
    speaker = args.speaker
    if not re.fullmatch(r"[\w-]+", speaker):
        parser.error("Invalid speaker folder name")
    raw = DATA / "raw" / "pilot" / speaker
    metadata = DATA / "metadata" / speaker / "recording_metadata.csv"
    pilot = DATA / "pilot" / speaker
    selection = pilot / "pilot_selection.csv"
    if not raw.is_dir():
        parser.error(f"Missing speaker folder: {raw}")
    if any(n is not None and n < 1 for n in (args.count, args.per_group)):
        parser.error("Sample sizes must be positive")

    existing = selection if selection.exists() else metadata
    previous = {}
    if existing.exists():
        with existing.open(encoding="utf-8-sig", newline="") as file:
            previous = next(csv.DictReader(file), None)
        if not previous or previous.get("speaker_id") != speaker:
            parser.error(f"Empty or mismatched speaker in {existing}")
        for key in ("dataset", "source_speaker_id", "source_speaker_label"):
            value = getattr(args, key)
            if value and previous.get(key) and previous[key] != value:
                parser.error(f"{key} conflicts with {existing}. Existing files were preserved.")
    dataset = args.dataset or previous.get("dataset")
    if not dataset:
        parser.error("For a new speaker specify --dataset GRID or --dataset TCD-TIMIT")
    if (dataset == "GRID" and args.per_group is not None) or (dataset == "TCD-TIMIT" and args.count is not None):
        parser.error("Use --count for GRID or --per-group for TCD-TIMIT")
    if selection.exists():
        with selection.open(encoding="utf-8-sig", newline="") as file:
            rows = list(csv.DictReader(file))
        if ((args.seed is not None and previous.get("selection_seed") != str(args.seed))
                or (args.count is not None and len(rows) != args.count)
                or (args.per_group is not None and len(rows) != 6 * args.per_group)):
            parser.error("Sampling options conflict with the saved selection. Omit them to resume.")
    if not selection.exists() and (pilot / "pilot_qc.csv").exists():
        parser.error("Found reviews without their selection. Restore pilot_selection.csv before resuming.")

    if metadata.exists():
        print("[1/4] Reusing metadata", flush=True)
    else:
        print("[1/4] Extracting metadata", flush=True)
        options = ["--dataset", dataset]
        source = args.source_speaker_id or previous.get("source_speaker_id")
        label = args.source_speaker_label or previous.get("source_speaker_label")
        if source:
            options.extend(["--source-speaker-id", source])
            if dataset == "GRID" and not label and re.fullmatch(r"s[0-9]+", source):
                label = f"Talker {int(source[1:])}"
        if label:
            options.extend(["--source-speaker-label", label])
        run("extract_metadata.py", raw, *options)

    if selection.exists():
        print("[2/4] Reusing pilot selection", flush=True)
    else:
        print("[2/4] Selecting utterances", flush=True)
        options = []
        for key in ("seed", "count", "per_group"):
            if getattr(args, key) is not None:
                options.extend(["--" + key.replace("_", "-"), str(getattr(args, key))])
        run("select_pilot.py", speaker, *options)

    print("[3/4] Updating master tables", flush=True)
    run("build_master_metadata.py")
    print("[4/4] Preparing review", flush=True)
    flags = []
    if args.prepare_only:
        flags.append("--prepare-only")
    if args.no_browser:
        flags.append("--no-browser")
    run("review_pilot.py", speaker, *flags)


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as error:
        sys.exit(error.returncode)
    except KeyboardInterrupt:
        sys.exit(130)
