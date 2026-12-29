"""Rebuild project-wide CSVs from per-speaker files. Run python src/build_master_metadata.py."""
import csv
from pathlib import Path
from tempfile import NamedTemporaryFile

DATA = Path(__file__).resolve().parents[1] / "data"
IDENTITY = ["speaker_id", "dataset", "source_speaker_id", "source_speaker_label"]
ATTRIBUTES = IDENTITY + ["age", "sex", "clinical_status"]


def collect(folder, filename, parent=None):
    """Read one row per speaker/recording and check links to the previous stage."""
    rows = {}
    for path in sorted(folder.glob(f"*/{filename}")):
        with path.open(encoding="utf-8-sig", newline="") as file:
            reader = csv.DictReader(file, strict=True)
            fields = reader.fieldnames or []
            required = {"speaker_id", "recording_id", "utterance_id"}
            if parent is None:
                required.add("dataset")
            if not required.issubset(fields) or len(fields) != len(set(fields)):
                raise ValueError(f"Invalid header in {path}")
            for row in reader:
                key = (row["speaker_id"], row["recording_id"])
                if (None in row or None in row.values() or key[0] != path.parent.name
                        or not key[1] or not row["utterance_id"] or key in rows):
                    raise ValueError(f"Invalid or duplicate recording {key} in {path}:{reader.line_num}")
                if parent is not None:
                    if key not in parent:
                        raise ValueError(f"{key} in {path} is missing from the previous stage")
                    source = parent[key]
                    for field in [*IDENTITY, "utterance_id", "camera_angle", "video_path"]:
                        if row.get(field) and source.get(field) and row[field] != source[field]:
                            raise ValueError(f"Conflicting {field} for {key} in {path}")
                        if source.get(field):
                            row[field] = source[field]
                if not row.get("dataset"):
                    raise ValueError(f"Missing dataset for {key}")
                rows[key] = row
    return rows


def write_table(path, rows, columns):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = dict.fromkeys(columns)
    for row in rows:
        fields.update(dict.fromkeys(row))
    file = NamedTemporaryFile(dir=path.parent, delete=False, mode="w", newline="", encoding="utf-8")
    tmp = Path(file.name)
    try:
        with file:
            writer = csv.DictWriter(file, fieldnames=list(fields))
            writer.writeheader()
            writer.writerows(rows)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def build(data=DATA, *, qc_only=False):
    metadata, pilot = data / "metadata", data / "pilot"
    recordings = collect(metadata, "recording_metadata.csv")
    if not recordings:
        raise ValueError("No speaker recording metadata found")
    speakers = {}
    for (speaker, _), row in recordings.items():
        info = speakers.setdefault(speaker, {})
        for field in ATTRIBUTES:
            value = row.get(field, "")
            if value:
                if field in info and info[field] != value:
                    raise ValueError(f"Conflicting {field} for {speaker}")
                info[field] = value
    selected = collect(pilot, "pilot_selection.csv", recordings)
    reviews = collect(pilot, "pilot_qc.csv", selected)
    base = [*IDENTITY, "recording_id", "utterance_id", "camera_angle", "video_path"]
    if not qc_only:
        write_table(metadata / "master_recording_metadata.csv", recordings.values(), base)
        write_table(metadata / "speaker_metadata.csv", speakers.values(), ATTRIBUTES)
        write_table(pilot / "master_pilot_selection.csv", selected.values(), base + ["duration_group", "selection_seed"])
    write_table(pilot / "master_pilot_qc.csv", reviews.values(), base + ["qc_status", "notes"])
    return len(speakers), len(recordings), len(selected), len(reviews)


if __name__ == "__main__":
    try:
        print("{} speakers, {} recordings, {} selected videos, {} reviews".format(*build()))
    except (OSError, ValueError, csv.Error) as error:
        raise SystemExit(str(error)) from error
