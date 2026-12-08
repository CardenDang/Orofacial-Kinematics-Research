
import subprocess
import json
import pandas as pd
from fractions import Fraction
from pathlib import Path

video_path = "data/raw/pilot"

video_file = sorted(dataset_path.rglob("*.mp4"))

for video_path in video_files:
    print(video_path)

command = [
    "ffprobe",
    "-v", "error",
    "-show_streams",
    "-show_format",
    "-of", "json",
    video_path
]

result = subprocess.run(
    command,
    capture_output=True,
    text=True,
    check=True
)

metadata = json.loads(result.stdout)

print(json.dumps(metadata, indent=4))

# Isolating specific technical metadata
video_stream = next(
    stream for stream in metadata["streams"]
    if stream["codec_type"] == "video"
)

audio_stream = next(
    (
        stream for stream in metadata["streams"]
        if stream["codec_type"] == "audio"
    ),
    {}
)

print("Video width:", video_stream.get("width"))
print("Video height:", video_stream.get("height"))
print("Frame rate:", video_stream.get("avg_frame_rate"))
print("Audio sample rate:", audio_stream.get("sample_rate"))
print("Duration:", metadata["format"].get("duration"))

fps_raw = video_stream.get("avg_frame_rate")

fps = (
    float(Fraction(fps_raw))
    if fps_raw not in (None, "0/0", "N/A")
    else None
)

recording = {
    "recording_id": "TEST001",
    "dataset": "Test Dataset",
    "video_path": video_path,
    "frame_rate_raw": fps_raw,
    "frame_rate_fps": fps,
    "audio_sample_rate_hz": audio_stream.get("sample_rate"),
    "video_width": video_stream.get("width"),
    "video_height": video_stream.get("height"),
    "duration_sec": metadata["format"].get("duration")
}

df = pd.DataFrame([recording])

print(df)

# Export CSV file
df.to_csv("data/metadata/recording_metadata.csv", index=False)

print("Metadata successfully exported!")
