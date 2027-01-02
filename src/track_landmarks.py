
import cv2
import mediapipe as mp
import subprocess
import json
import csv
import math

from pathlib import Path
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python import vision


# 1. Configuration

video_path = "data/raw/01F/Clips/straightcam/sa1.mp4"

recording_id = "TCD-TIMIT_01F_sa1_straightcam"

model_path = "models/face_landmarker.task"

processing_version = "v0.4"

expected_landmarks = 478


# 2. Define selected speech landmarks

selected_landmarks = {
    "upper_lip": 0,
    "lower_lip": 17,
    "right_mouth_corner": 61,
    "left_mouth_corner": 291,
    "inner_upper_lip": 13,
    "inner_lower_lip": 14,
    "central_chin": 152
}

# Add your validated lateral chin indices here.


# 3. Define reference landmarks

reference_landmarks = {
    "forehead": 10,
    "nasal_bridge": 168,
    "nose_tip": 1,
    "right_eye_corner": 33,
    "left_eye_corner": 263
}


# 4. Create output directories

raw_dir = Path("data/landmarks_raw")
video_dir = Path("outputs/annotated_videos")

raw_dir.mkdir(parents=True, exist_ok=True)
video_dir.mkdir(parents=True, exist_ok=True)

csv_path = raw_dir / f"{recording_id}_raw_landmarks.csv"

annotated_video_path = (
    video_dir / f"{recording_id}_annotated.mp4"
)


# 5. Extract actual frame timestamps using FFprobe

command = [
    "ffprobe",
    "-v", "error",
    "-select_streams", "v:0",
    "-show_frames",
    "-show_entries",
    "frame=best_effort_timestamp_time",
    "-of", "json",
    video_path
]

probe_result = subprocess.run(
    command,
    capture_output=True,
    text=True,
    check=True
)

frame_metadata = json.loads(probe_result.stdout)

timestamps = []

for frame_info in frame_metadata["frames"]:

    timestamp = frame_info.get(
        "best_effort_timestamp_time"
    )

    if timestamp is None:
        raise RuntimeError("Missing frame timestamp.")

    timestamps.append(float(timestamp))

if not timestamps:
    raise RuntimeError("No timestamps extracted.")

if not all(math.isfinite(t) for t in timestamps):
    raise RuntimeError("Invalid frame timestamps.")

if any(
    b <= a
    for a, b in zip(timestamps, timestamps[1:])
):
    raise RuntimeError(
        "Frame timestamps are not strictly increasing."
    )

print("Extracted timestamps:", len(timestamps))


# 6. Open the video

cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    raise RuntimeError("Could not open video.")

fps = cap.get(cv2.CAP_PROP_FPS)

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

total_frames = int(
    cap.get(cv2.CAP_PROP_FRAME_COUNT)
)

if not math.isfinite(fps) or fps <= 0:
    cap.release()
    raise RuntimeError("Invalid video frame rate.")

print("Recording ID:", recording_id)
print("Reported frames:", total_frames)
print("FPS:", fps)
print("Resolution:", width, "x", height)


# 7. Configure annotated video writer

fourcc = cv2.VideoWriter_fourcc(*"mp4v")

writer = cv2.VideoWriter(
    str(annotated_video_path),
    fourcc,
    fps,
    (width, height)
)

if not writer.isOpened():
    cap.release()
    raise RuntimeError("Could not create output video.")


# 8. Configure MediaPipe VIDEO mode

options = vision.FaceLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path=model_path
    ),
    running_mode=vision.RunningMode.VIDEO,
    num_faces=1,
    min_face_detection_confidence=0.5,
    min_face_presence_confidence=0.5,
    min_tracking_confidence=0.5
)


# 9. Define CSV column headers

fieldnames = [
    "recording_id",
    "frame_index",
    "timestamp_sec",
    "timestamp_ms",
    "face_detected",
    "landmark_count",
    "quality_flag",
    "processing_version"
]

for index in range(expected_landmarks):

    fieldnames.extend([
        f"lm_{index:03d}_x",
        f"lm_{index:03d}_y",
        f"lm_{index:03d}_z"
    ])


# 10. Initialize tracking counters

frame_index = 0
successful_frames = 0
failed_frames = 0

previous_timestamp_ms = -1


# 11. Start continuous tracking

try:

    with open(
        csv_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as csv_file:

        csv_writer = csv.DictWriter(
            csv_file,
            fieldnames=fieldnames
        )

        csv_writer.writeheader()

        with vision.FaceLandmarker.create_from_options(
            options
        ) as landmarker:

            # Reads every consecutive frame until the video ends
            while True:

                success, frame = cap.read()

                if not success:
                    break

                if frame_index >= len(timestamps):
                    raise RuntimeError(
                        "More decoded frames than timestamps."
                    )

                # 12. Retrieve frame timestamp

                timestamp_sec = timestamps[frame_index]

                # MediaPipe requires increasing integer
                # timestamps in milliseconds.

                timestamp_ms = round(
                    (timestamp_sec - timestamps[0]) * 1000
                )

                timestamp_ms = max(
                    timestamp_ms,
                    previous_timestamp_ms + 1
                )

                previous_timestamp_ms = timestamp_ms


                # 13. Convert image format

                rgb_frame = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2RGB
                )

                mp_image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=rgb_frame
                )


                # 14. Detect and track landmarks
                # Media Pipe receives both image and time position

                result = landmarker.detect_for_video(
                    mp_image,
                    timestamp_ms
                )


                # 15. Initialize frame record

                row = {
                    "recording_id": recording_id,
                    "frame_index": frame_index,
                    "timestamp_sec": timestamp_sec, # Original FFprobe frame presentation timestamp for research analysis
                    "timestamp_ms": timestamp_ms, # Relative integer timestamp supplied to MediaPipe
                    "face_detected": False,
                    "landmark_count": 0,
                    "quality_flag": "no_face",
                    "processing_version": processing_version
                }

                annotated_frame = frame.copy()


                # 16. Process successful detections
                # If unsuccessful, still records the row for that frame

                if result.face_landmarks:

                    landmarks = result.face_landmarks[0]

                    row["face_detected"] = True
                    row["landmark_count"] = len(landmarks)

                    if len(landmarks) == expected_landmarks:

                        row["quality_flag"] = "detected"

                        successful_frames += 1

                        # Save all 478 raw landmarks

                        for index, landmark in enumerate(
                            landmarks
                        ):

                            row[f"lm_{index:03d}_x"] = landmark.x
                            row[f"lm_{index:03d}_y"] = landmark.y
                            row[f"lm_{index:03d}_z"] = landmark.z


                        # Draw selected landmark groups

                        landmark_groups = [
                            (selected_landmarks, (0, 255, 0)),
                            (reference_landmarks, (255, 0, 0))
                        ]

                        for group, color in landmark_groups:

                            for name, index in group.items():

                                landmark = landmarks[index]

                                x = int(landmark.x * width)
                                y = int(landmark.y * height)

                                cv2.circle(
                                    annotated_frame,
                                    (x, y),
                                    3,
                                    color,
                                    -1
                                )

                                cv2.putText(
                                    annotated_frame,
                                    str(index),
                                    (x + 5, y - 5),
                                    cv2.FONT_HERSHEY_SIMPLEX,
                                    0.4,
                                    color,
                                    1
                                )

                    else:

                        row["quality_flag"] = (
                            "unexpected_landmark_count"
                        )

                        failed_frames += 1

                else:

                    failed_frames += 1


                # 17. Add frame information to video

                cv2.putText(
                    annotated_frame,
                    f"Frame: {frame_index}",
                    (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 255, 255),
                    1
                )

                cv2.putText(
                    annotated_frame,
                    f"Time: {timestamp_sec:.3f}s",
                    (10, 45),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 255, 255),
                    1
                )

                cv2.putText(
                    annotated_frame,
                    row["quality_flag"],
                    (10, 65),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 255, 255),
                    1
                )


                # 18. Save frame results

                csv_writer.writerow(row)

                writer.write(annotated_frame)

                frame_index += 1

                if frame_index % 30 == 0:

                    print(
                        f"Processed {frame_index} frames"
                    )

finally:

    cap.release()
    writer.release()


# 19. Verify frame count

if frame_index != len(timestamps):

    raise RuntimeError(
        "Decoded frame count does not match "
        "FFprobe timestamp count. "
        "Treat generated outputs as unverified."
    )


# 20. Print processing summary

print("\n----- TRACKING SUMMARY -----")

print("Recording ID:", recording_id)
print("Processed frames:", frame_index)
print("Successful frames:", successful_frames)
print("Failed frames:", failed_frames)

if frame_index > 0:

    success_rate = (
        successful_frames / frame_index
    ) * 100

    print(f"Detection rate: {success_rate:.2f}%")

print("Raw landmark CSV:", csv_path)
print("Annotated video:", annotated_video_path)

print("Continuous tracking completed!")