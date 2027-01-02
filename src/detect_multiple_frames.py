
import cv2
import json
import mediapipe as mp
from pathlib import Path
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python import vision

# 1. Configuration

video_path = "data/raw/pilot/05F/s4.mpg_6000.part1/s4/video/mpg_6000/bbae9n.mpg"
model_path = "models/face_landmarker.task"

# dataset_speakerID_utteranceID_cameraView (straightcam is specific to TCD-TIMIT)
recording_id = "THE-GRID_05F_s4_frontal"

frame_indices = [0, 15, 30, 45, 60]

# 2. Create output directory

output_path = Path("outputs/annotated_frames") / recording_id
output_path.mkdir(parents=True, exist_ok=True)
source = output_path / "source.json"
task1_id = Path(video_path).resolve().relative_to(
    Path("data/raw/pilot").resolve()
).with_suffix("").as_posix()
if source.exists():
    if json.loads(source.read_text(encoding="utf-8"))["recording_id"] != task1_id:
        raise ValueError("Choose a new annotation folder for this recording to avoid mixing frames.")
elif any(output_path.glob("frame_*_original.jpg")):
    raise ValueError("Existing frames have no source.json. Choose a new annotation folder.")
else:
    source.write_text(json.dumps({"recording_id": task1_id}), encoding="utf-8")

# 3. Define speech-related landmarks

selected_landmarks = {
    "upper_lip": 0,
    "lower_lip": 17,
    "right_mouth_corner": 61,
    "left_mouth_corner": 291,
    "inner_upper_lip": 13,
    "inner_lower_lip": 14,
    "central_chin": 152
}

# 4. Define head-motion reference landmarks

reference_landmarks = {
    "forehead": 10,
    "nasal_bridge": 168,
    "nose_tip": 1,
    "right_eye_corner": 33,
    "left_eye_corner": 263
}

# 5. Open video

cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    raise RuntimeError("Could not open video.")

total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
fps = cap.get(cv2.CAP_PROP_FPS)

print("Recording ID:", recording_id)
print("Total frames:", total_frames)
print("Video FPS:", fps)

# 6. Configure MediaPipe

options = vision.FaceLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path=model_path
    ),
    running_mode=vision.RunningMode.IMAGE,
    num_faces=1
)

successful_frames = 0
failed_frames = []

# 7. Initialize the model once

try:
    with vision.FaceLandmarker.create_from_options(
        options
    ) as landmarker:

        # 8. Loop through requested frames

        for frame_index in frame_indices:

            print(f"\nProcessing frame {frame_index}")

            # Validate frame index

            if frame_index < 0 or (
                total_frames > 0
                and frame_index >= total_frames
            ):
                print("Invalid frame index.")
                failed_frames.append(frame_index)
                continue

            # 9. Extract frame

            cap.set(
                cv2.CAP_PROP_POS_FRAMES,
                frame_index
            )

            success, frame = cap.read()

            if not success:
                print("Could not read frame.")
                failed_frames.append(frame_index)
                continue

            # Save original frame

            cv2.imwrite(
                str(output_path /
                    f"frame_{frame_index:04d}_original.jpg"),
                frame
            )

            # 10. Convert frame to RGB

            rgb_frame = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb_frame
            )

            # 11. Detect facial landmarks

            result = landmarker.detect(mp_image)

            if not result.face_landmarks:
                print("No face detected.")
                failed_frames.append(frame_index)
                continue

            landmarks = result.face_landmarks[0]

            print("Number of landmarks:", len(landmarks))

            if len(landmarks) != 478:
                print("Unexpected landmark count.")
                failed_frames.append(frame_index)
                continue

            height, width = frame.shape[:2]

            # 12. Draw all facial landmarks

            annotated_frame = frame.copy()

            for landmark in landmarks:

                x = int(landmark.x * width)
                y = int(landmark.y * height)

                cv2.circle(
                    annotated_frame,
                    (x, y),
                    2,
                    (0, 255, 0),
                    -1
                )

            # 13. Draw selected landmarks

            selected_frame = frame.copy()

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
                        selected_frame,
                        (x, y),
                        4,
                        color,
                        -1
                    )

                    cv2.putText(
                        selected_frame,
                        str(index),
                        (x + 7, y - 7),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        color,
                        1
                    )

                    print(
                        f"{name} ({index}): "
                        f"x={landmark.x:.6f}, "
                        f"y={landmark.y:.6f}, "
                        f"z={landmark.z:.6f}"
                    )

            # 14. Save annotated images

            saved_all = cv2.imwrite(
                str(output_path /
                    f"frame_{frame_index:04d}_all_landmarks.jpg"),
                annotated_frame
            )

            saved_selected = cv2.imwrite(
                str(output_path /
                    f"frame_{frame_index:04d}_selected_landmarks.jpg"),
                selected_frame
            )

            if saved_all and saved_selected:
                successful_frames += 1
                print("Frame processing completed!")
            else:
                failed_frames.append(frame_index)
                print("Could not save annotated images.")

finally:
    # 15. Release video resources
    cap.release()

# 16. Print experiment summary

print("\n----- PROCESSING SUMMARY -----")
print("Recording ID:", recording_id)
print("Requested frames:", len(frame_indices))
print("Successful frames:", successful_frames)
print("Failed frames:", failed_frames)

success_rate = (
    successful_frames / len(frame_indices)
) * 100 if frame_indices else 0

print(f"Processing success rate: {success_rate:.2f}%")
print("Output directory:", output_path)
