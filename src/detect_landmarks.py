
import cv2
import mediapipe as mp
from pathlib import Path
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python import vision

# 1. Define file paths
video_path = "data/raw/pilot/01F/Clips/straightcam/sa1.mp4"
frame_index = 60
model_path = "models/face_landmarker.task"

video_file = Path(video_path)

recording_id = (
    f"{video_file.parents[2].name}_"
    f"{video_file.parent.name}_"
    f"{video_file.stem}"
)

output_path = Path("outputs/annotated_frames") / recording_id


output_path.mkdir(parents=True, exist_ok=True)

# 2. Open the video
cap = cv2.VideoCapture(video_path) # VideoCapture() creates an object that allows OpenCV to access your video

if not cap.isOpened():
    raise RuntimeError("Could not open video.")

# 3. Extract a specific video frame

total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) # Retrieves the reported number of video frames
fps = cap.get(cv2.CAP_PROP_FPS) # Retrieves the reported frame rate

print("Total frames:", total_frames)
print("Video FPS:", fps)

if not 0 <= frame_index < total_frames:
    cap.release()
    raise ValueError("Invalid frame index.")

cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index) # Seeks to the requested frame

success, frame = cap.read() # Decodes the frame
cap.release()

if not success:
    raise RuntimeError("Could not read video frame.")

print("Extracted frame:", frame_index)

# 4. Convert BGR to RGB
rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) # OpenCV and MediaPipe use different color channel conventions, we convert so MediaPipe receives expected color

# 5. Create a MediaPipe image
mp_image = mp.Image(
    image_format=mp.ImageFormat.SRGB,
    data=rgb_frame
)

# 6. Configure Face Landmarker
options = vision.FaceLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path=model_path
    ),
    running_mode=vision.RunningMode.IMAGE,
    num_faces=1
)

# 7. Detect facial landmarks
with vision.FaceLandmarker.create_from_options(options) as landmarker:
    result = landmarker.detect(mp_image) # Running the pretrained model, main machine learning operation AKA inference
# Inference: supplying new input data to an already trained model and obtaining predictions

# 8. Check whether a face was detected
if not result.face_landmarks:
    raise RuntimeError("No face detected.")

landmarks = result.face_landmarks[0] # Accessing the landmarks
# We configured num_faces=1 so we access the first detected face using [0]

print("Number of landmarks:", len(landmarks))

# 9. Get image dimensions
height, width = frame.shape[:2]

# 10. Draw every landmark
annotated_frame = frame.copy()

# Each landmark contains x, y, z coordinate values
# Converting normalized coordinates into pixels
# MediaPipe returns X and Y coordinates relative to image dimensions rather than directly in pixels
for index, landmark in enumerate(landmarks):
    x = int(landmark.x * width)
    y = int(landmark.y * height)

    # Drawing landmarks, for loop repeats for every detected facial landmark
    # annotated_frame: image to draw on
    # (x, y): landmark position
    # 2: circle radius in pixels
    # (0, 255, 0): green color in BGR format
    # -1: fill the circle
    cv2.circle(
        annotated_frame,
        (x, y),
        2,
        (0, 255, 0),
        -1
    )

# 11. Save original and annotated frames
cv2.imwrite(
    str(output_path / f"frame_{frame_index:04d}_original.jpg"),
    frame
)

cv2.imwrite(
    str(output_path / f"frame_{frame_index:04d}_all_landmarks.jpg"),
    annotated_frame
)

# 12. Print an example landmark
print("Landmark 0:")
print("X:", landmarks[0].x)
print("Y:", landmarks[0].y)
print("Z:", landmarks[0].z)

print("Facial landmark detection completed!")

# Identify speech-specific landmark indices

# 13. Define preliminary speech-related landmarks
selected_landmarks = {
    "upper_lip": 0,
    "lower_lip": 17,
    "right_mouth_corner": 61,
    "left_mouth_corner": 291,
    "inner_upper_lip": 13,
    "inner_lower_lip": 14,
    "central_chin": 152
}

# 14. Define head-motion reference landmarks

reference_landmarks = {
    "forehead": 10,
    "nasal_bridge": 168,
    "nose_tip": 1,
    "right_eye_corner": 33,
    "left_eye_corner": 263
}

# 15. Create a new annotated image

selected_frame = frame.copy()

landmark_groups = [
    (selected_landmarks, (0, 255, 0)),
    (reference_landmarks, (255, 0, 0))
]

# 16. Draw and label selected landmarks

for group, color in landmark_groups:
    # Retrieves anatomical name and corresponding index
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

        print(f"{name} ({index}): "
              f"x={landmark.x:.6f}, "
              f"y={landmark.y:.6f}, "
              f"z={landmark.z:.6f}")

# 17. Save the selected landmark visualization

cv2.imwrite(
    str(output_path / f"frame_{frame_index:04d}_selected_landmarks.jpg"),
    selected_frame
)

print("Selected landmark visualization completed!")