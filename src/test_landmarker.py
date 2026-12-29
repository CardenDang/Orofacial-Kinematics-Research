
import mediapipe as mp # Imports dependencies
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python import vision

model_path = "models/face_landmarker.task" # Tells MediaPipe where the downloaded model is stores

options = vision.FaceLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path=model_path
    ),
    running_mode=vision.RunningMode.IMAGE, # IMAGE, VIDEO< and LIVE_STREAM, using IMAGE to validate then moving onto VIDEO
    num_faces=1 # Tells MediaPipe to detect a max of one face per recording
)

# Loads the pretrained model into memory and creates the detector
with vision.FaceLandmarker.create_from_options(options) as landmarker:
    print("Face Landmarker initialized successfully!")
