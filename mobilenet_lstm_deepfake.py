import cv2
import numpy as np
from tensorflow.keras.preprocessing.image import img_to_array

# ------------------------------
# Configuration
# ------------------------------
FRAME_COUNT = 20           # number of frames to sample
IMG_SIZE = 224             # input size (MobileNet standard)
DETECTION_SCALE = 1.1      # face detector scale
MIN_NEIGHBORS = 5          # face detector threshold

# Haar cascade for face detection
FACE_CASCADE = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)


# ------------------------------
# Helper Functions
# ------------------------------

def detect_and_crop_face(frame):
    """
    Detects the largest face in the frame and returns the cropped face region.
    If no face detected → return None.
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = FACE_CASCADE.detectMultiScale(gray, DETECTION_SCALE, MIN_NEIGHBORS)

    if len(faces) == 0:
        return None

    # Select largest detected face
    x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
    face = frame[y:y + h, x:x + w]
    return face


def preprocess_frame(frame):
    """
    Preprocess a frame:
    - detect face
    - resize
    - Canny edge detection
    - convert to MobileNet input format
    """
    face = detect_and_crop_face(frame)
    if face is None:
        return None

    # Resize to model size
    face = cv2.resize(face, (IMG_SIZE, IMG_SIZE))

    # Convert to grayscale before Canny
    gray = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)

    # Canny edges
    edges = cv2.Canny(gray, 100, 200)

    # MobileNet expects 3 channels → stack edges
    edges_3ch = np.stack([edges, edges, edges], axis=-1)

    # Convert to array and normalize
    arr = img_to_array(edges_3ch) / 255.0
    return arr


def uniform_frame_indices(total_frames, target_frames):
    """
    Picks frame indices evenly spaced in the video.
    """
    if total_frames < target_frames:
        return list(range(total_frames))  # use all frames
    return np.linspace(0, total_frames - 1, target_frames, dtype=int)


def load_frames_for_video(video_path):
    """
    Extracts frames uniformly and preprocesses them.
    Returns array of shape: (FRAME_COUNT, IMG_SIZE, IMG_SIZE, 3)
    """
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if total_frames == 0:
        cap.release()
        raise ValueError("Video contains 0 frames.")

    frame_ids = uniform_frame_indices(total_frames, FRAME_COUNT)
    processed_frames = []

    for fid in frame_ids:
        cap.set(cv2.CAP_PROP_POS_FRAMES, fid)
        success, frame = cap.read()

        if not success:
            continue

        processed = preprocess_frame(frame)
        if processed is not None:
            processed_frames.append(processed)

    cap.release()

    # If not enough face-detected frames → pad last frame
    if len(processed_frames) == 0:
        raise ValueError("No faces detected in video.")

    while len(processed_frames) < FRAME_COUNT:
        processed_frames.append(processed_frames[-1])

    return np.array(processed_frames, dtype=np.float32)


# ------------------------------
# Prediction Function
# ------------------------------

def predict_video(video_path, model):
    """
    Main function called by Flask app:
    - loads frames
    - stacks into model input
    - returns ("Fake"/"Real", confidence%)
    """
    frames = load_frames_for_video(video_path)

    # Add batch dimension → (1, 20, 224, 224, 3)
    input_tensor = np.expand_dims(frames, axis=0)

    preds = model.predict(input_tensor)[0]  # e.g., [0.85] fake probability

    fake_prob = float(preds[0])
    real_prob = 1 - fake_prob

    if fake_prob >= 0.5:
        return "Fake", fake_prob * 100
    else:
        return "Real", real_prob * 100
