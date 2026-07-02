import streamlit as st
import cv2
import numpy as np
from ultralytics import YOLO
import os
import time
from datetime import datetime
from PIL import Image
import json
import tempfile
import torch

# Dynamically select GPU (CUDA) if available, otherwise fallback to CPU
DEVICE = 0 if torch.cuda.is_available() else "cpu"

# Define paths for models
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
GUN_MODEL_PATH = os.path.join(BASE_DIR, "Gun_Best_Weight.pt")
TRASH_MODEL_PATH = os.path.join(BASE_DIR, "Trashv11s.pt")
CRACK_MODEL_PATH = os.path.join(BASE_DIR, "best.pt")

# Folder to save captured faces
FACES_DIR = "captured_faces"
os.makedirs(FACES_DIR, exist_ok=True)
LOG_FILE = os.path.join(FACES_DIR, "log.json")

# Streamlit App Styling configuration
st.set_page_config(
    page_title="Urban AI Detection Dashboard",
    page_icon="🌆",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Premium CSS Injection
st.markdown("""
<style>
    /* Dark Theme Core Styles */
    .stApp {
        background-color: #0E1117;
        color: #F0F2F6;
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }
    
    /* Header and Title Styles */
    h1, h2, h3 {
        color: #FFFFFF !important;
        font-weight: 700 !important;
    }
    .main-title {
        background: linear-gradient(90deg, #FF4B4B 0%, #FF8F00 50%, #4CAF50 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2.8rem !important;
        font-weight: 800;
        margin-bottom: 0.5rem;
    }
    .sub-title {
        color: #A0AEC0;
        font-size: 1.1rem;
        margin-bottom: 2rem;
    }
    
    /* Glassmorphism Cards */
    .card {
        background: rgba(26, 32, 44, 0.65);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 12px;
        padding: 1.5rem;
        margin-bottom: 1rem;
        backdrop-filter: blur(10px);
    }
    
    /* Alert Status Cards */
    .alert-card {
        padding: 1rem;
        border-radius: 8px;
        margin-bottom: 1rem;
        font-weight: 600;
        display: flex;
        align-items: center;
        gap: 10px;
    }
    .alert-weapon {
        background-color: rgba(255, 75, 75, 0.15);
        border: 1px solid rgba(255, 75, 75, 0.5);
        color: #FF4B4B;
    }
    .alert-trash {
        background-color: rgba(255, 143, 0, 0.15);
        border: 1px solid rgba(255, 143, 0, 0.5);
        color: #FF8F00;
    }
    .alert-crack {
        background-color: rgba(76, 175, 80, 0.15);
        border: 1px solid rgba(76, 175, 80, 0.5);
        color: #4CAF50;
    }
    .normal-card {
        background-color: rgba(46, 125, 50, 0.1);
        border: 1px solid rgba(46, 125, 50, 0.3);
        color: #81C784;
    }
    
    /* Custom Sidebar styling */
    .css-1d391kg {
        background-color: #1A1F2C;
    }
</style>
""", unsafe_allow_html=True)


# Load logs helper functions
def load_log():
    if os.path.exists(LOG_FILE):
        try:
            with open(LOG_FILE, "r") as f:
                return json.load(f)
        except Exception:
            return []
    return []

def save_to_log(violation_type, details, face_filename, full_filename):
    log = load_log()
    log.append({
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "violation_type": violation_type,
        "details": details,
        "face_img": face_filename,
        "full_img": full_filename
    })
    with open(LOG_FILE, "w") as f:
        json.dump(log, f, indent=4)

def delete_log_entry(index):
    log = load_log()
    if 0 <= index < len(log):
        entry = log.pop(index)
        # Try to delete associated files
        for key in ["face_img", "full_img"]:
            if entry.get(key):
                file_path = os.path.join(FACES_DIR, entry[key])
                if os.path.exists(file_path):
                    try:
                        os.remove(file_path)
                    except Exception:
                        pass
        with open(LOG_FILE, "w") as f:
            json.dump(log, f, indent=4)
        return True
    return False

def clear_all_logs():
    log = load_log()
    for entry in log:
        for key in ["face_img", "full_img"]:
            if entry.get(key):
                file_path = os.path.join(FACES_DIR, entry[key])
                if os.path.exists(file_path):
                    try:
                        os.remove(file_path)
                    except Exception:
                        pass
    with open(LOG_FILE, "w") as f:
        json.dump([], f, indent=4)
    return True


# Cached Model Loader
@st.cache_resource
def load_yolo_model(path, model_name):
    if not os.path.exists(path):
        st.sidebar.error(f"❌ Weight file not found for {model_name} at: {path}")
        return None
    try:
        model = YOLO(path)
        return model
    except Exception as e:
        st.sidebar.error(f"❌ Error loading {model_name}: {e}")
        return None


# Load models
gun_model = load_yolo_model(GUN_MODEL_PATH, "Weapon Detector (YOLOv11s)")
trash_model = load_yolo_model(TRASH_MODEL_PATH, "Trash Detector (YOLOv11s)")
crack_model = load_yolo_model(CRACK_MODEL_PATH, "Road Crack Detector (YOLOv11m)")


# Face Detection Wrapper
def detect_faces(image_bgr, backend="Mediapipe"):
    """
    Detects faces in a BGR image.
    Returns: list of (x1, y1, x2, y2) bounding box coordinates.
    """
    height, width, _ = image_bgr.shape
    faces_coords = []

    if backend == "RetinaFace":
        try:
            from retinaface import RetinaFace
            image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
            resp = RetinaFace.detect_faces(image_rgb)
            if isinstance(resp, dict):
                for face_id, face_info in resp.items():
                    area = face_info.get("facial_area")
                    if area:
                        x1 = max(0, int(area[0]))
                        y1 = max(0, int(area[1]))
                        x2 = min(width, int(area[2]))
                        y2 = min(height, int(area[3]))
                        faces_coords.append((x1, y1, x2, y2))
        except Exception as e:
            # Silently fallback to Mediapipe if RetinaFace is not available or fails
            backend = "Mediapipe"

    if backend == "Mediapipe":
        try:
            import mediapipe as mp
            mp_face = mp.solutions.face_detection
            with mp_face.FaceDetection(model_selection=0, min_detection_confidence=0.4) as face_detection:
                image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
                results = face_detection.process(image_rgb)
                if results.detections:
                    for detection in results.detections:
                        bboxC = detection.location_data.relative_bounding_box
                        x1 = max(0, int(bboxC.xmin * width))
                        y1 = max(0, int(bboxC.ymin * height))
                        w = int(bboxC.width * width)
                        h = int(bboxC.height * height)
                        x2 = min(width, x1 + w)
                        y2 = min(height, y1 + h)
                        faces_coords.append((x1, y1, x2, y2))
        except Exception as e:
            # Fallback to Haar Cascade
            backend = "Haar Cascade"

    if backend == "Haar Cascade" or not faces_coords:
        try:
            face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
            gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(30, 30))
            for (x, y, w, h) in faces:
                x1 = max(0, x)
                y1 = max(0, y)
                x2 = min(width, x + w)
                y2 = min(height, y + h)
                faces_coords.append((x1, y1, x2, y2))
        except Exception:
            pass

    return faces_coords


# Title Section
st.markdown('<div class="main-title">Urban AI Detection Dashboard</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Real-time surveillance monitoring and violation capturing.</div>', unsafe_allow_html=True)

# Cooldown Session State Variables
if "last_capture_time_weapon" not in st.session_state:
    st.session_state.last_capture_time_weapon = 0.0
if "last_capture_time_trash" not in st.session_state:
    st.session_state.last_capture_time_trash = 0.0

# Sidebar Settings
st.sidebar.image("https://img.icons8.com/nolan/128/smart-city.png", width=80)
st.sidebar.markdown("### Dashboard Control Panel")

app_mode = st.sidebar.selectbox(
    "Choose Mode",
    ["📹 Live Webcam Stream", "📁 Upload Image/Video", "🖼️ Incident Capture Gallery"]
)

# Shared settings
st.sidebar.markdown("---")
st.sidebar.markdown("### Detection Settings")

conf_weapon = st.sidebar.slider("Weapon Detection Conf", 0.1, 1.0, 0.45, 0.05)
conf_trash = st.sidebar.slider("Trash Detection Conf", 0.1, 1.0, 0.35, 0.05)

# Only show Road Crack slider if in Upload mode
if app_mode == "📁 Upload Image/Video":
    conf_crack = st.sidebar.slider("Road Crack Detection Conf", 0.1, 1.0, 0.45, 0.05)
else:
    conf_crack = 0.45  # Default fallback threshold when hidden

st.sidebar.markdown("---")
st.sidebar.markdown("### Face Capture Settings")

face_backend = st.sidebar.selectbox(
    "Face Detection Model",
    ["RetinaFace (High Accuracy - CPU Heavy)", "Mediapipe (Recommended - Smooth & Fast)", "Haar Cascade (Ultra Lightweight)"]
)
# Map to internal names
backend_map = {
    "RetinaFace (High Accuracy - CPU Heavy)": "RetinaFace",
    "Mediapipe (Recommended - Smooth & Fast)": "Mediapipe",
    "Haar Cascade (Ultra Lightweight)": "Haar Cascade"
}
selected_backend = backend_map[face_backend]

capture_cooldown = st.sidebar.slider("Face Capture Cooldown (s)", 1, 30, 5)

# Frame smoothing options for live camera
st.sidebar.markdown("---")
st.sidebar.markdown("### Smooth Stream Options")
process_every_n_frames = st.sidebar.slider("Process every N-th frame", 1, 5, 2, help="Reduce to 1 for max accuracy, increase to 2-3 for smoother FPS by skipping inference on alternate frames.")


# HELPER: Capture Face Logic
def trigger_face_capture(orig_frame, annotated_frame, violation_type, detected_classes, face_boxes=None):
    """
    Runs face detection on orig_frame and saves cropped face and full annotated_frame to FACES_DIR.
    """
    timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
    timestamp_ms = int(time.time() * 1000) % 1000
    unique_suffix = f"{timestamp_str}_{timestamp_ms}"
    
    # Save the original unannotated frame for face cropping
    if face_boxes is None:
        face_boxes = detect_faces(orig_frame, backend=selected_backend)
    
    saved_face_filename = None
    saved_full_filename = f"full_{violation_type.lower()}_{unique_suffix}.jpg"
    
    # Crop and save faces
    if face_boxes:
        # We can crop the first detected face (or loop through all, but usually one is the violator)
        x1, y1, x2, y2 = face_boxes[0]
        face_img = orig_frame[y1:y2, x1:x2]
        if face_img.size > 0:
            saved_face_filename = f"face_{violation_type.lower()}_{unique_suffix}.jpg"
            cv2.imwrite(os.path.join(FACES_DIR, saved_face_filename), face_img)
            
        # Draw bounding boxes around all detected suspect faces on the saved full frame
        for (fx1, fy1, fx2, fy2) in face_boxes:
            cv2.rectangle(annotated_frame, (fx1, fy1), (fx2, fy2), (255, 0, 255), 2)  # Magenta/Purple box
            cv2.putText(annotated_frame, "Suspect Face", (fx1, fy1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 2)
            
    # Save the full annotated frame (so we see the weapon/trash box and the person's face together)
    cv2.imwrite(os.path.join(FACES_DIR, saved_full_filename), annotated_frame)
    
    # Log incident
    details_str = ", ".join(detected_classes)
    save_to_log(violation_type, details_str, saved_face_filename, saved_full_filename)
    return saved_face_filename, saved_full_filename


# MODE 1: Live Webcam Stream
if app_mode == "📹 Live Webcam Stream":
    st.subheader("📹 Real-Time Surveillance camera feed")
    
    if gun_model is None or trash_model is None:
        st.warning("⚠️ One or more models failed to load. Please configure model paths correctly in the sidebar.")
    
    col1, col2 = st.columns([3, 1])
    
    with col1:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        # Dropdown to choose camera source (support 0, 1, or manual RTSP/HTTP url)
        camera_source = st.text_input("Camera Source (0 for built-in webcam, or RTSP/HTTP URL)", "0")
        try:
            cam_idx = int(camera_source)
        except ValueError:
            cam_idx = camera_source
            
        run_camera = st.checkbox("🟢 Start Camera Feed", value=False)
        frame_placeholder = st.empty()
        st.markdown('</div>', unsafe_allow_html=True)
        
    with col2:
        st.markdown("### 🔔 Live Alerts Dashboard")
        alert_placeholder = st.empty()
        fps_placeholder = st.empty()
        
    if run_camera:
        cap = cv2.VideoCapture(cam_idx,cv2.CAP_DSHOW)
        if not cap.isOpened():
            st.error("❌ Could not connect to camera source. Please check the camera index or source URL.")
        else:
            # Set camera resolution to standard for faster processing
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            
            frame_count = 0
            start_time = time.time()
            
            # Temporary state variables for current stream loop
            active_alerts = []
            current_weapon_boxes = []
            current_trash_boxes = []
            
            while cap.isOpened() and run_camera:
                ret, frame = cap.read()
                if not ret:
                    st.error("Failed to read frame from camera.")
                    break
                    
                frame_count += 1
                current_time = time.time()
                
                # Copy original frame for face detection crops
                orig_frame = frame.copy()
                
                # Process frame based on process_every_n_frames
                if frame_count % process_every_n_frames == 0:
                    # Alternate which model we run inference on
                    inference_cycle = (frame_count // process_every_n_frames) % 2
                    
                    if inference_cycle == 0:
                        # Run Weapon Detection (YOLOv11s)
                        if gun_model is not None:
                            gun_results = gun_model(frame, verbose=False, conf=conf_weapon, device=DEVICE)[0]
                            current_weapon_boxes = []
                            for box in gun_results.boxes:
                                cls_id = int(box.cls[0])
                                cls_name = gun_model.names.get(cls_id, f"Weapon_{cls_id}")
                                conf = float(box.conf[0])
                                x1, y1, x2, y2 = map(int, box.xyxy[0])
                                current_weapon_boxes.append((cls_name, conf, x1, y1, x2, y2))
                    else:
                        # Run Trash Detection (YOLOv8s)
                        if trash_model is not None:
                            trash_results = trash_model(frame, verbose=False, conf=conf_trash, device=DEVICE)[0]
                            current_trash_boxes = []
                            for box in trash_results.boxes:
                                cls_id = int(box.cls[0])
                                cls_name = trash_model.names.get(cls_id, f"Trash_{cls_id}")
                                conf = float(box.conf[0])
                                x1, y1, x2, y2 = map(int, box.xyxy[0])
                                current_trash_boxes.append((cls_name, conf, x1, y1, x2, y2))
                
                # Draw persistent weapon boxes (Red)
                weapon_detected = len(current_weapon_boxes) > 0
                detected_weapon_classes = []
                for (cls_name, conf, x1, y1, x2, y2) in current_weapon_boxes:
                    detected_weapon_classes.append(cls_name)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
                    cv2.putText(frame, f"{cls_name} {conf:.2f}", (x1, y1 - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                                
                # Draw persistent trash boxes (Orange)
                trash_detected = len(current_trash_boxes) > 0
                detected_trash_classes = []
                for (cls_name, conf, x1, y1, x2, y2) in current_trash_boxes:
                    detected_trash_classes.append(cls_name)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 143, 255), 2)
                    cv2.putText(frame, f"{cls_name} {conf:.2f}", (x1, y1 - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 143, 255), 2)

                # Check for Violations & Trigger Face Capture
                if weapon_detected and (current_time - st.session_state.last_capture_time_weapon > capture_cooldown):
                    face_file, full_file = trigger_face_capture(orig_frame, frame, "Weapon", detected_weapon_classes, face_boxes=None)
                    st.session_state.last_capture_time_weapon = current_time
                    st.toast(f"🚨 Weapon Detected! Face captured: {face_file}")
                    
                if trash_detected and (current_time - st.session_state.last_capture_time_trash > capture_cooldown):
                    face_file, full_file = trigger_face_capture(orig_frame, frame, "Trash", detected_trash_classes, face_boxes=None)
                    st.session_state.last_capture_time_trash = current_time
                    st.toast(f"🗑️ Littering Detected! Face captured: {face_file}")
                
                # Draw alert banners in Streamlit column
                with alert_placeholder.container():
                    if weapon_detected:
                        st.markdown(
                            f'<div class="alert-card alert-weapon">🚨 WEAPON DETECTED: {", ".join(detected_weapon_classes)}</div>', 
                            unsafe_allow_html=True
                        )
                    if trash_detected:
                        st.markdown(
                            f'<div class="alert-card alert-trash">🗑️ TRASH DETECTED: {", ".join(detected_trash_classes)}</div>', 
                            unsafe_allow_html=True
                        )
                    if not weapon_detected and not trash_detected:
                        st.markdown('<div class="alert-card normal-card">✅ Surveillance Feed Clear</div>', unsafe_allow_html=True)
                
                # Calculate FPS
                elapsed_time = current_time - start_time
                fps = frame_count / elapsed_time if elapsed_time > 0 else 0
                fps_placeholder.metric("Inference Engine Frame Rate", f"{fps:.1f} FPS")
                
                # Render frame in Streamlit
                frame_placeholder.image(frame, channels="BGR", width="stretch")
                
                # Small pause to prevent high CPU utilization
                time.sleep(0.01)
                
            cap.release()
            st.info("Webcam stream stopped.")


# MODE 2: Upload Image/Video
elif app_mode == "📁 Upload Image/Video":
    st.subheader("📁 Offline Media Analysis")
    st.write("Upload an image or video to run detection with any of our models, including Road Crack detection.")
    
    # Model Selection toggles
    st.write("### Choose Models to Run:")
    col_m1, col_m2, col_m3 = st.columns(3)
    with col_m1:
        run_weapon_model = st.checkbox("🚨 Weapon Detector (YOLOv11s)", value=True)
    with col_m2:
        run_trash_model = st.checkbox("🗑️ Trash Detector (YOLOv11s)", value=True)
    with col_m3:
        run_crack_model = st.checkbox("🛣️ Road Crack Detector (YOLOv11m)", value=True)
        
    uploaded_file = st.file_uploader("Upload Image or Video File", type=["jpg", "jpeg", "png", "mp4", "avi", "mov"])
    
    # Cache management: clear previous processed bytes if a new file is uploaded
    if uploaded_file is not None:
        if "last_uploaded_file_name" not in st.session_state or st.session_state.last_uploaded_file_name != uploaded_file.name:
            st.session_state.last_uploaded_file_name = uploaded_file.name
            if "processed_image_bytes" in st.session_state:
                del st.session_state.processed_image_bytes
            if "processed_video_bytes" in st.session_state:
                del st.session_state.processed_video_bytes
            
        file_extension = uploaded_file.name.split('.')[-1].lower()
        
        # IMAGE UPLOAD
        if file_extension in ["jpg", "jpeg", "png"]:
            image = Image.open(uploaded_file)
            frame = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
            orig_frame = frame.copy()
            
            weapon_detected = False
            trash_detected = False
            crack_detected = False
            detected_weapon_classes = []
            detected_trash_classes = []
            detected_crack_classes = []
            
            # Weapon Inference
            if run_weapon_model and gun_model is not None:
                gun_results = gun_model(frame, verbose=False, conf=conf_weapon, device=DEVICE)[0]
                for box in gun_results.boxes:
                    cls_id = int(box.cls[0])
                    cls_name = gun_model.names.get(cls_id, f"Weapon_{cls_id}")
                    conf = float(box.conf[0])
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    weapon_detected = True
                    detected_weapon_classes.append(cls_name)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
                    cv2.putText(frame, f"{cls_name} {conf:.2f}", (x1, y1 - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                                
            # Trash Inference
            if run_trash_model and trash_model is not None:
                trash_results = trash_model(frame, verbose=False, conf=conf_trash, device=DEVICE)[0]
                for box in trash_results.boxes:
                    cls_id = int(box.cls[0])
                    cls_name = trash_model.names.get(cls_id, f"Trash_{cls_id}")
                    conf = float(box.conf[0])
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    trash_detected = True
                    detected_trash_classes.append(cls_name)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 143, 255), 2)
                    cv2.putText(frame, f"{cls_name} {conf:.2f}", (x1, y1 - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 143, 255), 2)
                                
            # Crack Inference
            if run_crack_model and crack_model is not None:
                crack_results = crack_model(frame, verbose=False, conf=conf_crack, device=DEVICE)[0]
                for box in crack_results.boxes:
                    cls_id = int(box.cls[0])
                    cls_name = crack_model.names.get(cls_id, f"Crack_{cls_id}")
                    conf = float(box.conf[0])
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    crack_detected = True
                    detected_crack_classes.append(cls_name)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (76, 175, 80), 2)
                    cv2.putText(frame, f"{cls_name} {conf:.2f}", (x1, y1 - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (76, 175, 80), 2)
                                
            # Draw Face boxes if violation detected
            active_face_boxes = None
            if weapon_detected or trash_detected:
                active_face_boxes = detect_faces(orig_frame, backend=selected_backend)
                for (fx1, fy1, fx2, fy2) in active_face_boxes:
                    cv2.rectangle(frame, (fx1, fy1), (fx2, fy2), (255, 0, 255), 2)
                    cv2.putText(frame, "Suspect Face", (fx1, fy1 - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 2)

            # Handle Face Capture trigger if violence or trash detected
            triggered_faces = []
            if weapon_detected:
                face_file, _ = trigger_face_capture(orig_frame, frame, "Weapon_Upload", detected_weapon_classes, face_boxes=active_face_boxes)
                triggered_faces.append(("Weapon", face_file))
            if trash_detected:
                face_file, _ = trigger_face_capture(orig_frame, frame, "Trash_Upload", detected_trash_classes, face_boxes=active_face_boxes)
                triggered_faces.append(("Trash", face_file))
                
            # Encode image to bytes and cache it
            _, img_encoded = cv2.imencode('.png', frame)
            st.session_state.processed_image_bytes = img_encoded.tobytes()
            st.session_state.processed_image_name = f"processed_{uploaded_file.name}"

            # Display results
            col_img1, col_img2 = st.columns([3, 1])
            with col_img1:
                st.write("#### Processed Image")
                st.image(frame, channels="BGR", width="stretch")
                
            with col_img2:
                st.write("#### Detection Summaries")
                if weapon_detected:
                    st.markdown(f'<div class="alert-card alert-weapon">🚨 Weapon: {", ".join(detected_weapon_classes)}</div>', unsafe_allow_html=True)
                if trash_detected:
                    st.markdown(f'<div class="alert-card alert-trash">🗑️ Trash: {", ".join(detected_trash_classes)}</div>', unsafe_allow_html=True)
                if crack_detected:
                    st.markdown(f'<div class="alert-card alert-crack">🛣️ Road Crack Detected!</div>', unsafe_allow_html=True)
                if not (weapon_detected or trash_detected or crack_detected):
                    st.markdown('<div class="alert-card normal-card">✅ Clear: No Detections</div>', unsafe_allow_html=True)
                    
                if triggered_faces:
                    st.write("#### Captured Face screenshot(s)")
                    for v_type, filename in triggered_faces:
                        if filename:
                            st.write(f"**{v_type} Face:**")
                            st.image(os.path.join(FACES_DIR, filename), width="stretch")
                        else:
                            st.write(f"*{v_type} detected but no face found in frame.*")
                            
        # VIDEO UPLOAD
        elif file_extension in ["mp4", "avi", "mov"]:
            st.write("#### Video Processing Live Preview")
            
            # Save uploaded video file to a temporary file
            tfile = tempfile.NamedTemporaryFile(delete=False)
            tfile.write(uploaded_file.read())
            tfile.close()
            
            cap = cv2.VideoCapture(tfile.name)
            
            # Prepare columns for preview
            col_vid1, col_vid2 = st.columns([3, 1])
            with col_vid1:
                frame_placeholder = st.empty()
            with col_vid2:
                alert_placeholder = st.empty()
                progress_placeholder = st.empty()
                
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            current_frame_idx = 0
            
            # Setup VideoWriter to save processed video for download
            fps = cap.get(cv2.CAP_PROP_FPS)
            if fps <= 0 or np.isnan(fps):
                fps = 20.0
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            
            # Temporary output file
            temp_out = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
            out_path = temp_out.name
            temp_out.close()
            
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            video_writer = cv2.VideoWriter(out_path, fourcc, fps, (width, height))
            
            my_bar = st.progress(0)
            
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                    
                current_frame_idx += 1
                orig_frame = frame.copy()
                
                weapon_detected = False
                trash_detected = False
                crack_detected = False
                detected_weapon_classes = []
                detected_trash_classes = []
                detected_crack_classes = []
                
                # Optimization: Process alternate frames to make offline processing faster
                if current_frame_idx % process_every_n_frames == 0:
                    # Weapon
                    if run_weapon_model and gun_model is not None:
                        gun_results = gun_model(frame, verbose=False, conf=conf_weapon, device=DEVICE)[0]
                        for box in gun_results.boxes:
                            cls_id = int(box.cls[0])
                            cls_name = gun_model.names.get(cls_id, f"Weapon_{cls_id}")
                            conf = float(box.conf[0])
                            x1, y1, x2, y2 = map(int, box.xyxy[0])
                            weapon_detected = True
                            detected_weapon_classes.append(cls_name)
                            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
                            cv2.putText(frame, f"{cls_name} {conf:.2f}", (x1, y1 - 10),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                                        
                    # Trash
                    if run_trash_model and trash_model is not None:
                        trash_results = trash_model(frame, verbose=False, conf=conf_trash, device=DEVICE)[0]
                        for box in trash_results.boxes:
                            cls_id = int(box.cls[0])
                            cls_name = trash_model.names.get(cls_id, f"Trash_{cls_id}")
                            conf = float(box.conf[0])
                            x1, y1, x2, y2 = map(int, box.xyxy[0])
                            trash_detected = True
                            detected_trash_classes.append(cls_name)
                            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 143, 255), 2)
                            cv2.putText(frame, f"{cls_name} {conf:.2f}", (x1, y1 - 10),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 143, 255), 2)
                                        
                    # Crack
                    if run_crack_model and crack_model is not None:
                        crack_results = crack_model(frame, verbose=False, conf=conf_crack, device=DEVICE)[0]
                        for box in crack_results.boxes:
                            cls_id = int(box.cls[0])
                            cls_name = crack_model.names.get(cls_id, f"Crack_{cls_id}")
                            conf = float(box.conf[0])
                            x1, y1, x2, y2 = map(int, box.xyxy[0])
                            crack_detected = True
                            detected_crack_classes.append(cls_name)
                            cv2.rectangle(frame, (x1, y1), (x2, y2), (76, 175, 80), 2)
                            cv2.putText(frame, f"{cls_name} {conf:.2f}", (x1, y1 - 10),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (76, 175, 80), 2)
                                        
                # Trigger Face Capturing during Video Processing (Respecting Cooldowns)
                current_time = time.time()
                if weapon_detected and (current_time - st.session_state.last_capture_time_weapon > capture_cooldown):
                    trigger_face_capture(orig_frame, frame, "Weapon_Video", detected_weapon_classes, face_boxes=None)
                    st.session_state.last_capture_time_weapon = current_time
                    st.toast(f"🚨 Weapon detected in video!")
                    
                if trash_detected and (current_time - st.session_state.last_capture_time_trash > capture_cooldown):
                    trigger_face_capture(orig_frame, frame, "Trash_Video", detected_trash_classes, face_boxes=None)
                    st.session_state.last_capture_time_trash = current_time
                    st.toast(f"🗑️ Trash detected in video!")
                    
                # Update UI elements
                with alert_placeholder.container():
                    if weapon_detected:
                        st.markdown(f'<div class="alert-card alert-weapon">🚨 Weapon: {", ".join(detected_weapon_classes)}</div>', unsafe_allow_html=True)
                    if trash_detected:
                        st.markdown(f'<div class="alert-card alert-trash">🗑️ Trash: {", ".join(detected_trash_classes)}</div>', unsafe_allow_html=True)
                    if crack_detected:
                        st.markdown(f'<div class="alert-card alert-crack">🛣️ Road Crack Detected!</div>', unsafe_allow_html=True)
                        
                progress_percent = int((current_frame_idx / total_frames) * 100) if total_frames > 0 else 0
                my_bar.progress(progress_percent)
                progress_placeholder.write(f"Processed frame {current_frame_idx}/{total_frames} ({progress_percent}%)")
                
                # Write frame to the video writer
                video_writer.write(frame)
                
                # Show running stream
                frame_placeholder.image(frame, channels="BGR", width="stretch")
                
            cap.release()
            video_writer.release()
            
            # Read output file bytes and cache it in session state
            with open(out_path, "rb") as f:
                st.session_state.processed_video_bytes = f.read()
            st.session_state.processed_video_name = f"processed_{uploaded_file.name}"
            
            # Cleanup temp output path
            try:
                os.remove(out_path)
            except Exception:
                pass
                
            st.success("Video processing completed!")
            os.remove(tfile.name)


        # Show download buttons at the bottom of the Offline Analysis section
        if file_extension in ["jpg", "jpeg", "png"] and "processed_image_bytes" in st.session_state:
            st.download_button(
                label="📥 Download Processed Image",
                data=st.session_state.processed_image_bytes,
                file_name=st.session_state.processed_image_name,
                mime="image/png",
                use_container_width=True
            )
        elif file_extension in ["mp4", "avi", "mov"] and "processed_video_bytes" in st.session_state:
            st.download_button(
                label="📥 Download Processed Video",
                data=st.session_state.processed_video_bytes,
                file_name=st.session_state.processed_video_name,
                mime="video/mp4",
                use_container_width=True
            )


# MODE 3: Incident Capture Gallery
elif app_mode == "🖼️ Incident Capture Gallery":
    st.subheader("🖼️ Logged Violations & Face captures")
    st.write("View, manage, and analyze screenshots of faces captured in real-time when violations occur.")
    
    log = load_log()
    
    if not log:
        st.info("No violations logged yet. Captured faces will appear here when a weapon or littering incident is detected.")
    else:
        # Clear All incidents button
        with st.expander("⚠️ Danger Zone: Clear Gallery"):
            st.write("This will permanently delete all logged incident entries and photos from your disk.")
            if st.button("🗑️ Yes, Clear All Incidents", use_container_width=True, type="primary"):
                if clear_all_logs():
                    st.success("All incidents successfully cleared!")
                    time.sleep(1)
                    st.rerun()
                    
        st.write("---")
        # Create columns or rows
        # Reverse log to see latest first
        for idx, entry in enumerate(reversed(log)):
            # Map reversed index back to original index
            original_idx = len(log) - 1 - idx
            
            st.markdown(f'<div class="card">', unsafe_allow_html=True)
            col_info, col_face, col_full, col_action = st.columns([2, 2, 4, 1])
            
            with col_info:
                st.write(f"**⏰ Timestamp:** {entry.get('timestamp')}")
                v_type = entry.get('violation_type', 'Unknown')
                if "Weapon" in v_type:
                    st.markdown('<span style="color:#FF4B4B; font-weight:bold;">🚨 Weapon Violation</span>', unsafe_allow_html=True)
                elif "Trash" in v_type:
                    st.markdown('<span style="color:#FF8F00; font-weight:bold;">🗑️ Littering Violation</span>', unsafe_allow_html=True)
                else:
                    st.write(f"**Type:** {v_type}")
                st.write(f"**Details:** {entry.get('details')}")
                
            with col_face:
                st.write("**Cropped Face:**")
                face_filename = entry.get('face_img')
                if face_filename:
                    face_path = os.path.join(FACES_DIR, face_filename)
                    if os.path.exists(face_path):
                        st.image(face_path, width="stretch")
                    else:
                        st.write("🔴 Face image file missing.")
                else:
                    st.write("🔘 No face detected in frame.")
                    
            with col_full:
                st.write("**Full Scene Incident Capture:**")
                full_filename = entry.get('full_img')
                if full_filename:
                    full_path = os.path.join(FACES_DIR, full_filename)
                    if os.path.exists(full_path):
                        st.image(full_path, width="stretch")
                    else:
                        st.write("🔴 Scene image file missing.")
                else:
                    st.write("🔘 Scene image not saved.")
                    
            with col_action:
                st.write("")
                # Unique key for button
                if st.button("🗑️ Delete", key=f"del_{original_idx}"):
                    if delete_log_entry(original_idx):
                        st.success("Entry deleted!")
                        st.rerun()
                        
            st.markdown('</div>', unsafe_allow_html=True)
            st.markdown("---")
