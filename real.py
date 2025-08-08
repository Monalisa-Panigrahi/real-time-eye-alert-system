import cv2
import mediapipe as mp
import time
import pandas as pd
from playsound import playsound
import matplotlib.pyplot as plt
from datetime import datetime
import math

# =================== CONFIGURATION ===================
EAR_THRESHOLD = 0.23      # Eye Aspect Ratio threshold for blink
DROWSINESS_TIME = 2.0     # Seconds eyes must be closed to trigger drowsiness alert
LOG_FILE = "eye_activity_log.csv"
ALERT_SOUND = "alert.wav"  # Place an alert.wav in same folder

# =================== MEDIAPIPE SETUP ===================
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(max_num_faces=1, refine_landmarks=True)
mp_drawing = mp.solutions.drawing_utils

# =================== FUNCTIONS ===================
def euclidean_distance(pt1, pt2):
    return math.sqrt((pt1.x - pt2.x) ** 2 + (pt1.y - pt2.y) ** 2)

def eye_aspect_ratio(landmarks, eye_indices):
    vertical1 = euclidean_distance(landmarks[eye_indices[1]], landmarks[eye_indices[5]])
    vertical2 = euclidean_distance(landmarks[eye_indices[2]], landmarks[eye_indices[4]])
    horizontal = euclidean_distance(landmarks[eye_indices[0]], landmarks[eye_indices[3]])
    return (vertical1 + vertical2) / (2.0 * horizontal)

def get_gaze_direction(landmarks):
    left_eye_center = ((landmarks[33].x + landmarks[133].x) / 2, (landmarks[33].y + landmarks[133].y) / 2)
    right_eye_center = ((landmarks[362].x + landmarks[263].x) / 2, (landmarks[362].y + landmarks[263].y) / 2)

    avg_x = (left_eye_center[0] + right_eye_center[0]) / 2
    avg_y = (left_eye_center[1] + right_eye_center[1]) / 2

    if avg_x < 0.45:
        return "Left"
    elif avg_x > 0.55:
        return "Right"
    elif avg_y < 0.45:
        return "Up"
    elif avg_y > 0.55:
        return "Down"
    else:
        return "Center"

# =================== MAIN ===================
cap = cv2.VideoCapture(0)

blink_count = 0
blink_start_time = None
drowsy_start = None
blink_rate_history = []
timestamps = []
start_time = time.time()

log_data = []

LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]

while True:
    ret, frame = cap.read()
    if not ret:
        break

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb_frame)

    if results.multi_face_landmarks:
        for face_landmarks in results.multi_face_landmarks:
            landmarks = face_landmarks.landmark

            # EAR calculation
            left_ear = eye_aspect_ratio(landmarks, LEFT_EYE)
            right_ear = eye_aspect_ratio(landmarks, RIGHT_EYE)
            ear = (left_ear + right_ear) / 2.0

            gaze_dir = get_gaze_direction(landmarks)

            if ear < EAR_THRESHOLD:
                if blink_start_time is None:
                    blink_start_time = time.time()
                elif time.time() - blink_start_time > DROWSINESS_TIME:
                    cv2.putText(frame, "DROWSY ALERT!", (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
                    playsound(ALERT_SOUND)
            else:
                if blink_start_time is not None:
                    blink_count += 1
                    blink_start_time = None

            elapsed_min = (time.time() - start_time) / 60
            blink_rate = blink_count / elapsed_min if elapsed_min > 0 else 0

            cv2.putText(frame, f"Blink Count: {blink_count}", (30, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(frame, f"Blink Rate: {blink_rate:.2f}/min", (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(frame, f"Gaze: {gaze_dir}", (30, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

            # Log data
            timestamps.append(datetime.now().strftime("%H:%M:%S"))
            blink_rate_history.append(blink_rate)
            log_data.append([datetime.now().strftime("%Y-%m-%d %H:%M:%S"), blink_count, blink_rate, gaze_dir])

    cv2.imshow("Eye Movement Detection", frame)
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()

# Save log to CSV
df = pd.DataFrame(log_data, columns=["Timestamp", "Blink_Count", "Blink_Rate", "Gaze_Direction"])
df.to_csv(LOG_FILE, index=False)
print(f"Data saved to {LOG_FILE}")

# Plot blink rate over time
plt.plot(timestamps, blink_rate_history)
plt.xlabel("Time")
plt.ylabel("Blink Rate (/min)")
plt.title("Blink Rate Over Time")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()
