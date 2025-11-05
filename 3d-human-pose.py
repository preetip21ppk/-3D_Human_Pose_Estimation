import cv2
import mediapipe as mp
import numpy as np
from ultralytics import YOLO
import os

model = YOLO('yolov8n-pose.pt')

def notify(title, text):
    os.system("""
              osascript -e 'display notification "{}" with title "{}"'
              """.format(text, title))

# Function to calculate the angle between three points
def calculate_angle(a, b, c):
    a = np.array(a)
    b = np.array(b)
    c = np.array(c)
    
    radians = np.arctan2(c[1] - b[1], c[0] - b[0]) - np.arctan2(a[1] - b[1], a[0] - b[0])
    angle = np.abs(radians * 180.0 / np.pi)
    
    if angle > 180.0:
        angle = 360 - angle
        
    return angle

mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles
mp_pose = mp.solutions.pose

prev_head_x, prev_head_y = 0, 0

# Variables to store actions
actions = []

# Define thresholds for head movements
tilt_up_threshold = 0.05  # Adjust as needed
tilt_down_threshold = -0.05  # Adjust as needed
turn_right_threshold = 0.1  # Adjust as needed
turn_left_threshold = -0.1 

class PostureEstimation:
    def __init__(self):
        self.shoulder_angle = 0
        self.elbow_angle = 0
        self.knee_angle = 0

    def update_angles(self, landmarks):
        try:
            # Extract coordinates of keypoints
            left_shoulder = [landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].x, landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].y]
            left_elbow = [landmarks[mp_pose.PoseLandmark.LEFT_ELBOW.value].x, landmarks[mp_pose.PoseLandmark.LEFT_ELBOW.value].y]
            left_wrist = [landmarks[mp_pose.PoseLandmark.LEFT_WRIST.value].x, landmarks[mp_pose.PoseLandmark.LEFT_WRIST.value].y]
            left_hip = [landmarks[mp_pose.PoseLandmark.LEFT_HIP.value].x, landmarks[mp_pose.PoseLandmark.LEFT_HIP.value].y]
            left_knee = [landmarks[mp_pose.PoseLandmark.LEFT_KNEE.value].x, landmarks[mp_pose.PoseLandmark.LEFT_KNEE.value].y]
            left_ankle = [landmarks[mp_pose.PoseLandmark.LEFT_ANKLE.value].x, landmarks[mp_pose.PoseLandmark.LEFT_ANKLE.value].y]

            # Calculate angles
            self.shoulder_angle = calculate_angle(left_shoulder, left_elbow, left_wrist)
            self.elbow_angle = calculate_angle(left_shoulder, left_elbow, left_wrist)
            self.knee_angle = calculate_angle(left_hip, left_knee, left_ankle)

        except:
            pass

    def is_good_posture(self):
        # Define angle thresholds for good posture
        good_shoulder_angle = 140  # Adjust as needed
        good_elbow_angle = 140     # Adjust as needed
        good_knee_angle = 140      # Adjust as needed

        return (
            self.shoulder_angle >= good_shoulder_angle and
            self.elbow_angle >= good_elbow_angle and
            self.knee_angle >= good_knee_angle
        )

if __name__ == '__main__':
    posture_estimator = PostureEstimation()
    cap = cv2.VideoCapture(0)  # Webcam input
    with mp_pose.Pose(
        model_complexity=1,
        smooth_landmarks=True,
        min_detection_confidence=0.3,
        min_tracking_confidence=0.3) as pose:
        while cap.isOpened():
            
            success, image = cap.read()
            if not success:
                print("Ignoring empty camera frame.")
                continue
            
            # Convert the frame to RGB
            frame_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

            # Perform pose estimation
            results = pose.process(frame_rgb)
        
            results = model(image, save=True)

            # Visualize the results on the frame
            annotated_frame = results[0].plot()

            # Display the annotated frame
            cv2.imshow("YOLOv8 Inference", annotated_frame)

            image.flags.writeable = False
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            results = pose.process(image)
            


            # Check if landmarks are detected
            if results.pose_landmarks:
                landmarks = results.pose_landmarks.landmark
                posture_estimator.update_angles(landmarks)

            image.flags.writeable = True
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
            mp_drawing.draw_landmarks(
                image,
                results.pose_landmarks,
                mp_pose.POSE_CONNECTIONS,
                landmark_drawing_spec=mp_drawing_styles.get_default_pose_landmarks_style())
            

            # Check and display posture feedback
            if posture_estimator.is_good_posture():
                cv2.putText(image, 'Good Posture', (5, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 3)
                
            else:
                cv2.putText(image, 'Poor Posture', (5, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)
                notify("Bad Posture detected","Stay straight")

            cv2.imshow('Posture Estimation', image)
            
            if results.pose_landmarks:
                # Get the landmark points for the nose and two eyes
                landmarks = results.pose_landmarks.landmark
                nose = landmarks[mp_pose.PoseLandmark.NOSE]
                left_eye = landmarks[mp_pose.PoseLandmark.LEFT_EYE]
                right_eye = landmarks[mp_pose.PoseLandmark.RIGHT_EYE]

                # Calculate head position based on nose and eyes
                head_x = (left_eye.x + right_eye.x) / 2
                head_y = (left_eye.y + right_eye.y) / 2

                # Calculate head tilt and turn actions
                tilt_action = None
                turn_action = None

                if head_y < prev_head_y - tilt_up_threshold:
                    tilt_action = "Head tilt up"
                elif head_y > prev_head_y + tilt_down_threshold:
                    tilt_action = "Head tilt down"

                if head_x > prev_head_x + turn_right_threshold:
                    turn_action = "Head turn right"
                elif head_x < prev_head_x - turn_left_threshold:
                    turn_action = "Head turn left"

                # Update previous head position
                prev_head_x = head_x
                prev_head_y = head_y

                # Store detected actions
                if tilt_action:
                    actions.append(tilt_action)
                if turn_action:
                    actions.append(turn_action)
                
                cv2.putText(image, tilt_action, (5, 60), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 3)
                cv2.putText(image, turn_action, (5, 90), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 3)

                # Display the frame
                cv2.imshow('Posture Estimation', image)
            
            if cv2.waitKey(5) & 0xFF == ord('q'):
                break

    cap.release()
    cv2.destroyAllWindows()
