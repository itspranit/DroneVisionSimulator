import cv2
import numpy as np
import mediapipe as mp

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1)

cap = cv2.VideoCapture(0)

# Color ranges
lower_red = np.array([0, 120, 70])
upper_red = np.array([10, 255, 255])

lower_yellow = np.array([20, 100, 100])
upper_yellow = np.array([30, 255, 255])

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    cx_frame, cy_frame = w // 2, h // 2

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    command = "SEARCHING..."

    # -------------------------- HAND / OBSTACLE DETECTION ---------------------------
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    obstacle_detected = False
    if result.multi_hand_landmarks:
        obstacle_detected = True
        command = "STOP - OBSTACLE AHEAD"
        cv2.putText(frame, "HAND DETECTED", (20, 420),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    # -------------------------- LANDING ZONE DETECTION ------------------------------
    mask_yellow = cv2.inRange(hsv, lower_yellow, upper_yellow)
    mask_yellow = cv2.GaussianBlur(mask_yellow, (5, 5), 0)
    contours_y, _ = cv2.findContours(mask_yellow, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

    landing_zone = False
    if contours_y and not obstacle_detected:
        c = max(contours_y, key=cv2.contourArea)
        if cv2.contourArea(c) > 2000:
            landing_zone = True
            command = "LANDING ZONE DETECTED"
            x, y, cw, ch = cv2.boundingRect(c)
            cv2.rectangle(frame, (x, y), (x + cw, y + ch), (0, 255, 255), 2)

    # -------------------------- OBJECT TRACKING -------------------------------------
    mask_red = cv2.inRange(hsv, lower_red, upper_red)
    mask_red = cv2.GaussianBlur(mask_red, (5, 5), 0)
    contours_r, _ = cv2.findContours(mask_red, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

    if contours_r and not obstacle_detected and not landing_zone:
        c = max(contours_r, key=cv2.contourArea)
        if cv2.contourArea(c) > 800:
            x, y, cw, ch = cv2.boundingRect(c)
            cx, cy = x + cw // 2, y + ch // 2
            cv2.rectangle(frame, (x, y), (x+cw, y+ch), (0, 255, 0), 2)

            # movement logic
            if cx < cx_frame - 40:
                command = "MOVE LEFT"
            elif cx > cx_frame + 40:
                command = "MOVE RIGHT"
            elif cy < cy_frame - 40:
                command = "MOVE UP"
            elif cy > cy_frame + 40:
                command = "MOVE DOWN"
            else:
                command = "HOVERING"

    # -------------------------- UI Text -----------------------------------------
    cv2.circle(frame, (cx_frame, cy_frame), 10, (255, 255, 255), 2)
    cv2.putText(frame, command, (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)

    cv2.imshow("Drone Vision Simulator", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
