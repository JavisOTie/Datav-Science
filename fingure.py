import cv2
import numpy as np
import math

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Flip frame for mirror view
    frame = cv2.flip(frame, 1)

    # Convert to HSV and threshold for skin color
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    lower_skin = np.array([0, 20, 70], dtype=np.uint8)
    upper_skin = np.array([20, 255, 255], dtype=np.uint8)
    mask = cv2.inRange(hsv, lower_skin, upper_skin)

    # Blur to smooth edges
    mask = cv2.GaussianBlur(mask, (5,5), 0)

    # Find contours
    contours, _ = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        cnt = max(contours, key=cv2.contourArea)

        # Convex hull
        hull = cv2.convexHull(cnt, returnPoints=False)
        if hull is not None and len(hull) > 3:
            defects = cv2.convexityDefects(cnt, hull)
            if defects is not None:
                count = 0
                for i in range(defects.shape[0]):
                    s,e,f,d = defects[i,0]
                    start = tuple(cnt[s][0])
                    end = tuple(cnt[e][0])
                    far = tuple(cnt[f][0])

                    # Angle calculation
                    a = math.dist(start, end)
                    b = math.dist(start, far)
                    c = math.dist(end, far)
                    angle = math.acos((b**2 + c**2 - a**2)/(2*b*c)) * 180 / math.pi

                    if angle <= 90:
                        count += 1
                        cv2.circle(frame, far, 5, [0,0,255], -1)

                fingers = count + 1
                cv2.putText(frame, f"Fingers: {fingers}", (50,50), 
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

        # Draw contour & hull
        cv2.drawContours(frame, [cnt], -1, (0,255,0), 2)
        hull_points = cv2.convexHull(cnt)
        cv2.drawContours(frame, [hull_points], -1, (255,0,0), 2)

    cv2.imshow("Finger Count", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
