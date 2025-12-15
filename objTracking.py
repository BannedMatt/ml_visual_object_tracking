from Detector import detect
from KalmanFilter import KalmanFilter
import cv2
import os
os.makedirs("./video", exist_ok=True)

kalman = KalmanFilter(dt= 0.1, u_x= 1, u_y= 1, std_acc= 1, x_std_meas= 0.1, y_std_meas=0.1)
vid = cv2.VideoCapture("./video/randomball.avi")
r = 10#length of rectangle half-size

width  = int(vid.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(vid.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps    = vid.get(cv2.CAP_PROP_FPS)

fourcc = cv2.VideoWriter_fourcc(*'XVID')
out = cv2.VideoWriter('./video/tp1_output_tracking.avi', fourcc, fps, (width, height))
if not out.isOpened():
    print("ERROR: Could not open output video writer!")
    exit()


count, success = 0, True
while success:
    success, frame = vid.read()
    if not success:
        break
    centers = detect(frame)
    if len(centers) > 0:
        
        measured = centers[0]
        kalman.predict()
        kalman.update(measured)

        px, py = kalman.x_k_dash[0], kalman.x_k_dash[1]
        kx, ky = kalman.x_k_hat[0], kalman.x_k_hat[1]
        mx, my = measured

        cv2.rectangle(frame, (int(mx - r), int(my - r)), (int(mx + r), int(my + r)), (0, 255, 0), 2)
        cv2.rectangle(frame, (int(px - r), int(py - r)), (int(px + r), int(py + r)), (255, 0, 0), 2)
        cv2.rectangle(frame, (int(kx - r), int(ky - r)), (int(kx + r), int(ky + r)), (0, 0, 255), 2)

    cv2.imshow("Tracking", frame)
    out.write(frame)
    
    if cv2.waitKey(1) & 0xFF == 27:
        break

vid.release()
out.release()
cv2.destroyAllWindows()