from utils.detector import detect
from utils.kalman_filter import KalmanFilter
import cv2

filter = KalmanFilter(dt=0.1, u_x=1, u_y=1, std_acc=1, x_std_meas=0.1, y_std_meas=0.1)
capture = cv2.VideoCapture("videos/randomball.avi")

# Get frame width and height
frame_width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))

# Create video writer object
out = cv2.VideoWriter(
  'videos/tp1.avi', 
  cv2.VideoWriter_fourcc(*'XVID'), 
  30,
  (frame_width, frame_height)
)

# Store trajectory for the printing
trajectory = []

while capture.isOpened():
  # Get the next video frame
  ret, frame = capture.read()
  if not ret:
    break

  # Detect the centers
  centers = detect(frame)

  if centers != []:
    # Process Kalman filter functions
    filter.predict()
    filter.update(centers[0])

    # Get estimated and predicted positions
    est_x, est_y = filter.xk[:2, 0]
    pred_x, pred_y = filter.xk_pred[:2, 0]

    # Add current estimated position to trajectory
    trajectory.append((int(est_x), int(est_y)))

    # Draw detected circle (green)
    cv2.circle(frame, (int(centers[0][0][0]), int(centers[0][1][0])), 10, (0, 255, 0), 2)

    # Draw predicted position (blue rectangle)
    cv2.rectangle(frame, (int(pred_x)-15, int(pred_y)-15), (int(pred_x)+15, int(pred_y)+15), (255, 0, 0), 2)

    # Draw estimated position (red rectangle)
    cv2.rectangle(frame, (int(est_x)-15, int(est_y)-15), (int(est_x)+15, int(est_y)+15), (0, 0, 255), 2)

    # Draw trajectory
    for i in range(1, len(trajectory)):
      cv2.line(frame, trajectory[i-1], trajectory[i], (0, 0, 255), 2)

    # Show the frame
    cv2.imshow("Object Tracking", frame)

    # Store the frame in the video writer
    out.write(frame)

    # Exit on ESC key
    if cv2.waitKey(30) & 0xFF == 27:
      break

capture.release()
out.release()
cv2.destroyAllWindows()
