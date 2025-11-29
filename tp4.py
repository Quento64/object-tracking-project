import pandas as pd
import numpy as np
import cv2
from scipy.optimize import linear_sum_assignment

from utils.iou_similarity import jacquard_index
from utils.kalman_filter import KalmanFilter
from utils.reid_extractor import ReIDExtactor, cosine_distance, get_crop_from_bbox

# Hyperparameters
detection_file = "ADL-Rundle-6/det/Yolov5l/det.txt"
video_output = "videos/tp4.avi"
tracking_output = "tracking/tp4.txt"
max_missed_frame = 30
sim_threshold = 0.8
kf_dt = 0.1
kf_std_acc = 1.0
kf_x_std_meas = 1.0
kf_y_std_meas = 1.0
alpha, beta = 0.7, 0.3

class KalmanReidTrack:
  def __init__(self, track_id, bbox, im_crop):
    self.id = track_id
    self.bbox = bbox
    self.missed = 0

    # Initialize Kalman filter with centroids
    cx = bbox[0] + bbox[2] / 2
    cy = bbox[1] + bbox[3] / 2

    self.kf = KalmanFilter(kf_dt, 0, 0, kf_std_acc, kf_x_std_meas, kf_y_std_meas)

    # Update Kalman filter internal state for a better plot
    self.kf.xk[0][0] = cx
    self.kf.xk[1][0] = cy
    self.kf.xk_pred = self.kf.xk.copy()

    # Store previous ReID features
    self.reid_feat = reid_extractor.extract_reid_vector(im_crop)

  def predict_bbox(self):
    # Predict the next bounding box of the current tracked object
    self.kf.predict()
    pred_x, pred_y = self.kf.xk_pred[:2, 0]
    w, h = self.bbox[2], self.bbox[3]

    # Bbox are left - top - width - height
    left = pred_x - w / 2
    top = pred_y - h / 2
    return [left, top, w, h]
  
  def update_bbox(self, det_bbox, det_feat):
    # Update the current bbox with the detected one
    self.bbox = det_bbox
    cx = det_bbox[0] + det_bbox[2] / 2
    cy = det_bbox[1] + det_bbox[3] / 2
    self.kf.update(np.array([[cx], [cy]]))

    # Update the current reid vector
    self.reid_feat = 0.9 * self.reid_feat + 0.1 * det_feat
    self.reid_feat /= np.linalg.norm(self.reid_feat)

    # Also set missed back to O
    self.missed = 0

def get_bb_detections(df, frame):
  # Return all bounding boxes for a given frame
  detections_in_frame = df[df["frame"] == frame]
  new_detections = detections_in_frame[["bb_left","bb_top","bb_width","bb_height"]].values
  return new_detections

colors_ids = {}

def draw_tracks(frame, tracks):
  # Utility function to draw the tracking bounding boxes on a frame
  for t in tracks:
    x, y, w, h = t.bbox
    x2, y2 = x + w, y + h

    if t.id in colors_ids:
      color = colors_ids[t.id]
    else:
      color = (np.random.randint(0, 256), np.random.randint(0, 256), np.random.randint(0, 256))
      colors_ids[t.id] = color

    cv2.rectangle(frame, (int(x), int(y)), (int(x2), int(y2)), color, 2)
    cv2.putText(frame, f"ID {t.id}", (int(x), int(y) - 5),
      cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
  return frame

# Get dataframe with all needed data
df = pd.read_csv(detection_file, header=None, sep=' ')
df.columns = ["frame", "id", "bb_left", "bb_top", "bb_width", "bb_height", "conf", "x", "y", "z"]
nb_frame = len(df["frame"].unique()) + 1

tracks = []
next_track_id = 1

# Instantiate ReID extractor
reid_extractor = ReIDExtactor()

# Initialize video recording
video_path = "ADL-Rundle-6/img1/%06d.jpg"
frame1 = cv2.imread(video_path % 1)
height, width = frame1.shape[:2]
out = cv2.VideoWriter(
  video_output, 
  cv2.VideoWriter_fourcc(*'XVID'), 
  30,
  (width, height)
)

# Initialize tracks with the first frame
base_detections = get_bb_detections(df, 1)
for det in base_detections:
  im_crop = get_crop_from_bbox(frame1, det)
  tracks.append(KalmanReidTrack(next_track_id, det, im_crop))
  next_track_id += 1

# Write first frame
frame1 = draw_tracks(frame1, tracks)
out.write(frame1)

# Initialize output txt file
f = open(tracking_output, "w")
for t in tracks:
    f.write(f"1,{t.id},{t.bbox[0]},{t.bbox[1]},{t.bbox[2]},{t.bbox[3]},1,-1,-1,-1\n")

# For each frame
for frame_idx in range(2, nb_frame):
  frame = cv2.imread(video_path % frame_idx)

  # Get current tracks and new dectections bbox
  # This time, current tracks are the ones predicted from the Kalman filter
  current_tracks = [t.predict_bbox() for t in tracks]
  new_detections = get_bb_detections(df, frame_idx)

  det_features = []
  for d in new_detections:
    crop = get_crop_from_bbox(frame, d)
    det_features.append(reid_extractor.extract_reid_vector(crop))

  # Compute similarity matrix and solve linear assignment
  N = len(current_tracks)
  M = len(new_detections)

  sim_matrix = np.zeros((N, M))
  for i in range(N):
    for j in range(M):
      jacquard_sim = jacquard_index(current_tracks[i], new_detections[j])

      # To avoid having similarity between two people that look alike but are far apart
      # We force jacquard_sim to be high
      if jacquard_sim > 0.8: 
         sim_matrix[i][j] = 100
         continue
      
      feature_sim = cosine_distance(tracks[i].reid_feat, det_features[j])
      sim_matrix[i][j] = jacquard_sim * alpha + feature_sim * beta

  rows, cols = linear_sum_assignment(sim_matrix)

  matched_tracks = set()
  matched_detection = set()

  # Handle matched tracks with their detection
  for r, c in zip(rows, cols):
    if sim_matrix[r][c] < sim_threshold:
      matched_tracks.add(r)
      matched_detection.add(c)

      # Since update_bbox handle everything, we can just call it
      # It will internaly update the Kalman filter
      tracks[r].update_bbox(new_detections[c], det_features[c])

  # Handle unmatched tracks
  for i, t in enumerate(tracks):
    if i not in matched_tracks:
      t.missed += 1
      
      # We still need to manually update the Kalman filter internal state, but not calling update
      t.kf.xk = t.kf.xk_pred
      t.kf.P = t.kf.P_pred

  # If unmatched for too long, remove the track
  tracks = [t for t in tracks if t.missed <= max_missed_frame]

  # Handle unmatched detections
  for j, d in enumerate(new_detections):
    if j not in matched_detection:
      im_crop = get_crop_from_bbox(frame, d)
      tracks.append(KalmanReidTrack(next_track_id, d, im_crop))
      next_track_id += 1

  # Save frame to video
  frame = draw_tracks(frame, tracks)
  out.write(frame)

  # Display current frame
  cv2.imshow("Tracking with Kalman filter and ReID extractor", frame)
  if cv2.waitKey(1) == 27:
    break

  # Write to file
  for t in tracks:
    f.write(f"{frame_idx},{t.id},{t.bbox[0]},{t.bbox[1]},{t.bbox[2]},{t.bbox[3]},1,-1,-1,-1\n")

f.close()
out.release()
cv2.destroyAllWindows()
