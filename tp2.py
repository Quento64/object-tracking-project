import pandas as pd
import numpy as np
import cv2
from scipy.optimize import linear_sum_assignment

from utils.iou_similarity import jacquard_index

# Hyperparameters
detection_file = "ADL-Rundle-6/det/Yolov5l/det.txt"
video_output = "videos/tp2.avi"
tracking_output = "tracking/tp2.txt"
max_missed_frame = 30
sim_threshold = 0.8

class Track:
  def __init__(self, track_id, bbox):
    self.id = track_id
    self.bbox = bbox
    self.missed = 0

def build_similarity_matrix(tracks, dectection):
  # Build the similarity matrix using the jacquard index
  N = len(tracks)
  M = len(dectection)

  sim_matrix = np.zeros((N, M))
  for i in range(N):
    for j in range(M):
      sim_matrix[i][j] = jacquard_index(tracks[i], dectection[j])

  return sim_matrix

def get_bb_detections(df, frame):
  # Return all bounding boxes for a given frame
  detections_in_frame = df[df["frame"] == frame]
  new_detections = detections_in_frame[["bb_left","bb_top","bb_width","bb_height"]].values
  return new_detections

def draw_tracks(frame, tracks):
  # Utility function to draw the tracking bounding boxes on a frame
  for t in tracks:
    x, y, w, h = t.bbox
    x2, y2 = x + w, y + h

    cv2.rectangle(frame, (int(x), int(y)), (int(x2), int(y2)), (0, 255, 0), 2)
    cv2.putText(frame, f"ID {t.id}", (int(x), int(y) - 5),
      cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
  return frame

# Get dataframe with all needed data
df = pd.read_csv(detection_file, header=None, sep=' ')
df.columns = ["frame", "id", "bb_left", "bb_top", "bb_width", "bb_height", "conf", "x", "y", "z"]
nb_frame = len(df["frame"].unique()) + 1

tracks = []
next_track_id = 1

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
  tracks.append(Track(next_track_id, det))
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
  # Get current tracks and new dectections bbox
  current_tracks = [t.bbox for t in tracks]
  new_detections = get_bb_detections(df, frame_idx)

  # Compute similarity matrix and solve linear assignment
  sim_matrix = build_similarity_matrix(current_tracks, new_detections)
  rows, cols = linear_sum_assignment(sim_matrix)

  matched_tracks = set()
  matched_detection = set()

  # Handle matched tracks with their detection
  for r, c in zip(rows, cols):
    if sim_matrix[r][c] < sim_threshold:
      matched_tracks.add(r)
      matched_detection.add(c)
      tracks[r].bbox = new_detections[c]
      tracks[r].missed = 0

  # Handle unmatched tracks
  for i, t in enumerate(tracks):
    if i not in matched_tracks:
      t.missed += 1

  # If unmatched for too long, remove the track
  tracks = [t for t in tracks if t.missed <= max_missed_frame]

  # Handle unmatched detections
  for j, d in enumerate(new_detections):
    if j not in matched_detection:
      tracks.append(Track(next_track_id, d))
      next_track_id += 1

  # Save frame to video
  frame = cv2.imread(video_path % frame_idx)
  frame = draw_tracks(frame, tracks)
  out.write(frame)

  # Display current frame
  cv2.imshow("Tracking", frame)
  if cv2.waitKey(1) == 27:
    break

  # Write to file
  for t in tracks:
    f.write(f"{frame_idx},{t.id},{t.bbox[0]},{t.bbox[1]},{t.bbox[2]},{t.bbox[3]},1,-1,-1,-1\n")

f.close()
out.release()
cv2.destroyAllWindows()
