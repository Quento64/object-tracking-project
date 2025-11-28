import numpy as np
import cv2
import onnxruntime as ort

class ReIDExtactor():
  def __init__(self):
    self.session = ort.InferenceSession("utils/reid_osnet_x025_market1501.onnx")

    self.roi_width = 64
    self.roi_height = 128
    self.roi_means = np.array([0.485, 0.456, 0.406])
    self.roi_stds = np.array([0.229, 0.224, 0.225])

  def extract_reid_vector(self, im_crop):
    # Preprocess the crop
    patch = self.preprocess_patch(im_crop)

    # And extract the features
    feat = self.session.run(None, {'modelInput': np.expand_dims(patch, axis=0)})
    return np.squeeze(feat)

  def preprocess_patch(self, im_crop):
    # Resize patch
    roi = cv2.resize(im_crop, (self.roi_width, self.roi_height))

    # Convert BGR to RGB
    roi = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)

    # Normalize
    roi = roi.astype(np.float32) / 255.0
    roi = (roi - self.roi_means) / self.roi_stds

    # Move axis from HWC to CHW
    roi = np.moveaxis(roi, -1, 0)
    return roi.astype("float32")

def cosine_distance(a, b):
  # Compute cosine distance between a and b (simply 1 - cosine similarity)
  return 1 - np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

def get_crop_from_bbox(frame, bbox):
  x, y, w, h = map(int, bbox)

  # Ensure coodinates do not out-of-bound
  x1 = max(0, x)
  y1 = max(0, y)
  x2 = min(frame.shape[1], x + w)
  y2 = min(frame.shape[0], y + h)

  # Get the crop image
  crop = frame[y1:y2, x1:x2]
  return crop
