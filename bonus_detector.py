import os
import glob
from ultralytics import YOLO

# I use Yolov8 medium for the detection
model = YOLO('yolov8m.pt') 
img_files = glob.glob(os.path.join("ADL-Rundle-6", "img1", "*.jpg"))
img_files.sort()
output_file = "bonus_det.txt"

with open(output_file, 'w') as f:
  for i, img_file in enumerate(img_files):
    frame_idx = i + 1
    
    # Run inference, we use class 0 since it corresponds to human
    results = model.predict(img_file, classes=[0], verbose=False)
        
    # Process each detection
    for result in results:
      boxes = result.boxes
      for box in boxes:
        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
        conf = float(box.conf[0].cpu().numpy())

        # Only keep detections with enough conf
        if conf > 0.5:
          # Convert to left, top, width, height
          left = int(x1)
          top = int(y1)
          width = int(x2 - x1)
          height = int(y2 - y1)
                  
          # Write to file with the correct format
          line = f"{frame_idx} -1 {left} {top} {width} {height} {conf:.6f} -1 -1 -1\n"
          f.write(line)
