def iou(bb1, bb2):
  x1, y1, w1, h1 = bb1
  x2, y2, w2, h2 = bb2

  # Convert to x1,y1,x2,y2 format
  bb1_x1, bb1_y1 = x1, y1
  bb1_x2, bb1_y2 = x1 + w1, y1 + h1

  bb2_x1, bb2_y1 = x2, y2
  bb2_x2, bb2_y2 = x2 + w2, y2 + h2

  # Intersection rectangle
  inter_x1 = max(bb1_x1, bb2_x1)
  inter_y1 = max(bb1_y1, bb2_y1)
  inter_x2 = min(bb1_x2, bb2_x2)
  inter_y2 = min(bb1_y2, bb2_y2)

  # Intersection area
  inter_w = max(0, inter_x2 - inter_x1)
  inter_h = max(0, inter_y2 - inter_y1)
  inter_area = inter_w * inter_h

  # Union area
  area1 = w1 * h1
  area2 = w2 * h2
  union_area = area1 + area2 - inter_area

  if union_area == 0:
    return 0.0

  return inter_area / union_area

def jacquard_index(bb1, bb2):
  # Simply 1 - iou
  return 1 - iou(bb1, bb2)