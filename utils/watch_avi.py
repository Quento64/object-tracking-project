import cv2

# Choose the video you want to watch
avi_path = "videos/tp4.avi"
cap = cv2.VideoCapture(avi_path)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
    cv2.imshow('AVI Playback', frame)
    if cv2.waitKey(30) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
