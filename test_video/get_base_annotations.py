import os

import cv2
from ultralytics import YOLO

from tqdm import tqdm

from video_data import preprocess_frame

model = YOLO("yolov8n.pt")  # loaded once, not for every video

files = os.listdir("./")

# for file in files:
#     if file.endswith(".avi"):
#         print("Currently processing: " + file)
#
#         cap = cv2.VideoCapture(file)
#         clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
#
#         for i in tqdm(range(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))):
#             ret, frame = cap.read()  # the frames one after another, no cap.set needed
#             if not ret:
#                 break
#
#             frame = preprocess_frame(frame, clahe)
#             result = model(frame, classes=[0], verbose=False)[0]  # class 0 = person
#
#             # boxes are in result.boxes, xyxy = (x1, y1, x2, y2) of every person, as floats on the GPU
#             for box, conf in zip(result.boxes.xyxy.cpu().numpy(), result.boxes.conf.cpu().numpy()):
#                 x1, y1, x2, y2 = box.astype(int)  # cv2 draws only with ints
#                 if conf > 0.75:
#                     cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
#                     cv2.putText(frame, f"person {conf:.2f}", (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
#
#             cv2.imshow("test", frame)
#             # without waitKey the window never draws anything; q = next video
#             if cv2.waitKey(1) & 0xFF == ord("q"):
#                 break
#
#         cap.release()
#
# cv2.destroyAllWindows()


file = "../func_files/users_files_kinect/person01_take01.avi"

cap = cv2.VideoCapture(file)
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

for i in tqdm(range(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))):
    ret, frame = cap.read()  # the frames one after another, no cap.set needed
    if not ret:
        break

    frame = preprocess_frame(frame, clahe)

    cv2.imwrite(f"tmp/frame{i}.jpg", frame)