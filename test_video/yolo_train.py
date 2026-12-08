import os

from ultralytics import YOLO

# run from test_video/ (the paths below are relative to it); the results go to test_video/wyniki
RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "wyniki")

model = YOLO("models/yolov8n.pt")

model.train(data="datasets/yolov26_ir/data.yaml", epochs=80, project=RESULTS, freeze=22, optimizer="sgd")

model.save("models/yolov8_ir.pt")

model = YOLO("models/yolo26l.pt")

model.train(data="datasets/yolov26_ir/data.yaml", epochs=80, project=RESULTS, freeze=23, optimizer="sgd")

model.save("models/yolov26_ir.pt")