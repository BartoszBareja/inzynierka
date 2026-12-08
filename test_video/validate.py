from ultralytics import YOLO

models = ["yolov8n", "yolov8_ir", "yolo26l", "yolov26_ir"]

out = []

for model in models:
    tmp = YOLO(f"models/{model}.pt")
    out.append(tmp.val(data="datasets/yolov26_val/data.yaml").results_dict)

for i in range(len(models)):
    print(models[i])
    print(out[i])