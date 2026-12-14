
from ultralytics import YOLO

model = YOLO("yolo26n.pt")

results = model.predict(
    source=0,
    classes=[0],
    show=True,
    device="cpu",
    imgsz=416,
    conf=0.5
)
