#coding:utf-8
from ultralytics import YOLO

model = YOLO("runs/detect/train-5/weights/last.pt")
# Use the model # datasets/dataset/images/
if __name__ == '__main__':
    # Use the model
    results = model.train(data=r'D:\D069.YOLOv8课堂行为检测系统（含报告）\class_Detection_end\car\data.yaml',
                          epochs=4,
                          batch=8)

    # success = model.export(format='onnx')



