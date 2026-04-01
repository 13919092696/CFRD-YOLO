import warnings
warnings.filterwarnings('ignore')
from ultralytics import YOLO


if __name__ == '__main__':
    model = YOLO('runs/train/exp10/weights/best.pt') # select your model.pt path
    model.predict(source='/tmp/',
                  imgsz=640,
                  project='runs/detect',
                  name='exp',
                  save=True,
                )