from ultralytics import YOLO
import torch

DATASET_YAML  = "C:/Users/nayan/Downloads/Srishti/computer vision/YOLO_dataset/data.yaml"
MODEL_VARIANT = "yolov8n.pt"
EPOCHS        = 50
IMG_SIZE      = 640
BATCH_SIZE    = 8
PROJECT_NAME  = "runs"
RUN_NAME      = "anpr_v1"
DEVICE        = "0" if torch.cuda.is_available() else "cpu"


def train():
    print(f"Device  : {DEVICE}")
    print(f"Dataset : {DATASET_YAML}")

    model = YOLO(MODEL_VARIANT)

    model.train(
        data     = DATASET_YAML,
        epochs   = EPOCHS,
        imgsz    = IMG_SIZE,
        batch    = BATCH_SIZE,
        project  = PROJECT_NAME,
        name     = RUN_NAME,
        device   = DEVICE,
        patience = 15,
        save     = True,
        plots    = True,
        verbose  = True,
    )

    print("Training complete.")
    print("Weights saved at: runs/anpr_v1/weights/best.pt")


if __name__ == "__main__":
    train()
