from pathlib import Path
import torch
from ultralytics import YOLO
import matplotlib.pyplot as plt

ROOT = Path.cwd()
IMG_SIZE = 640
CONF_THRESHOLD = 0.25

# Relative to ROOT
MODEL_PATH = ROOT / "notebook-arrow" / "runs" / "detect" / "train" / "weights" / "best.pt"
IMAGE_PATH = ROOT / "images" / "image88.jpg"
OUTPUT_DIR = ROOT / "notebook-arrow" / "runs" / "inference"


def main():
    assert MODEL_PATH.exists(), f"Model not found: {MODEL_PATH}"
    assert IMAGE_PATH.exists(), f"Image not found: {IMAGE_PATH}"

    device = 0 if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    model = YOLO(MODEL_PATH)

    results = model.predict(
        source=str(IMAGE_PATH),
        imgsz=IMG_SIZE,
        conf=CONF_THRESHOLD,
        device=device,
        save=True,
        project=str(OUTPUT_DIR),
        name="result",
        verbose=False,
    )
    annotated = results[0].plot()          # BGR numpy array
    annotated = annotated[..., ::-1]       # BGR to RGB

    plt.figure(figsize=(8, 8))
    plt.imshow(annotated)
    plt.axis("off")
    plt.title("YOLO Prediction")
    plt.show()

    print(f"Output saved to: {OUTPUT_DIR / 'result'}")


if __name__ == "__main__":
    main()
