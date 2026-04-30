from pathlib import Path
import random
import shutil
import yaml
import torch
from ultralytics import YOLO
from multiprocessing import freeze_support
import zipfile

TRAIN_SPLIT = 0.9
EPOCHS = 100
BATCH_SIZE = 16
IMG_SIZE = 640

def unzip_dataset(zip_path: Path, output_dir: Path):
    if not zip_path.exists():
        raise FileNotFoundError(f"Zip file not found: {zip_path}")

    print(f"Extracting {zip_path} to {output_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(zip_path, "r") as zip_ref:
        zip_ref.extractall(output_dir)

    print("Dataset extraction complete.")

def train_val_split(images_dir, labels_dir, train_pct, train_img, train_lbl, val_img, val_lbl):
    images = sorted(images_dir.glob("*"))
    labels = sorted(labels_dir.glob("*"))

    assert len(images) == len(labels), "Image/label count mismatch"

    pairs = list(zip(images, labels))
    random.shuffle(pairs)

    split_idx = int(len(pairs) * train_pct)
    train_set = pairs[:split_idx]
    val_set = pairs[split_idx:]

    for img, lbl in train_set:
        shutil.copy(img, train_img / img.name)
        shutil.copy(lbl, train_lbl / lbl.name)

    for img, lbl in val_set:
        shutil.copy(img, val_img / img.name)
        shutil.copy(lbl, val_lbl / lbl.name)

def create_data_yaml(classes_txt, output_yaml, data_dir):
    with open(classes_txt) as f:
        classes = [c.strip() for c in f if c.strip()]

    data = {
        "path": str(data_dir),
        "train": "train/images",
        "val": "validation/images",
        "nc": len(classes),
        "names": classes,
    }

    with open(output_yaml, "w") as f:
        yaml.dump(data, f, sort_keys=False)

def filter_obb_labels_keep_class_zero(
    labels_dir: Path,
    images_dir: Path,
    delete_empty_images: bool = True,
):
    labels_dir = Path(labels_dir)
    images_dir = Path(images_dir)

    removed_boxes = 0
    removed_images = 0

    for label_file in labels_dir.glob("*.txt"):
        with open(label_file, "r") as f:
            lines = f.readlines()

        kept_lines = []
        for line in lines:
            parts = line.strip().split()
            if not parts:
                continue

            class_id = int(parts[0])
            if class_id == 0:
                kept_lines.append(line)
            else:
                removed_boxes += 1

        if kept_lines:
            with open(label_file, "w") as f:
                f.writelines(kept_lines)
        else:
            # No valid boxes left
            label_file.unlink()

            if delete_empty_images:
                img_name = label_file.stem
                for ext in [".jpg", ".png", ".jpeg"]:
                    img_path = images_dir / f"{img_name}{ext}"
                    if img_path.exists():
                        img_path.unlink()
                        removed_images += 1
                        break

    print(
        f"Filtered labels: removed {removed_boxes} non-class-0 boxes, "
        f"removed {removed_images} empty images."
    )

def clear_dir(path: Path):
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)

if __name__ == "__main__":
    freeze_support()

    assert torch.cuda.is_available(), "CUDA not available"
    print("Using GPU:", torch.cuda.get_device_name(0))

    ROOT = Path.cwd() / "notebook-arrow" 
    CUSTOM_DATA = ROOT / "custom_data"
    DATA_DIR = ROOT / "data"

    RUNS_DIR = ROOT / "runs"
    RUNS_DIR.mkdir(parents=True, exist_ok=True)

    TRAIN_IMG = DATA_DIR / "train" / "images"
    TRAIN_LBL = DATA_DIR / "train" / "labels"
    VAL_IMG = DATA_DIR / "validation" / "images"
    VAL_LBL = DATA_DIR / "validation" / "labels"

    clear_dir(DATA_DIR / "train")
    clear_dir(DATA_DIR / "validation")

    for p in [TRAIN_IMG, TRAIN_LBL, VAL_IMG, VAL_LBL]:
        p.mkdir(parents=True, exist_ok=True)

    DATA_ZIP = ROOT / "data.zip"
    unzip_dataset(DATA_ZIP, CUSTOM_DATA)

    filter_obb_labels_keep_class_zero(
        labels_dir=CUSTOM_DATA / "labels",
        images_dir=CUSTOM_DATA / "images",
        delete_empty_images=True,
    )
    train_val_split(
        images_dir=CUSTOM_DATA / "images",
        labels_dir=CUSTOM_DATA / "labels",
        train_pct=TRAIN_SPLIT,
        train_img=TRAIN_IMG,
        train_lbl=TRAIN_LBL,
        val_img=VAL_IMG,
        val_lbl=VAL_LBL,
    )

    DATA_YAML = ROOT / "data.yaml"
    create_data_yaml(CUSTOM_DATA / "classes.txt", DATA_YAML, DATA_DIR)

    model = YOLO("yolo11s-obb.pt")

    model.train(
        data=str(DATA_YAML),
        epochs=EPOCHS,
        imgsz=IMG_SIZE,
        batch=BATCH_SIZE,
        device=0,
        amp=True,
        workers=8,
        project=str(RUNS_DIR),
        name="detect/train",
    )

    best_model = YOLO(ROOT / "runs/detect/train/weights/best.pt")

    best_model.predict(
        source=str(VAL_IMG),
        imgsz=IMG_SIZE,
        conf=0.25,
        save=True,
        project=str(RUNS_DIR),
        name="detect/predict",
        device=0,
    )

    print("Training complete")
