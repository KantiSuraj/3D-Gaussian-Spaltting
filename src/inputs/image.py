import shutil
from pathlib import Path
import cv2
import re


def is_image_file(filename):
    return filename.lower().endswith((".jpg", ".jpeg", ".png", ".bmp"))

def natural_key(p):
    return [int(text) if text.isdigit() else text.lower()
            for text in re.split(r'(\d+)', p.name)]

def prepare_image_folder(input_path, output_dir, resize_max=None):
    input_path = Path(input_path)
    output_dir = Path(output_dir)

    if not input_path.exists():
        raise FileNotFoundError("Input path does not exist.")

    # Safety check: prevent deleting dangerous folders
    if output_dir.resolve() in [Path("/"), Path.cwd().resolve()]:
        raise RuntimeError("Unsafe output directory.")

    output_dir.mkdir(parents=True, exist_ok=True)

    # Clear only files inside (safer than rmtree)
    for f in output_dir.iterdir():
        if f.is_file():
            f.unlink()

    image_paths = []

    if input_path.is_dir():
        image_paths = sorted([p for p in input_path.iterdir() if is_image_file(p.name)],key=natural_key)
    elif input_path.is_file() and is_image_file(input_path.name):
        image_paths = [input_path]
    else:
        raise ValueError("Invalid input path.")

    if not image_paths:
        raise ValueError("No images found.")

    print(f"[INFO] Found {len(image_paths)} images")

    for idx, img_path in enumerate(image_paths):

        out_name = f"img_{idx:05d}.jpg"
        out_path = output_dir / out_name

        if resize_max is None:
            shutil.copy2(img_path, out_path)
        else:
            img = cv2.imread(str(img_path))
            if img is None:
                print(f"[WARNING] Skipping {img_path}")
                continue

            h, w = img.shape[:2]
            scale = resize_max / max(h, w)

            if scale < 1.0:
                new_w = int(w * scale)
                new_h = int(h * scale)
                img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)

            cv2.imwrite(str(out_path), img)

    print(f"[INFO] Images ready at: {output_dir}")
    return str(output_dir)