from pathlib import Path
import cv2


def extract_frames(video_path, output_dir, frame_step=10, max_frames=200):
    video_path = Path(video_path)
    output_dir = Path(output_dir)

    # Validate input video
    if not video_path.exists():
        raise FileNotFoundError("Video file not found.")

    # Create output directory (consistent with image.py)
    output_dir.mkdir(parents=True, exist_ok=True)

    for f in output_dir.iterdir():
        if f.is_file():
            f.unlink()

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise RuntimeError("Failed to open video.")

    count = 0
    saved = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if count % frame_step == 0:
            out_path = output_dir / f"img_{saved:05d}.jpg"
            cv2.imwrite(str(out_path), frame)
            saved += 1

            if max_frames and saved >= max_frames:
                break

        count += 1

    cap.release()

    print(f"[INFO] Extracted {saved} frames to {output_dir}")
    return saved