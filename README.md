# 3D Gaussian Splatting Pipeline (From Scratch)

An end-to-end pipeline for generating a 3D representation from images or videos using **COLMAP (SfM)** and a custom **3D Gaussian Splatting engine**.

This project focuses on understanding the **full data flow**:

```
Images / Video → COLMAP (poses + sparse cloud) → Gaussian Splatting → Rendering
```

---

## 🚀 Features

* 📸 Supports both **image folders** and **video input**
* ⚙️ Fully automated **COLMAP CLI pipeline** (no GUI required)
* 🧠 Custom implementation of:

  * Data parsing (COLMAP outputs)
  * Gaussian initialization
  * Rendering & optimization (WIP / extendable)
* 🧹 Optional **automatic cleanup** for storage efficiency
* 🧱 Modular architecture for easy experimentation

---

## 📂 Project Structure

```
project/
├── src/
│   ├── inputs/
│   │   ├── images.py        # Image loader & preprocessing
│   │   └── video.py         # Video → frame extraction
│   ├── colmap_runner.py     # Runs COLMAP pipeline (CLI)
│   ├── colmap_parser.py     # Parses COLMAP outputs → numpy tensors
│   └── gaussian_engine.py   # Core Gaussian Splatting logic
│
├── data/
│   └── raw_images/          # Temporary working directory
│
├── outputs/
│   ├── sparse/              # COLMAP sparse output
│   └── dense/               # Optional dense output
│
├── run_pipeline.py          # Main pipeline entry point
├── requirements.txt
├── .gitignore
└── README.md
```

---

## ⚙️ Installation

### 1. Clone the repository

```
git clone <your-repo-url>
cd <repo-name>
```

---

### 2. Create environment

Using Conda (recommended):

```
conda create -n gsplit python=3.10 -y
conda activate gsplit
```

---

### 3. Install dependencies

```
pip install -r requirements.txt
```

---

### 4. Install COLMAP (Required)

COLMAP is **not included via pip**.

* Install manually from: https://colmap.github.io/
* Ensure this works:

```
colmap -h
```

---

## ▶️ Usage

### Run with image folder

```
python run_pipeline.py \
    --mode images \
    --input data/sample_images \
    --workspace outputs/run_1
```

---

### Run with video

```
python run_pipeline.py \
    --mode video \
    --input data/sample_video.mp4 \
    --workspace outputs/run_1
```

---

### Optional flags

```
--use_dense        # Enable dense reconstruction (slow)
--cleanup          # Delete raw images after pipeline completes
```

---

## 🧠 Pipeline Overview

### 1. Input Processing

* `images.py` → loads & standardizes images
* `video.py` → extracts frames

### 2. COLMAP (Structure from Motion)

* Feature extraction
* Matching
* Sparse reconstruction (camera poses)

### 3. Parsing

* Convert COLMAP outputs → NumPy tensors

### 4. Gaussian Splatting

* Initialize Gaussians from sparse points
* Optimize using multi-view images

---

## 📊 Output

* Camera parameters (intrinsics + extrinsics)
* Sparse point cloud
* (Optional) Dense point cloud
* Gaussian representation (WIP / extendable)

---

## ⚠️ Notes

* Images are temporarily stored in `data/raw_images/`
* If `--cleanup` is enabled, they are deleted after execution
* Recommended: 30–50 images for stable reconstruction
* Video input is internally converted into frames

---

## ❗ Common Issues

### COLMAP not found

```
'colmap' is not recognized
```

➡ Add COLMAP to your system PATH

---

### Poor reconstruction

* Ensure high overlap between images
* Avoid motion blur and reflections

---

### Slow execution

* Reduce image resolution
* Avoid `--use_dense` for quick runs

---

## 🛠️ Future Improvements

* [ ] Full Gaussian Splatting training loop
* [ ] Real-time rendering
* [ ] GUI / Web interface
* [ ] Dataset caching system
* [ ] Multi-GPU optimization

---

## 🤝 Contributing

Pull requests and improvements are welcome.
Focus areas:

* Optimization
* Rendering quality
* Better data handling

---

## 🙌 Acknowledgements

* COLMAP for Structure-from-Motion
* Open3D for visualization
* PyTorch for optimization backend

---

## 📌 Final Note

This project is designed as a **learning-first implementation** to deeply understand:

* Camera geometry
* Multi-view reconstruction
* Neural rendering pipelines

If you're building this from scratch — you're on the right path.
