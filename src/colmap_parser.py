import numpy as np
import os
import open3d as o3d
import struct
from pathlib import Path
import subprocess


COLMAP_BIN = Path(r"C:\Users\SURAJ\Downloads\colmap-x64-windows-cuda\bin\colmap.exe")

def ensure_txt_exists(sparse_path):
     """
     Ensure COLMAP TXT files exist by converting from BIN if needed.
     """
     cameras_txt = os.path.join(sparse_path, "cameras.txt")

    #   Already exists → do nothing
     if os.path.exists(cameras_txt):
         return

     print("[INFO] TXT files not found. Converting BIN → TXT using COLMAP...")

     try:
         subprocess.run([
             str(COLMAP_BIN), "model_converter",
             "--input_path", sparse_path,
             "--output_path", sparse_path,
             "--output_type", "TXT"
         ], 
       capture_output=True,
        text=True
        )

         print("[INFO] Conversion successful.")

     except subprocess.CalledProcessError:
         raise RuntimeError(
             "COLMAP model_converter failed. "
             "Make sure COLMAP is installed and added to PATH."
         )

# -----------------------------
# Utility functions
# -----------------------------

def qvec2rotmat(qvec):
    """
    Convert quaternion (qw, qx, qy, qz) to rotation matrix.
    """
    qvec = qvec / np.linalg.norm(qvec)  # ✅ Fix: normalize quaternion

    w, x, y, z = qvec
    return np.array([
        [1 - 2*y*y - 2*z*z, 2*x*y - 2*z*w,     2*x*z + 2*y*w],
        [2*x*y + 2*z*w,     1 - 2*x*x - 2*z*z, 2*y*z - 2*x*w],
        [2*x*z - 2*y*w,     2*y*z + 2*x*w,     1 - 2*x*x - 2*y*y]
    ])

def read_next_bytes(fid, num_bytes, format_char_sequence, endian="<"):
    data = fid.read(num_bytes)
    return struct.unpack(endian + format_char_sequence, data)

# -----------------------------
# Cameras
# -----------------------------

def parse_cameras_bin(path):
    cameras = {}

    with open(path, "rb") as f:
        num_cameras = read_next_bytes(f, 8, "Q")[0]

        for _ in range(num_cameras):
            camera_id = read_next_bytes(f, 4, "i")[0]
            model_id = read_next_bytes(f, 4, "i")[0]
            width = read_next_bytes(f, 8, "Q")[0]
            height = read_next_bytes(f, 8, "Q")[0]

            # -----------------------------
            # Handle models properly
            # -----------------------------

            if model_id == 0:  # SIMPLE_PINHOLE
                num_params = 3
                params = read_next_bytes(f, 8 * num_params, "d" * num_params)
                fx = fy = params[0]
                cx = params[1]
                cy = params[2]

            elif model_id == 1:  # PINHOLE
                num_params = 4
                params = read_next_bytes(f, 8 * num_params, "d" * num_params)
                fx, fy, cx, cy = params

            elif model_id == 2:  # SIMPLE_RADIAL ✅ FIX
                num_params = 4
                params = read_next_bytes(f, 8 * num_params, "d" * num_params)
                f_val, cx, cy, _k = params
                fx = fy = f_val

            elif model_id == 3:  # RADIAL
                num_params = 5
                params = read_next_bytes(f, 8 * num_params, "d" * num_params)
                f_val, cx, cy, _, _ = params
                fx = fy = f_val

            else:
                raise ValueError(f"Unsupported camera model id: {model_id}")

            cameras[camera_id] = {
                "width": width,
                "height": height,
                "fx": fx,
                "fy": fy,
                "cx": cx,
                "cy": cy
            }

    return cameras


# -----------------------------
# Images (poses)
# -----------------------------

def parse_images_bin(path):
    images = {}

    with open(path, "rb") as f:
        num_images = read_next_bytes(f, 8, "Q")[0]

        for _ in range(num_images):
            image_id = read_next_bytes(f, 4, "i")[0]

            qvec = np.array(read_next_bytes(f, 8 * 4, "d" * 4))
            tvec = np.array(read_next_bytes(f, 8 * 3, "d" * 3))

            camera_id = read_next_bytes(f, 4, "i")[0]

            # Read image name (null-terminated string)
            name = ""
            while True:
                char = read_next_bytes(f, 1, "c")[0]
                if char == b"\x00":
                    break
                name += char.decode("utf-8")

            # Skip 2D points
            num_points2D = read_next_bytes(f, 8, "Q")[0]
            f.seek(num_points2D * (8 * 2 + 8), 1)

            # Convert pose
            R = qvec2rotmat(qvec)
            t = tvec.reshape(3, 1)

            R_c2w = R.T
            t_c2w = -R.T @ t

            images[image_id] = {
                "R": R_c2w,
                "t": t_c2w,
                "camera_id": camera_id,
                "name": name
            }

    return images


# -----------------------------
# Points3D (sparse)
# -----------------------------

def parse_points3D_bin(path):
    xyz = []
    rgb = []

    with open(path, "rb") as f:
        num_points = read_next_bytes(f, 8, "Q")[0]

        for _ in range(num_points):
            _id = read_next_bytes(f, 8, "Q")[0]
            X, Y, Z = read_next_bytes(f, 8 * 3, "d" * 3)
            R, G, B = read_next_bytes(f, 3, "BBB")

            _error = read_next_bytes(f, 8, "d")[0]

            track_length = read_next_bytes(f, 8, "Q")[0]
            f.seek(track_length * (4 + 4), 1)

            xyz.append([X, Y, Z])
            rgb.append([R, G, B])

    return np.array(xyz), np.array(rgb)


# -----------------------------
# Dense Reconstruction (Open3D)
# -----------------------------

def parse_colmap_dense(dense_path):
    """
    Parse COLMAP dense reconstruction using Open3D.

    Input:
        dense_path = ".../dense"

    Output:
        dict:
            xyz: (N,3)
            rgb: (N,3)
    """

    ply_path = os.path.join(dense_path, "fused.ply")

    if not os.path.exists(ply_path):
        raise FileNotFoundError(f"{ply_path} not found")

    pcd = o3d.io.read_point_cloud(ply_path)

    xyz = np.asarray(pcd.points)
    rgb = np.asarray(pcd.colors) * 255

    return {
        "xyz": xyz,
        "rgb": rgb.astype(np.uint8)
    }


# -----------------------------
# Main API (Sparse)
# -----------------------------

def parse_colmap_binary(sparse_path):
    cameras_bin = os.path.join(sparse_path, "cameras.bin")
    images_bin = os.path.join(sparse_path, "images.bin")
    points_bin = os.path.join(sparse_path, "points3D.bin")

    cameras = parse_cameras_bin(cameras_bin)
    images_raw = parse_images_bin(images_bin)
    xyz, rgb = parse_points3D_bin(points_bin)

    images = []

    for img_id in sorted(images_raw.keys()):
        data = images_raw[img_id]
        cam = cameras[data["camera_id"]]

        images.append({
            "image_name": data["name"],
            "R": data["R"],
            "t": data["t"],
            "fx": cam["fx"],
            "fy": cam["fy"],
            "cx": cam["cx"],
            "cy": cam["cy"],
            "width": cam["width"],
            "height": cam["height"]
        })

    return images, {
        "xyz": xyz,
        "rgb": rgb
    }


def parse_colmap(sparse_path, ensure_txt=True):
    """
    Unified COLMAP parser.

    Priority:
        1. Binary (.bin) → FAST, default
        2. TXT (.txt) → fallback or debug

    Args:
        sparse_path: path to COLMAP sparse folder
        ensure_txt: if True → auto-generate TXT files
    """

    # Handle case: sparse vs sparse/0
    if not os.path.exists(os.path.join(sparse_path, "cameras.bin")) :
        sparse_path = os.path.join(sparse_path, "0")

    cameras_bin = os.path.join(sparse_path, "cameras.bin")

    if os.path.exists(cameras_bin):
        print("[INFO] Using COLMAP binary format (.bin)")
        images, points = parse_colmap_binary(sparse_path)

        # Optional: also generate TXT
        if ensure_txt:
            ensure_txt_exists(sparse_path)

        return images, points
    else:
        raise FileNotFoundError(
            f"No COLMAP model found in: {sparse_path}\n"
            f"Expected cameras.bin or cameras.txt"
        )

# -----------------------------
# Quick Test
# -----------------------------

if __name__ == "__main__":
    sparse_path = "C:/Users/SURAJ/Documents/3D Gaussian Splatting/outputs/demo/colmap/sparse/0"
    dense_path = "outputs/dense"

    # ✅ Use unified API
    images, points_sparse = parse_colmap(sparse_path, ensure_txt=True)

    print("Sparse:")
    print("Number of images:", len(images))
    print("Number of points:", points_sparse["xyz"].shape)

    print("\nSample image entry:")
    print(images[0])

    # Dense
    try:
        points_dense = parse_colmap_dense(dense_path)

        print("\nDense:")
        print("Number of dense points:", points_dense["xyz"].shape)

    except FileNotFoundError as e:
        print("\nDense data not found:", e)