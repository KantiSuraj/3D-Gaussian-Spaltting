from pathlib import Path
import subprocess
import shutil

COLMAP_BIN = Path(r"C:\Users\SURAJ\Downloads\colmap-x64-windows-cuda\bin\colmap.exe")


def clear_directory(path: Path):
    if path.exists():
        for p in path.iterdir():
            if p.is_file():
                p.unlink()
            elif p.is_dir():
                shutil.rmtree(p)


def run_colmap_sparse(image_path, workspace):
    image_path = Path(image_path)
    workspace = Path(workspace)

    workspace.mkdir(parents=True, exist_ok=True)

    db_path = workspace / "database.db"
    sparse_root = workspace / "sparse"

    # Clean DB
    if db_path.exists():
        db_path.unlink()

    # Clean sparse folder
    clear_directory(sparse_root)
    sparse_root.mkdir(parents=True, exist_ok=True)

    if not COLMAP_BIN.exists():
        raise FileNotFoundError("COLMAP executable not found")

    # 1. Feature extraction
    subprocess.check_call([
        str(COLMAP_BIN),
        "feature_extractor",
        "--database_path", str(db_path),
        "--image_path", str(image_path)
    ])

    # 2. Matching
    subprocess.check_call([
        str(COLMAP_BIN),
        "exhaustive_matcher",
        "--database_path", str(db_path)
    ])

    # 3. Mapping
    subprocess.check_call([
        str(COLMAP_BIN),
        "mapper",
        "--database_path", str(db_path),
        "--image_path", str(image_path),
        "--output_path", str(sparse_root)
    ])

    # After mapper → model will be in sparse/0
    model_path = sparse_root / "0"

    if not model_path.exists():
        raise RuntimeError("COLMAP failed to generate sparse model")

    return str(db_path), str(model_path)


def run_colmap_dense(image_path, sparse_path, dense_workspace):
    image_path = Path(image_path)
    sparse_path = Path(sparse_path)
    dense_workspace = Path(dense_workspace)

    dense_workspace.mkdir(parents=True, exist_ok=True)

    if not COLMAP_BIN.exists():
        raise FileNotFoundError("COLMAP executable not found")
    
    # Undistort images
    subprocess.check_call([
        str(COLMAP_BIN),
        "image_undistorter",
        "--image_path", str(image_path),
        "--input_path", str(sparse_path),
        "--output_path", str(dense_workspace),
        "--output_type", "COLMAP"
    ])

    # Patch match stereo
    subprocess.check_call([
        str(COLMAP_BIN),
        "patch_match_stereo",
        "--workspace_path", str(dense_workspace),
        "--PatchMatchStereo.geom_consistency", "true"
    ])

    # Fusion
    fused_path = dense_workspace / "fused.ply"

    subprocess.check_call([
        str(COLMAP_BIN),
        "stereo_fusion",
        "--workspace_path", str(dense_workspace),
        "--output_path", str(fused_path)
    ])

    return str(fused_path)