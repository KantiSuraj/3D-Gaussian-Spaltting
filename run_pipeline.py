import argparse
from pathlib import Path
from src.inputs.video import extract_frames
from src.inputs.image import prepare_image_folder
from src.colmap_runner import run_colmap_sparse, run_colmap_dense
from src.colmap_parser import parse_colmap ,parse_colmap_dense  
from src.visualize import visualize_scene
#from src.gaussian_engine import train_gaussians  
from multiprocessing import Process


def visualize_async(images, points):
    p = Process(target=visualize_scene, args=(images, points))
    p.start()
    return p

def main(mode, input_path, workspace, use_dense=False):

    workspace = Path(workspace)

    # VISUALIZE MODE (EARLY EXIT)
    if mode == "visualize":
        sparse = workspace / "colmap" / "sparse" / "0"

        if not sparse.exists():
            raise FileNotFoundError("Sparse model not found. Run pipeline first.")

        images, points = parse_colmap(sparse)
        p1 = visualize_async(images, points)

        if use_dense:
            fused = workspace / "colmap_dense" / "fused.ply"
            if not fused.exists():
                raise FileNotFoundError("Fuse model not found. Run pipeline first , with use dense equal True")
            points_dense = parse_colmap_dense(fused)
            p2 = visualize_async(images, points_dense)

        p1.join()
        if use_dense:
            p2.join()

        return 

    # CLEANUP (only for pipeline modes)
    for sub in ["images", "colmap", "colmap_dense"]:
        path = workspace / sub
        if path.exists():
            for f in path.iterdir():
                if f.is_file():
                    f.unlink()

    img_dir = workspace / "images"

    # INPUT PREP
    if mode == "video":
        extract_frames(input_path, img_dir, frame_step=10, max_frames=200)
    else:
        prepare_image_folder(input_path, img_dir)

    # COLMAP SPARSE
    db, sparse = run_colmap_sparse(img_dir, workspace / "colmap")
    images, points3D = parse_colmap(sparse)

    # COLMAP DENSE
    if use_dense:
        fused = run_colmap_dense(img_dir, sparse, workspace / "colmap_dense")
        points3D = parse_colmap_dense(fused)

    return
    # # feed into gaussian engine
    # train_gaussians(cameras, images, points3D, img_dir)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["images","video","visualize"], required=True) 
    parser.add_argument("--input", required=True)
    parser.add_argument("--workspace", default="outputs/run_1")
    parser.add_argument("--use_dense", action="store_true")
    args = parser.parse_args()
    main(args.mode, args.input, args.workspace, args.use_dense)

#python run_pipeline.py --mode images --input "C:\Users\SURAJ\Downloads\gerrard-hall\images" --workspace "outputs/demo" --use_dense