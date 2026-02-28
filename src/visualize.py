import numpy as np
import open3d as o3d


# -----------------------------
# Create camera frustum
# -----------------------------

def create_camera_frustum(R, t, fx, fy, cx, cy, width, height, scale=0.2):
    """
    Create a camera frustum (pyramid) in world coordinates
    """

    # Camera center
    C = t.flatten()

    # Image plane corners in camera space
    corners_cam = np.array([
        [(0 - cx) / fx, (0 - cy) / fy, 1],
        [(width - cx) / fx, (0 - cy) / fy, 1],
        [(width - cx) / fx, (height - cy) / fy, 1],
        [(0 - cx) / fx, (height - cy) / fy, 1],
    ])

    # Scale frustum size
    corners_cam *= scale

    # Convert to world coordinates
    corners_world = (R @ corners_cam.T + t).T

    # Combine center + corners
    points = np.vstack([C, corners_world])

    # Define lines (edges)
    lines = [
        [0, 1], [0, 2], [0, 3], [0, 4],  # pyramid sides
        [1, 2], [2, 3], [3, 4], [4, 1]   # base rectangle
    ]

    colors = [[1, 0, 0] for _ in lines]  # red

    line_set = o3d.geometry.LineSet()
    line_set.points = o3d.utility.Vector3dVector(points)
    line_set.lines = o3d.utility.Vector2iVector(lines)
    line_set.colors = o3d.utility.Vector3dVector(colors)

    return line_set


# -----------------------------
# Visualize everything
# -----------------------------

def visualize_scene(images, points3D):
    geometries = []

    # -----------------------------
    # Point cloud
    # -----------------------------
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points3D["xyz"])

    if "rgb" in points3D:
        colors = points3D["rgb"] / 255.0
        pcd.colors = o3d.utility.Vector3dVector(colors)

    geometries.append(pcd)

    # -----------------------------
    # Cameras
    # -----------------------------
    for img in images:
        frustum = create_camera_frustum(
            img["R"],
            img["t"],
            img["fx"],
            img["fy"],
            img["cx"],
            img["cy"],
            img["width"],
            img["height"],
            scale=0.3
        )
        geometries.append(frustum)

    # -----------------------------
    # Coordinate frame (origin)
    # -----------------------------
    axis = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.5)
    geometries.append(axis)

    # -----------------------------
    # Launch viewer
    # -----------------------------
    o3d.visualization.draw_geometries(geometries)