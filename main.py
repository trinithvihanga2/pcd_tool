"""
Partial Point Cloud Generator — RL-NBV Paper Method
====================================================

Windows-compatible version using Open3D RaycastingScene (CPU, no EGL/display).
Depth-to-PNG pipeline: ray-cast depth → EXR → clamp → uint16 → PNG

Kinect intrinsics (paper default, 640x480):
  fx = fy = 525.0   cx = 319.5   cy = 239.5

Requirements:
    pip install open3d numpy matplotlib Pillow imageio

Usage:
    python generate_partial_pointclouds.py --obj model.obj
    python generate_partial_pointclouds.py --obj model.obj --n_views 33 --output ./output
"""

import argparse
import math
import os

import numpy as np
import open3d as o3d
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    import imageio
    HAS_IMAGEIO = True
except ImportError:
    HAS_IMAGEIO = False


# ---------------------------------------------------------------------------
# Kinect intrinsics — paper default
# ---------------------------------------------------------------------------

KINECT_W  = 640
KINECT_H  = 480
KINECT_FX = 525.0
KINECT_FY = 525.0
KINECT_CX = 319.5
KINECT_CY = 239.5


# ---------------------------------------------------------------------------
# 1. Load, center, normalize so furthest point = 0.8
# ---------------------------------------------------------------------------

def load_and_normalize(obj_path: str, scale: float = 0.8) -> o3d.geometry.TriangleMesh:
    mesh = o3d.io.read_triangle_mesh(obj_path, enable_post_processing=True)
    if not mesh.has_vertices():
        raise ValueError(f"Failed to load mesh: {obj_path}")
    mesh.compute_vertex_normals()

    vertices = np.asarray(mesh.vertices)
    centroid = vertices.mean(axis=0)
    mesh.translate(-centroid)

    vertices = np.asarray(mesh.vertices)
    max_dist = np.max(np.linalg.norm(vertices, axis=1))
    if max_dist > 0:
        mesh.scale(scale / max_dist, center=(0, 0, 0))

    final_max = np.max(np.linalg.norm(np.asarray(mesh.vertices), axis=1))
    print(f"[load]  vertices   = {len(mesh.vertices)}")
    print(f"[load]  triangles  = {len(mesh.triangles)}")
    print(f"[load]  max radius = {final_max:.4f}  (target = {scale})")
    return mesh


# ---------------------------------------------------------------------------
# 2. Fibonacci sphere — N viewpoints on unit sphere (radius = 1.0)
# ---------------------------------------------------------------------------

def fibonacci_sphere(n: int, radius: float = 1.0) -> np.ndarray:
    golden_ratio = (1 + math.sqrt(5)) / 2
    golden_angle = 2 * math.pi * (1 - 1 / golden_ratio)

    pts = []
    for i in range(n):
        y     = 1 - (2 * i + 1) / n
        r     = math.sqrt(max(0.0, 1 - y * y))
        theta = golden_angle * i
        pts.append([r * math.cos(theta) * radius,
                    y * radius,
                    r * math.sin(theta) * radius])

    return np.array(pts, dtype=np.float64)


# ---------------------------------------------------------------------------
# 3. Camera axes from eye position (looking at origin)
# ---------------------------------------------------------------------------

def camera_axes(eye: np.ndarray,
                target: np.ndarray = None,
                up: np.ndarray = None):
    """
    Returns (right, up_new, fwd, origin).
    fwd   = unit vector from eye TOWARD target  (+Z into scene)
    right = unit vector to camera's right       (+X)
    up_new= unit vector upward in camera space  (+Y)
    """
    if target is None:
        target = np.zeros(3)
    if up is None:
        up = np.array([0.0, 1.0, 0.0])

    eye    = np.asarray(eye,    dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    up     = np.asarray(up,     dtype=np.float64)

    fwd = target - eye
    fwd /= np.linalg.norm(fwd)

    if abs(np.dot(fwd, up)) > 0.999:
        up = np.array([1.0, 0.0, 0.0])

    right  = np.cross(fwd, up)
    right /= np.linalg.norm(right)
    up_new = np.cross(right, fwd)   # already unit length

    return right, up_new, fwd, eye


# ---------------------------------------------------------------------------
# 4. Render depth via RaycastingScene → partial point cloud
# ---------------------------------------------------------------------------

def render_partial_pcd(mesh: o3d.geometry.TriangleMesh,
                        eye: np.ndarray) -> o3d.geometry.PointCloud:
    """
    Cast one ray per pixel from the virtual Kinect at `eye`.

    Ray construction (world space):
        origin = eye
        dir    = normalize( fwd + xc*right + yc*up )
                 where xc = (u - cx)/fx,  yc = (v - cy)/fy

    t_hit from RaycastingScene is distance along the unit ray direction.
    Back-project:  P_world = eye + t * dir_unit
    """
    # Build scene
    scene  = o3d.t.geometry.RaycastingScene()
    mesh_t = o3d.t.geometry.TriangleMesh.from_legacy(mesh)
    scene.add_triangles(mesh_t)

    right, up_vec, fwd, origin = camera_axes(eye)

    # Pixel grid
    us = np.arange(KINECT_W, dtype=np.float64)
    vs = np.arange(KINECT_H, dtype=np.float64)
    uu, vv = np.meshgrid(us, vs)   # (H, W)

    # Camera-space offsets
    xc = (uu - KINECT_CX) / KINECT_FX   # (H, W)
    yc = (vv - KINECT_CY) / KINECT_FY   # (H, W)  image Y increases downward

    # World-space ray directions (unnormalized)
    # Note: image Y-down maps to -up in camera convention
    dirs = (fwd[np.newaxis, np.newaxis, :]
          + xc[..., np.newaxis] * right[np.newaxis, np.newaxis, :]
          - yc[..., np.newaxis] * up_vec[np.newaxis, np.newaxis, :])   # (H, W, 3)

    # Normalise
    norms     = np.linalg.norm(dirs, axis=-1, keepdims=True)
    dirs_unit = (dirs / norms).astype(np.float32)                       # (H, W, 3)

    # Origins array (constant)
    origins = np.full(dirs_unit.shape, origin, dtype=np.float32)        # (H, W, 3)

    # Pack rays: (H*W, 6)
    rays = np.concatenate([
        origins.reshape(-1, 3),
        dirs_unit.reshape(-1, 3)
    ], axis=1)

    rays_t = o3d.core.Tensor(rays, dtype=o3d.core.Dtype.Float32)
    result = scene.cast_rays(rays_t)
    t_hit  = result["t_hit"].numpy().reshape(KINECT_H, KINECT_W)       # (H, W)

    # Valid hits: finite t_hit (background = inf)
    valid = np.isfinite(t_hit) & (t_hit > 0.0)
    if not np.any(valid):
        return o3d.geometry.PointCloud()

    t_v    = t_hit[valid].astype(np.float64)               # (N,)
    dirs_v = dirs_unit[valid].astype(np.float64)           # (N, 3)
    pts    = origin + t_v[:, np.newaxis] * dirs_v          # (N, 3)

    # Remove stray points outside object radius (0.8) + margin
    keep = np.linalg.norm(pts, axis=1) < 1.2
    pts  = pts[keep]

    pcd = o3d.geometry.PointCloud()
    if len(pts) > 0:
        pcd.points = o3d.utility.Vector3dVector(pts)
    return pcd


# ---------------------------------------------------------------------------
# 5. Render depth map via RaycastingScene → EXR/PNG pipeline
# ---------------------------------------------------------------------------

def render_depth_map(mesh: o3d.geometry.TriangleMesh,
                      eye: np.ndarray,
                      focal_length: float = 476.0,
                      width: int = 640,
                      height: int = 480) -> np.ndarray:
    """
    Render metric depth map (float32) using ray casting.
    
    Args:
        mesh: TriangleMesh to render
        eye: Camera position (looking at origin)
        focal_length: Focal length in pixels (default 476)
        width, height: Image resolution
    
    Returns:
        depth_map: (H, W) float32 array, depth in metric units (inf = no hit)
    """
    scene = o3d.t.geometry.RaycastingScene()
    mesh_t = o3d.t.geometry.TriangleMesh.from_legacy(mesh)
    scene.add_triangles(mesh_t)
    
    right, up_vec, fwd, origin = camera_axes(eye)
    
    # Pixel grid
    us = np.arange(width, dtype=np.float64)
    vs = np.arange(height, dtype=np.float64)
    uu, vv = np.meshgrid(us, vs)
    
    # Principal point (image center)
    cx = width / 2.0
    cy = height / 2.0
    
    # Camera-space offsets (using custom focal length)
    xc = (uu - cx) / focal_length
    yc = (vv - cy) / focal_length
    
    # World-space ray directions
    dirs = (fwd[np.newaxis, np.newaxis, :]
          + xc[..., np.newaxis] * right[np.newaxis, np.newaxis, :]
          - yc[..., np.newaxis] * up_vec[np.newaxis, np.newaxis, :])
    
    # Normalize
    norms = np.linalg.norm(dirs, axis=-1, keepdims=True)
    dirs_unit = (dirs / norms).astype(np.float32)
    
    origins = np.full(dirs_unit.shape, origin, dtype=np.float32)
    
    # Cast rays
    rays = np.concatenate([
        origins.reshape(-1, 3),
        dirs_unit.reshape(-1, 3)
    ], axis=1)
    
    rays_t = o3d.core.Tensor(rays, dtype=o3d.core.Dtype.Float32)
    result = scene.cast_rays(rays_t)
    depth = result["t_hit"].numpy().reshape(height, width)
    
    return depth.astype(np.float32)


def depth_to_png(depth_map: np.ndarray, 
                 path: str,
                 exr_path: str = None,
                 scale_factor: float = 100000.0):
    """
    Convert depth map to uint16 PNG.
    
    Pipeline:
      1. Save depth as EXR (optional, for inspection)
      2. Read as float32
      3. Clamp invalid values: depth < 0 and inf → 0
      4. Scale: depth_uint16 = depth * scale_factor
      5. Save as PNG (uint16)
    
    Args:
        depth_map: (H, W) float32 depth map
        path: Output PNG path
        exr_path: Optional EXR path for intermediate storage
        scale_factor: Scale for uint16 conversion (default 100000)
    """
    # Save EXR if imageio available and path provided
    if exr_path and HAS_IMAGEIO:
        try:
            imageio.imwrite(exr_path, depth_map)
            # Read back to mimic the described pipeline
            depth_float = imageio.imread(exr_path).astype(np.float32)
        except Exception as e:
            print(f"[warning] EXR save/load failed: {e}, using in-memory depth")
            depth_float = depth_map
    else:
        depth_float = depth_map
    
    # Clamp invalid values
    depth_float = np.where(np.isfinite(depth_float), depth_float, 0.0)
    depth_float = np.where(depth_float > 0, depth_float, 0.0)
    
    # Convert to uint16 (metric-like 16-bit encoding)
    depth_uint16 = (depth_float * scale_factor).astype(np.uint16)
    
    # Save as PNG using Open3D
    image = o3d.geometry.Image(depth_uint16)
    o3d.io.write_image(path, image)


# ---------------------------------------------------------------------------
# 5b. Save PNG visualization (depth map version)
# ---------------------------------------------------------------------------

def save_png(mesh: o3d.geometry.TriangleMesh,
             eye: np.ndarray,
             path: str,
             width: int = 640,
             height: int = 480,
             focal_length: float = 476.0):
    """
    Render and save depth-based PNG visualization.
    No scatter plots, no colormap — pure depth map as uint16 PNG.
    """
    depth_map = render_depth_map(mesh, eye, focal_length, width, height)
    
    # Save depth as uint16 PNG
    exr_path = path.replace(".png", ".exr") if HAS_IMAGEIO else None
    depth_to_png(depth_map, path, exr_path=exr_path)


# ---------------------------------------------------------------------------
# 6. Fig. 4-style overview — matplotlib 3D
# ---------------------------------------------------------------------------

def save_overview(mesh: o3d.geometry.TriangleMesh,
                  viewpoints: np.ndarray,
                  path: str,
                  width: int = 900,
                  height: int = 700):
    dpi = 100
    fig = plt.figure(figsize=(width / dpi, height / dpi), dpi=dpi)
    fig.patch.set_facecolor("#f2f2f2")
    ax = fig.add_subplot(111, projection="3d")
    ax.set_facecolor("#f2f2f2")

    # Unit sphere wireframe
    u = np.linspace(0, 2 * np.pi, 40)
    v = np.linspace(0, np.pi, 20)
    ax.plot_wireframe(
        np.outer(np.cos(u), np.sin(v)),
        np.outer(np.sin(u), np.sin(v)),
        np.outer(np.ones_like(u), np.cos(v)),
        color="#bbbbbb", linewidth=0.3, alpha=0.4
    )

    # Object surface samples
    pcd_obj = mesh.sample_points_uniformly(number_of_points=8000)
    pts = np.asarray(pcd_obj.points)
    ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2],
               c="#131e3f", s=0.4, linewidths=0, alpha=0.85)

    # Camera positions + mini frustums
    for eye in viewpoints:
        ax.scatter(*eye, color="#d91f1f", s=14, zorder=5)
        right, up_vec, fwd, _ = camera_axes(eye)
        sc   = 0.07
        base = eye + fwd * sc
        for dr, du in [(-1, -1), (1, -1), (1, 1), (-1, 1)]:
            corner = base + sc * 0.6 * (dr * right + du * up_vec)
            ax.plot([eye[0], corner[0]],
                    [eye[1], corner[1]],
                    [eye[2], corner[2]],
                    color="#d91f1f", linewidth=0.6)

    ax.set_xlabel("X", fontsize=7)
    ax.set_ylabel("Y", fontsize=7)
    ax.set_zlabel("Z", fontsize=7)
    ax.set_xlim(-1.3, 1.3)
    ax.set_ylim(-1.3, 1.3)
    ax.set_zlim(-1.3, 1.3)
    ax.view_init(elev=28, azim=45)
    ax.set_title("Fibonacci Viewpoints — Fig. 4 Style", fontsize=9)

    plt.tight_layout()
    plt.savefig(path, dpi=dpi, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"[overview]  {path}")


# ---------------------------------------------------------------------------
# 7. Main pipeline
# ---------------------------------------------------------------------------

def run(obj_path: str, n_views: int = 33, output_dir: str = "./output"):
    
    # Extract object name from path (e.g., "model.obj" → "model")
    obj_name = os.path.splitext(os.path.basename(obj_path))[0]
    obj_output_dir = os.path.join(output_dir, obj_name)
    os.makedirs(obj_output_dir, exist_ok=True)

    print(f"\n{'='*58}")
    print(f"  obj      : {obj_path}")
    print(f"  name     : {obj_name}")
    print(f"  output   : {obj_output_dir}")
    print(f"  views    : {n_views}  (Fibonacci sphere, radius = 1.0)")
    print(f"  Kinect   : {KINECT_W}x{KINECT_H}  "
          f"fx=fy={KINECT_FX}  cx={KINECT_CX}  cy={KINECT_CY}")
    print(f"  normalize: furthest point = 0.8  (fits inside unit sphere)")
    print(f"  renderer : Open3D RaycastingScene (CPU, Windows-safe)")
    print(f"  depth    : uint16 PNG pipeline (focal_length=476)")
    print(f"{'='*58}\n")

    mesh = load_and_normalize(obj_path, scale=0.8)
    viewpoints = fibonacci_sphere(n_views, radius=1.0)
    print(f"[views]  {n_views} Fibonacci viewpoints generated\n")

    save_overview(mesh, viewpoints, os.path.join(obj_output_dir, "overview_fig4.png"))

    # Save viewpoints coordinates to text file
    viewpoints_txt_path = os.path.join(obj_output_dir, "viewpoints_33.txt")
    with open(viewpoints_txt_path, 'w') as f:
        for i, eye in enumerate(viewpoints):
            f.write(f"{eye[0]:.6f} {eye[1]:.6f} {eye[2]:.6f}\n")
    print(f"[coords]  {viewpoints_txt_path}\n")

    counts = []
    for i, eye in enumerate(viewpoints):
        print(f"[{i+1:02d}/{n_views}]  eye={eye.round(3)}", end="  ")
        pcd = render_partial_pcd(mesh, eye)
        n   = len(pcd.points)
        counts.append(n)
        print(f"-> {n:6d} points")

        # Save as simplified numbering: 0.pcd, 1.pcd, etc.
        o3d.io.write_point_cloud(
            os.path.join(obj_output_dir, f"{i}.pcd"), pcd
        )
        # Save depth PNG with same numbering: 0.png, 1.png, etc.
        save_png(mesh, eye,
                 os.path.join(obj_output_dir, f"{i}.png"),
                 focal_length=476.0)

    print(f"\n{'='*58}")
    print(f"  output   -> {obj_output_dir}/")
    print(f"  files    -> 0.pcd, 1.pcd, ..., {n_views-1}.pcd")
    print(f"             0.png, 1.png, ..., {n_views-1}.png")
    print(f"  overview -> overview_fig4.png")
    if counts:
        print(f"  points/view:  min={min(counts)}  max={max(counts)}  "
              f"avg={int(sum(counts)/len(counts))}")
    print(f"{'='*58}\n")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate partial point clouds — RL-NBV paper method (Windows-safe)"
    )
    parser.add_argument("--obj",     required=True,  help="Path to .obj file")
    parser.add_argument("--n_views", type=int, default=33,
                        help="Number of Fibonacci viewpoints (default: 33)")
    parser.add_argument("--output",  default="./output",
                        help="Output directory (default: ./output)")
    args = parser.parse_args()

    run(obj_path=args.obj, n_views=args.n_views, output_dir=args.output)