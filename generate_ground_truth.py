import os
import sys
import argparse
import time
import open3d as o3d
import numpy as np

#generate_ground_truth.py

def convert_obj_to_pcd_open3d(model_obj_path, model_pcd_path):
    """Convert OBJ mesh to ground truth PCD using Open3D uniform sampling."""
    print(f"  Loading mesh: {model_obj_path}")
    mesh = o3d.io.read_triangle_mesh(model_obj_path)
    if not mesh.has_vertices():
        raise ValueError(f"Failed to load mesh: {model_obj_path}")
    
    mesh.compute_vertex_normals()
    
    print(f"  Sampling 16384 points uniformly...")
    pcd = mesh.sample_points_uniformly(number_of_points=16384)
    
    # Ensure output directory exists
    os.makedirs(os.path.dirname(model_pcd_path), exist_ok=True)
    
    print(f"  Saving PCD: {model_pcd_path}")
    o3d.io.write_point_cloud(model_pcd_path, pcd)
    print(f"  [OK] Ground truth PCD saved ({len(pcd.points)} points)")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description="Generate ground truth PCD from OBJ model"
    )
    parser.add_argument('--obj', type=str, required=True,
                        help="Path to .obj file")
    parser.add_argument('--output', type=str, default="./output",
                        help="Output directory (default: ./output)")
    args = parser.parse_args()
    
    # Validate input
    if not os.path.exists(args.obj):
        print(f"[ERROR] OBJ file not found: {args.obj}")
        sys.exit(1)
    
    # Extract model name from OBJ filename (without extension)
    obj_name = os.path.splitext(os.path.basename(args.obj))[0]
    
    # Build output path: output/<model_name>/model.pcd
    output_dir = os.path.join(args.output, obj_name)
    model_pcd_path = os.path.join(output_dir, "model.pcd")
    
    print(f"\n{'='*58}")
    print(f"  OBJ file     : {args.obj}")
    print(f"  Model name   : {obj_name}")
    print(f"  Output dir   : {output_dir}")
    print(f"  Output PCD   : {model_pcd_path}")
    print(f"  Points       : 16384 (uniform sampling)")
    print(f"{'='*58}\n")
    
    start = time.perf_counter()
    try:
        convert_obj_to_pcd_open3d(args.obj, model_pcd_path)
        duration = time.perf_counter() - start
        print(f"\n{'='*58}")
        print(f"  [OK] Ground truth generated successfully")
        print(f"  Time: {duration:.2f}s")
        print(f"{'='*58}\n")
    except Exception as e:
        print(f"\n[ERROR] Failed to generate ground truth: {e}")
        sys.exit(1)


