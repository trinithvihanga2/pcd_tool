"""
evaluate_coverage.py
====================
Randomly selects 10 partial point clouds from a model's output folder,
merges them into a single reconstruction, and computes surface coverage
against the ground truth model.pcd.

Coverage formula (from RL-NBV paper, Eq. 4):
    Coverage(P_new, P_m) = N_new / N_m
    where N_new = number of points in P_m whose nearest neighbour
                  in the merged cloud is within `threshold` distance.

Usage:
    python evaluate_coverage.py --model ./output/mymodel
    python evaluate_coverage.py --model ./output/mymodel --threshold 0.01 --trials 5
"""

import argparse
import os
import random
import sys

import numpy as np
import open3d as o3d


# ---------------------------------------------------------------------------
# Coverage metric (paper Eq. 4)
# ---------------------------------------------------------------------------

def compute_coverage(merged_pcd: o3d.geometry.PointCloud,
                     gt_pcd: o3d.geometry.PointCloud,
                     threshold: float = 0.01) -> float:
    """
    Compute surface coverage of merged reconstruction against ground truth.

    For every point in the ground truth P_m, check whether its nearest
    neighbour in the merged cloud is within `threshold`. The ratio of
    matched ground-truth points to total ground-truth points is the coverage.

    Args:
        merged_pcd : merged partial point cloud  (P_new)
        gt_pcd     : ground truth point cloud    (P_m)
        threshold  : distance threshold in model units (default 0.01)

    Returns:
        coverage in [0, 1]
    """
    if len(merged_pcd.points) == 0:
        return 0.0

    gt_pts     = np.asarray(gt_pcd.points)     # (N_m, 3)
    merged_pts = np.asarray(merged_pcd.points)  # (N_new, 3)

    # Build KD-tree on the merged cloud, query from ground-truth points
    merged_tree = o3d.geometry.KDTreeFlann(merged_pcd)

    n_matched = 0
    for pt in gt_pts:
        _, _, dist2 = merged_tree.search_knn_vector_3d(pt, 1)
        if dist2[0] ** 0.5 <= threshold:          # dist2 is squared distance
            n_matched += 1

    return n_matched / len(gt_pts)


# ---------------------------------------------------------------------------
# Main evaluation
# ---------------------------------------------------------------------------

def evaluate(model_dir: str,
             n_views: int = 10,
             threshold: float = 0.01,
             trials: int = 1,
             seed: int | None = None):

    # ---- locate ground truth --------------------------------------------------
    gt_path = os.path.join(model_dir, "model.pcd")
    if not os.path.exists(gt_path):
        print(f"[ERROR] Ground truth not found: {gt_path}")
        sys.exit(1)

    print(f"\n{'='*60}")
    print(f"  Model dir  : {model_dir}")
    print(f"  Ground truth: {gt_path}")
    print(f"  Views/trial : {n_views}")
    print(f"  Threshold   : {threshold}")
    print(f"  Trials      : {trials}")
    if seed is not None:
        print(f"  Seed        : {seed}")
    print(f"{'='*60}\n")

    # ---- collect all partial .pcd files (numbered 0.pcd, 1.pcd, …) -----------
    all_pcds = sorted(
        [f for f in os.listdir(model_dir)
         if f.endswith(".pcd") and f != "model.pcd"
         and os.path.splitext(f)[0].isdigit()],
        key=lambda f: int(os.path.splitext(f)[0])
    )

    if len(all_pcds) < n_views:
        print(f"[ERROR] Only {len(all_pcds)} partial PCDs found, "
              f"but {n_views} views requested.")
        sys.exit(1)

    print(f"  Available partial PCDs : {len(all_pcds)}")

    # ---- load ground truth once -----------------------------------------------
    print(f"  Loading ground truth … ", end="", flush=True)
    gt_pcd = o3d.io.read_point_cloud(gt_path)
    print(f"{len(gt_pcd.points)} points")

    # ---- run trials -----------------------------------------------------------
    rng = random.Random(seed)
    coverages = []

    for trial in range(trials):
        selected = rng.sample(all_pcds, n_views)
        print(f"\n  Trial {trial+1}/{trials}")
        print(f"    Selected views : {[os.path.splitext(f)[0] for f in selected]}")

        # Merge selected partial clouds
        merged = o3d.geometry.PointCloud()
        total_raw = 0
        for fname in selected:
            pcd = o3d.io.read_point_cloud(os.path.join(model_dir, fname))
            total_raw += len(pcd.points)
            merged += pcd

        print(f"    Raw merged pts : {total_raw}")

        # Optional: voxel downsample to remove duplicates / speed up KD-tree
        merged_ds = merged.voxel_down_sample(voxel_size=threshold / 2)
        print(f"    After downsample: {len(merged_ds.points)} pts "
              f"(voxel={threshold/2:.4f})")
        o3d.io.write_point_cloud(os.path.join(model_dir, "merged.pcd"), merged_ds)

        cov = compute_coverage(merged_ds, gt_pcd, threshold=threshold)
        coverages.append(cov)
        print(f"    [OK] Surface coverage : {cov:.4f}  ({cov*100:.2f} %)")

    # ---- summary --------------------------------------------------------------
    print(f"\n{'='*60}")
    print(f"  SUMMARY  ({trials} trial{'s' if trials > 1 else ''},"
          f" {n_views} random views each)")
    print(f"{'='*60}")
    if trials > 1:
        arr = np.array(coverages)
        print(f"  Coverage — mean : {arr.mean():.4f}  ({arr.mean()*100:.2f} %)")
        print(f"             std  : {arr.std():.4f}")
        print(f"             min  : {arr.min():.4f}  ({arr.min()*100:.2f} %)")
        print(f"             max  : {arr.max():.4f}  ({arr.max()*100:.2f} %)")
        print(f"  All values : {[f'{c:.4f}' for c in coverages]}")
    else:
        print(f"  Coverage : {coverages[0]:.4f}  ({coverages[0]*100:.2f} %)")
    print(f"{'='*60}\n")

    return coverages


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Evaluate surface coverage of 10 random partial PCDs vs ground truth"
    )
    parser.add_argument(
        "--model", required=True,
        help="Path to model output folder (e.g. ./output/mymodel). "
             "Must contain model.pcd and numbered partial PCDs (0.pcd, 1.pcd, …)."
    )
    parser.add_argument(
        "--n_views", type=int, default=10,
        help="Number of random partial views to merge per trial (default: 10)"
    )
    parser.add_argument(
        "--threshold", type=float, default=0.01,
        help="Distance threshold for coverage (default: 0.01, in model units). "
             "Objects are normalised to radius 0.8, so 0.01 ≈ 1.25%% of the radius."
    )
    parser.add_argument(
        "--trials", type=int, default=1,
        help="Number of independent random trials (default: 1)"
    )
    parser.add_argument(
        "--seed", type=int, default=None,
        help="Random seed for reproducibility (default: None)"
    )
    args = parser.parse_args()

    if not os.path.isdir(args.model):
        print(f"[ERROR] Model directory not found: {args.model}")
        sys.exit(1)

    evaluate(
        model_dir=args.model,
        n_views=args.n_views,
        threshold=args.threshold,
        trials=args.trials,
        seed=args.seed,
    )