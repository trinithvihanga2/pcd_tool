"""
Pipeline Runner — Process multiple OBJ models through complete workflow
=========================================================================

For each OBJ file in the source directory, sequentially runs:
  1. main.py       — Generate partial point clouds and depth maps
  2. generate_ground_truth.py  — Create ground truth PCD
  3. evaluate_coverage.py      — Evaluate coverage metrics

Usage:
    python run_pipeline.py --data_source_directory normalized_object/
    python run_pipeline.py --data_source_directory normalized_object/ --output ./results
    python run_pipeline.py --data_source_directory normalized_object/ --trials 10 --seed 123
"""

import argparse
import os
import sys
import subprocess
import time
from pathlib import Path


def run_command(cmd, description):
    """
    Execute a shell command and return success status.
    
    Args:
        cmd: Command string or list to execute
        description: Description of what's being done
    
    Returns:
        bool: True if successful, False otherwise
    """
    print(f"  -> {description}...", end="  ", flush=True)
    start = time.perf_counter()
    try:
        result = subprocess.run(
            cmd,
            shell=True,
            capture_output=True,
            text=True,
            timeout=300
        )
        duration = time.perf_counter() - start
        if result.returncode == 0:
            print(f"[OK] ({duration:.2f}s)")
            return True
        else:
            print("[FAIL]")
            print(f"    [ERROR] {result.stderr}")
            return False
    except subprocess.TimeoutExpired:
        print("[FAIL] (TIMEOUT)")
        return False
    except Exception as e:
        print(f"[FAIL] ({e})")
        return False


def process_model(obj_path, obj_name, output_dir, n_views=33, n_trials=5, seed=42):
    """
    Process a single OBJ model through the complete pipeline.
    Continues processing all steps even if some fail.
    
    Args:
        obj_path: Full path to .obj file
        obj_name: Base name without extension
        output_dir: Output directory root
        n_views: Number of viewpoints (IGNORED IN CONTINUOUS ENV)
        n_trials: Number of coverage trials (IGNORED IN CONTINUOUS ENV)
        seed: Random seed
    """
    import shutil
    
    print(f"\n{'='*70}")
    print(f"  Processing: {obj_name}")
    print(f"  OBJ file:   {obj_path}")
    print(f"{'='*70}")
    
    steps_completed = 0
    steps_total = 2
    
    model_dir = os.path.join(output_dir, obj_name)
    os.makedirs(model_dir, exist_ok=True)
    dest_obj_path = os.path.join(model_dir, "model.obj")
    
    # Step 1: Copy OBJ file
    print("  -> Copying OBJ file to output...", end="  ", flush=True)
    start = time.perf_counter()
    try:
        shutil.copy2(obj_path, dest_obj_path)
        duration = time.perf_counter() - start
        print(f"[OK] ({duration:.2f}s)")
        steps_completed += 1
        step1_ok = True
    except Exception as e:
        print(f"[FAIL] ({e})")
        step1_ok = False
        print("  [WARN] Step 1 failed, continuing to next steps...")
    
    # Step 2: Generate ground truth PCD
    if step1_ok:
        cmd2 = f"python generate_ground_truth.py --obj {dest_obj_path} --output {output_dir}"
        step2_ok = run_command(cmd2, "Generate ground truth PCD")
        if step2_ok:
            steps_completed += 1
        else:
            print("  [WARN] Step 2 failed, continuing to next steps...")
    
    # Report results
    if steps_completed == steps_total:
        print(f"\n  [OK] All {steps_total} steps completed successfully for {obj_name}\n")
    elif steps_completed > 0:
        print(f"\n  [WARN] Completed {steps_completed}/{steps_total} steps for {obj_name}\n")
    else:
        print(f"\n  [FAIL] All steps failed for {obj_name}\n")


def main():
    parser = argparse.ArgumentParser(
        description="Process multiple OBJ models through complete pipeline"
    )
    parser.add_argument(
        '--data_source_directory',
        type=str,
        required=True,
        help="Directory containing .obj files (e.g., normalized_object/)"
    )
    parser.add_argument(
        '--output',
        type=str,
        default="./output",
        help="Output directory root (default: ./output)"
    )
    parser.add_argument(
        '--n_views',
        type=int,
        default=33,
        help="Number of viewpoints per model (default: 33)"
    )
    parser.add_argument(
        '--trials',
        type=int,
        default=5,
        help="Number of coverage evaluation trials (default: 5)"
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42)"
    )
    args = parser.parse_args()
    
    # Validate input directory
    if not os.path.isdir(args.data_source_directory):
        print(f"[ERROR] Directory not found: {args.data_source_directory}")
        sys.exit(1)
    
    # Find all .obj files
    data_dir = Path(args.data_source_directory)
    obj_files = sorted(list(data_dir.glob("*.obj")))
    
    if not obj_files:
        print(f"[WARNING] No .obj files found in {args.data_source_directory}")
        sys.exit(0)
    
    # Create output directory
    os.makedirs(args.output, exist_ok=True)
    
    # Summary
    print(f"\n{'='*70}")
    print("  PIPELINE RUNNER — Multiple Model Processing")
    print(f"{'='*70}")
    print(f"  Source directory: {args.data_source_directory}")
    print(f"  Output directory: {args.output}")
    print(f"  Models to process: {len(obj_files)}")
    print(f"  Viewpoints per model: {args.n_views}")
    print(f"  Coverage trials: {args.trials}")
    print(f"  Random seed: {args.seed}")
    print(f"{'='*70}\n")
    
    results = []
    for i, obj_file in enumerate(obj_files, 1):
        obj_path = str(obj_file)
        obj_name = obj_file.stem  # Filename without extension
        
        print(f"[{i}/{len(obj_files)}] Processing {obj_name}...")
        
        process_model(
            obj_path=obj_path,
            obj_name=obj_name,
            output_dir=args.output,
            n_views=args.n_views,
            n_trials=args.trials,
            seed=args.seed
        )
        results.append(obj_name)
    
    print(f"\n{'='*70}")
    print("  [OK] Pipeline processing complete!")
    print(f"  Processed {len(results)}/{len(obj_files)} models")
    print(f"  Results saved to: {args.output}")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    main()
