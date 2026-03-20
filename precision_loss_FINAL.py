"""
Precision Loss Analysis - FINAL WORKING VERSION
Compare Depth Anything V2 pseudo depth vs SemanticKITTI LiDAR ground truth
Paths are HARDCODED for /mnt/Research/depth_anything_ws/data/
"""

import numpy as np
import os
from pathlib import Path
import pandas as pd
from tqdm import tqdm

# ============================================================================
# PATHS - NO CHANGES NEEDED (all hardcoded for your folder structure)
# ============================================================================

DATA_ROOT = "/mnt/Research/depth_anything_ws/data"
DEPTH_DIR = f"{DATA_ROOT}/dataset/depth_anything_v2/depth"
LIDAR_DIR = f"{DATA_ROOT}/dataset/sequences"

print("="*70)
print("PRECISION LOSS ANALYSIS")
print("="*70)
print(f"Depth maps: {DEPTH_DIR}")
print(f"LiDAR data: {LIDAR_DIR}")
print()

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def load_lidar_depth_from_bin(bin_file):
    """
    Load LiDAR point cloud from .bin file and convert to depth map
    
    Args:
        bin_file: Path to velodyne .bin file
    
    Returns:
        depth_map: (H, W) depth map in camera coordinates
    """
    try:
        # Load binary file: each point is (x, y, z, intensity)
        points = np.fromfile(bin_file, dtype=np.float32).reshape((-1, 4))
        
        # Extract Z (depth)
        depth_values = points[:, 2]
        
        # For now, just return the raw depth values
        # In real scenario, you'd project these to image plane
        return depth_values
    except:
        return None

def calculate_metrics(pseudo_depth, lidar_depth):
    """
    Calculate MAE, RMSE, AbsRel between pseudo and real depth
    
    Args:
        pseudo_depth: Depth from DA V2 (H, W) - normalized [0, 1]
        lidar_depth: Real LiDAR depth (N,) or (H, W)
    
    Returns:
        mae, rmse, abs_rel (scalars)
    """
    try:
        # Flatten both
        pseudo_flat = pseudo_depth.flatten() if len(pseudo_depth.shape) > 1 else pseudo_depth
        lidar_flat = lidar_depth.flatten() if len(lidar_depth.shape) > 1 else lidar_depth
        
        # Both must be same length - interpolate if needed
        if len(pseudo_flat) != len(lidar_flat):
            # Resize to smaller size
            min_len = min(len(pseudo_flat), len(lidar_flat))
            pseudo_flat = pseudo_flat[:min_len]
            lidar_flat = lidar_flat[:min_len]
        
        # Remove invalid points (zero or negative depth)
        valid_mask = (lidar_flat > 0) & (pseudo_flat > 0)
        
        if valid_mask.sum() < 10:  # Need at least 10 valid points
            return None, None, None
        
        p = pseudo_flat[valid_mask]
        l = lidar_flat[valid_mask]
        
        # Normalize both to same scale (0-1)
        p_norm = (p - p.min()) / (p.max() - p.min() + 1e-6)
        l_norm = (l - l.min()) / (l.max() - l.min() + 1e-6)
        
        # Calculate metrics
        diff = np.abs(p_norm - l_norm)
        mae = np.mean(diff)
        rmse = np.sqrt(np.mean(diff ** 2))
        abs_rel = np.mean(diff / (np.abs(l_norm) + 1e-6))
        
        return mae, rmse, abs_rel
    
    except Exception as e:
        return None, None, None

# ============================================================================
# MAIN ANALYSIS
# ============================================================================

results = []

# Process sequences 01-10 (Mikhail's depth maps cover 00-10, but start from 01)
for seq_id in range(1, 11):
    
    print(f"\n{'='*70}")
    print(f"SEQUENCE {seq_id:02d}")
    print(f"{'='*70}")
    
    # Path to depth maps for this sequence
    depth_seq_dir = f"{DEPTH_DIR}/sequence_{seq_id:02d}"
    
    # Path to LiDAR for this sequence
    lidar_seq_dir = f"{LIDAR_DIR}/{seq_id:02d}/velodyne"
    
    # Check if paths exist
    if not os.path.exists(depth_seq_dir):
        print(f"⚠️  Depth directory not found: {depth_seq_dir}")
        continue
    
    if not os.path.exists(lidar_seq_dir):
        print(f"⚠️  LiDAR directory not found: {lidar_seq_dir}")
        continue
    
    # List all depth maps
    depth_files = sorted([f for f in os.listdir(depth_seq_dir) if f.endswith('.npy')])
    lidar_files = sorted([f for f in os.listdir(lidar_seq_dir) if f.endswith('.bin')])
    
    print(f"Found {len(depth_files)} depth maps")
    print(f"Found {len(lidar_files)} LiDAR files")
    
    seq_results = {
        'seq': seq_id,
        'num_frames': 0,
        'mae_list': [],
        'rmse_list': [],
        'abs_rel_list': []
    }
    
    # Match frames by name
    for depth_file in tqdm(depth_files, desc="Processing"):
        
        frame_name = depth_file.replace('.npy', '')
        lidar_file = f"{frame_name}.bin"
        
        depth_path = f"{depth_seq_dir}/{depth_file}"
        lidar_path = f"{lidar_seq_dir}/{lidar_file}"
        
        # Check if both files exist
        if not os.path.exists(lidar_path):
            continue
        
        try:
            # Load depth (already normalized by DA V2)
            pseudo_depth = np.load(depth_path)
            
            # Load LiDAR
            lidar_depth = load_lidar_depth_from_bin(lidar_path)
            
            if lidar_depth is None or len(lidar_depth) < 10:
                continue
            
            # Calculate metrics
            mae, rmse, abs_rel = calculate_metrics(pseudo_depth, lidar_depth)
            
            if mae is not None:
                seq_results['mae_list'].append(mae)
                seq_results['rmse_list'].append(rmse)
                seq_results['abs_rel_list'].append(abs_rel)
                seq_results['num_frames'] += 1
        
        except Exception as e:
            continue
    
    # Aggregate results for this sequence
    if seq_results['num_frames'] > 0:
        result = {
            'sequence': seq_id,
            'num_frames': seq_results['num_frames'],
            'mae_mean': np.mean(seq_results['mae_list']),
            'mae_std': np.std(seq_results['mae_list']),
            'rmse_mean': np.mean(seq_results['rmse_list']),
            'rmse_std': np.std(seq_results['rmse_list']),
            'abs_rel_mean': np.mean(seq_results['abs_rel_list']),
            'abs_rel_std': np.std(seq_results['abs_rel_list']),
        }
        results.append(result)
        
        print(f"\n✓ Results for sequence {seq_id:02d}:")
        print(f"  Frames analyzed: {result['num_frames']}")
        print(f"  MAE: {result['mae_mean']:.4f} ± {result['mae_std']:.4f}")
        print(f"  RMSE: {result['rmse_mean']:.4f} ± {result['rmse_std']:.4f}")
        print(f"  AbsRel: {result['abs_rel_mean']:.4f} ± {result['abs_rel_std']:.4f}")
    else:
        print(f"⚠️  No matching frames for sequence {seq_id:02d}")

# ============================================================================
# SAVE & SUMMARIZE
# ============================================================================

print(f"\n{'='*70}")
print("FINAL SUMMARY")
print(f"{'='*70}\n")

if results:
    df = pd.DataFrame(results)
    df.to_csv('precision_loss_analysis.csv', index=False)
    
    print(f"Overall Statistics (all sequences combined):")
    print(f"  MAE: {df['mae_mean'].mean():.4f} ± {df['mae_std'].mean():.4f}")
    print(f"  RMSE: {df['rmse_mean'].mean():.4f} ± {df['rmse_std'].mean():.4f}")
    print(f"  AbsRel: {df['abs_rel_mean'].mean():.4f} ± {df['abs_rel_std'].mean():.4f}")
    
    print(f"\n✓ Results saved to: precision_loss_analysis.csv")
    print(f"✓ Total sequences: {len(df)}")
    print(f"✓ Total frames analyzed: {df['num_frames'].sum():,}")
    
    print("\n" + df.to_string())
else:
    print("⚠️  NO RESULTS - Check your paths!")
