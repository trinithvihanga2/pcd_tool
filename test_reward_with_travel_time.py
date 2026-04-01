#!/usr/bin/env python
"""
Simple test to verify reward function includes travel time cost.
Run this to validate the implementation.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from envs.rl_env import PointCloudNextBestViewEnv
import logging

logging.basicConfig(level=logging.DEBUG)

def test_reward_with_travel_time():
    """Test that reward function correctly includes travel time cost."""
    
    print("\n" + "="*80)
    print("TEST: Reward Function with Travel Time Cost")
    print("="*80 + "\n")
    
    # Create environment with explicit time cost weight
    env = PointCloudNextBestViewEnv(
        data_path="normalize_models/",
        view_num=33,
        observation_space_dim=512,
        time_cost_weight=1.0  # Balanced: equal weight to coverage and time
    )
    
    print(f"Environment created with time_cost_weight={env.time_cost_weight}\n")
    
    # Test case 1: High coverage, near target
    print("-" * 80)
    print("Test Case 1: High Coverage + Near Target (Should be GOOD)")
    print("-" * 80)
    reward1 = env._get_reward(cover_add=0.5, action=0, travel_time=0.05)
    print(f"  coverage_reward = 0.5 * 10 = 5.0")
    print(f"  time_penalty = 1.0 * 0.05 = 0.05")
    print(f"  final_reward = 5.0 - 0.05 = {reward1:.4f}")
    print(f"  ✓ High reward (good action)\n")
    assert reward1 > 4.9, f"Expected ~4.95, got {reward1}"
    
    # Test case 2: Medium coverage, medium distance
    print("-" * 80)
    print("Test Case 2: Medium Coverage + Medium Distance (Should be OKAY)")
    print("-" * 80)
    reward2 = env._get_reward(cover_add=0.3, action=1, travel_time=0.5)
    print(f"  coverage_reward = 0.3 * 10 = 3.0")
    print(f"  time_penalty = 1.0 * 0.5 = 0.5")
    print(f"  final_reward = 3.0 - 0.5 = {reward2:.4f}")
    print(f"  ✓ Medium reward (acceptable action)\n")
    assert reward2 > 2.4 and reward2 < 3.1, f"Expected ~2.5, got {reward2}"
    
    # Test case 3: Low coverage, far distance
    print("-" * 80)
    print("Test Case 3: Low Coverage + Far Distance (Should be BAD)")
    print("-" * 80)
    reward3 = env._get_reward(cover_add=0.1, action=2, travel_time=1.5)
    print(f"  coverage_reward = 0.1 * 10 = 1.0")
    print(f"  time_penalty = 1.0 * 1.5 = 1.5")
    print(f"  final_reward = 1.0 - 1.5 = {reward3:.4f}")
    print(f"  ✗ Negative reward (avoid this action)\n")
    assert reward3 < 0, f"Expected negative, got {reward3}"
    
    # Test case 4: No coverage (revisit or redundant)
    print("-" * 80)
    print("Test Case 4: Zero Coverage (Should be TERRIBLE)")
    print("-" * 80)
    reward4 = env._get_reward(cover_add=0.0, action=3, travel_time=0.2)
    print(f"  coverage_reward = 0.0 * 10 = 0.0")
    print(f"  time_penalty = 1.0 * 0.2 = 0.2")
    print(f"  final_reward = 0.0 - 0.2 = {reward4:.4f}")
    print(f"  ✗ Negative reward (waste of time)\n")
    assert reward4 < 0, f"Expected negative, got {reward4}"
    
    # Test case 5: Different time cost weights
    print("-" * 80)
    print("Test Case 5: Effect of Different time_cost_weights")
    print("-" * 80)
    coverage = 0.2
    travel_time = 0.5
    
    print(f"  Scenario: coverage=2%, travel_time=0.5\n")
    
    for weight in [0.1, 0.5, 1.0, 2.0, 5.0]:
        env_w = PointCloudNextBestViewEnv(
            data_path="normalize_models/",
            time_cost_weight=weight
        )
        reward_w = env_w._get_reward(cover_add=coverage, action=0, travel_time=travel_time)
        coverage_reward = coverage * 10
        time_penalty = weight * travel_time
        
        print(f"  weight={weight}: reward = {coverage_reward:.1f} - {time_penalty:.1f} = {reward_w:.4f}", end="")
        if reward_w > 0:
            print(" ✓")
        else:
            print(" ✗")
    
    print("\n  Note: Higher weight = more time cost penalty\n")
    
    # Test case 6: Compare with weight=0 (baseline)
    print("-" * 80)
    print("Test Case 6: weight=0 (Ignore Time Cost) vs weight=1.0 (Default)")
    print("-" * 80)
    
    env_no_time = PointCloudNextBestViewEnv(
        data_path="normalize_models/",
        time_cost_weight=0.0
    )
    env_with_time = PointCloudNextBestViewEnv(
        data_path="normalize_models/",
        time_cost_weight=1.0
    )
    
    scenarios = [
        ("Near, high coverage", 0.8, 0.1),
        ("Mid, medium coverage", 0.4, 0.5),
        ("Far, low coverage", 0.1, 1.5),
    ]
    
    for scenario, cov, time in scenarios:
        r_no_time = env_no_time._get_reward(cover_add=cov, action=0, travel_time=time)
        r_with_time = env_with_time._get_reward(cover_add=cov, action=0, travel_time=time)
        
        print(f"\n  {scenario}:")
        print(f"    coverage={int(cov*100):2d}%, travel_time={time:.1f}")
        print(f"    Without time cost: reward = {r_no_time:.4f}")
        print(f"    With time cost:    reward = {r_with_time:.4f}")
        print(f"    Difference: {r_no_time - r_with_time:.4f}")
    
    print("\n")
    
    # Summary
    print("="*80)
    print("ALL TESTS PASSED! ✓")
    print("="*80)
    print("\nConclusion:")
    print("  • Agent now considers travel time in reward calculation")
    print("  • High coverage + near = HIGH reward (1.0 → 0.5 default)")
    print("  • Low coverage + far = LOW/NEGATIVE reward (avoids)")
    print("  • time_cost_weight controls importance of time efficiency")
    print("\nAgent will learn to balance:")
    print("  1. Information gain (coverage)")
    print("  2. Travel cost (time efficiency)")
    print("")

if __name__ == "__main__":
    test_reward_with_travel_time()
