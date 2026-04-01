"""
Unit tests for travel_time module.
"""

import pytest
import numpy as np
import sys
import os

# Add parent directories to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from envs.state_transition.travel_time import (
    TargetOrbitConfig,
    OrbitalConfig,
    angular_distance,
    get_travel_time,
    advance_time,
    compute_all_travel_times,
)


class TestAngularDistance:
    """Test angular distance calculation on unit sphere."""

    def test_same_point(self):
        """Angular distance to same point should be 0."""
        p = np.array([1.0, 0.0, 0.0])
        dist = angular_distance(p, p)
        assert np.isclose(dist, 0.0)

    def test_opposite_points(self):
        """Angular distance to opposite point should be π."""
        p1 = np.array([1.0, 0.0, 0.0])
        p2 = np.array([-1.0, 0.0, 0.0])
        dist = angular_distance(p1, p2)
        assert np.isclose(dist, np.pi)

    def test_orthogonal_points(self):
        """Angular distance between orthogonal points should be π/2."""
        p1 = np.array([1.0, 0.0, 0.0])
        p2 = np.array([0.0, 1.0, 0.0])
        dist = angular_distance(p1, p2)
        assert np.isclose(dist, np.pi / 2)

    def test_normalized_points(self):
        """Distance should be same for unnormalized but proportional points."""
        p1 = np.array([2.0, 0.0, 0.0])
        p2 = np.array([0.0, 3.0, 0.0])
        dist1 = angular_distance(p1, p2)

        p1_norm = p1 / np.linalg.norm(p1)
        p2_norm = p2 / np.linalg.norm(p2)
        dist2 = angular_distance(p1_norm, p2_norm)

        assert np.isclose(dist1, dist2)

    def test_commutative(self):
        """Distance should be commutative."""
        p1 = np.array([1.0, 0.0, 0.0])
        p2 = np.array([0.0, 0.7071, 0.7071])
        dist12 = angular_distance(p1, p2)
        dist21 = angular_distance(p2, p1)
        assert np.isclose(dist12, dist21)


class TestOrbitalConfig:
    """Test target orbit configuration calculations."""

    def test_default_config(self):
        """Test default target orbit configuration."""
        config = TargetOrbitConfig()
        assert config.orbit_radius == 1.0
        assert config.num_orbits == 2.0
        assert config.angular_velocity > 0

    def test_orbital_period_calculation(self):
        """Verify orbital period calculation."""
        config = TargetOrbitConfig()
        # P = 2π / n = 2π / sqrt(μ/r³) = 2π * sqrt(r³/μ)
        r = config.orbit_radius
        mu = config.grav_param
        expected_period = 2 * np.pi * np.sqrt((r**3) / mu)
        assert np.isclose(config.orbital_period, expected_period)

    def test_total_time_calculation(self):
        """Verify total mission time calculation."""
        config = TargetOrbitConfig(num_orbits=2.0)
        expected_total = 2.0 * config.orbital_period
        assert np.isclose(config.total_time, expected_total)

    def test_angular_velocity_calculation(self):
        """Verify angular velocity calculation."""
        config = TargetOrbitConfig()
        expected_omega = 2 * np.pi / config.total_time
        assert np.isclose(config.angular_velocity, expected_omega)

    def test_custom_orbit_radius(self):
        """Test with different orbit radius."""
        config_r1 = TargetOrbitConfig(orbit_radius=1.0)
        config_r2 = TargetOrbitConfig(orbit_radius=2.0)
        # Higher orbit radius => longer period => slower angular velocity
        assert config_r2.orbital_period > config_r1.orbital_period
        assert config_r2.angular_velocity < config_r1.angular_velocity


class TestGetTravelTime:
    """Test travel time calculation."""

    def test_same_point_zero_time(self):
        """Travel time from point to itself should be 0."""
        config = TargetOrbitConfig()
        p = np.array([1.0, 0.0, 0.0])
        travel_time = get_travel_time(p, p, config)
        assert np.isclose(travel_time, 0.0)

    def test_orthogonal_points_half_orbit(self):
        """Travel time between orthogonal points should be half orbital period."""
        config = TargetOrbitConfig(num_orbits=2.0)
        p1 = np.array([1.0, 0.0, 0.0])
        p2 = np.array([0.0, 1.0, 0.0])
        travel_time = get_travel_time(p1, p2, config)
        # angle = π/2, omega = 2π/T_total
        # t = (π/2) / (2π/T_total) = T_total/4 = orbital_period/2
        expected_time = config.total_time / 4.0
        assert np.isclose(travel_time, expected_time)

    def test_opposite_points_full_orbit(self):
        """Travel time to opposite point should be full mission time."""
        config = TargetOrbitConfig(num_orbits=2.0)
        p1 = np.array([1.0, 0.0, 0.0])
        p2 = np.array([-1.0, 0.0, 0.0])
        travel_time = get_travel_time(p1, p2, config)
        # angle = π, omega = 2π/T_total
        # t = π / (2π/T_total) = T_total/2
        expected_time = config.total_time / 2.0
        assert np.isclose(travel_time, expected_time)

    def test_invalid_shape_current(self):
        """Should raise error for invalid shape of current point."""
        config = TargetOrbitConfig()
        with pytest.raises(ValueError):
            get_travel_time(np.array([1.0, 0.0]), np.array([0.0, 1.0, 0.0]), config)

    def test_invalid_shape_target(self):
        """Should raise error for invalid shape of target point."""
        config = TargetOrbitConfig()
        with pytest.raises(ValueError):
            get_travel_time(np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0]), config)

    def test_unnormalized_points(self):
        """Should handle unnormalized points (with warning)."""
        config = TargetOrbitConfig()
        p1 = np.array([2.0, 0.0, 0.0])  # norm = 2
        p2 = np.array([0.0, 1.5, 0.0])  # norm = 1.5
        travel_time = get_travel_time(p1, p2, config)
        assert travel_time >= 0

    def test_real_viewpoints(self):
        """Test with actual viewpoints from file."""
        # Load sample viewpoints
        viewpoints_path = "output/acrimsat_final/viewpoints_33.txt"
        if os.path.exists(viewpoints_path):
            viewpoints = np.loadtxt(viewpoints_path)
            config = TargetOrbitConfig()

            # Travel time between first two viewpoints
            t01 = get_travel_time(viewpoints[0], viewpoints[1], config)
            assert t01 >= 0

            # Travel time should be symmetric
            t10 = get_travel_time(viewpoints[1], viewpoints[0], config)
            assert np.isclose(t01, t10)


class TestAdvanceTime:
    """Test time advancement function."""

    def test_zero_travel_time(self):
        """Advancing by zero should not change time."""
        new_time = advance_time(100.0, 0.0, total_mission_time=1000.0)
        assert np.isclose(new_time, 100.0)

    def test_simple_addition(self):
        """Time should advance by travel_time."""
        current = 50.0
        travel = 30.0
        new_time = advance_time(current, travel)
        assert np.isclose(new_time, 80.0)

    def test_clamp_to_mission_time(self):
        """Time exceeding mission_time should be clamped."""
        current = 900.0
        travel = 200.0
        total_time = 1000.0
        new_time = advance_time(current, travel, total_mission_time=total_time)
        assert np.isclose(new_time, total_time)

    def test_wrap_around(self):
        """Time should wrap around if wrap_around=True."""
        current = 900.0
        travel = 200.0
        total_time = 1000.0
        new_time = advance_time(
            current, travel, total_mission_time=total_time, wrap_around=True
        )
        assert np.isclose(new_time, 100.0)  # (900 + 200) % 1000

    def test_negative_current_time_error(self):
        """Should raise error for negative current_time."""
        with pytest.raises(ValueError):
            advance_time(-10.0, 5.0)

    def test_negative_travel_time_error(self):
        """Should raise error for negative travel_time."""
        with pytest.raises(ValueError):
            advance_time(10.0, -5.0)

    def test_no_mission_time_constraint(self):
        """Without mission_time constraint, time can advance freely."""
        current = 500.0
        travel = 1000.0
        new_time = advance_time(current, travel, total_mission_time=None)
        assert np.isclose(new_time, 1500.0)


class TestComputeAllTravelTimes:
    """Test batch travel time computation."""

    def test_matrix_shape(self):
        """Output should be n_views x n_views."""
        viewpoints = np.array(
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        )
        config = TargetOrbitConfig()
        travel_times = compute_all_travel_times(viewpoints, config)
        assert travel_times.shape == (3, 3)

    def test_diagonal_zero(self):
        """Diagonal should be zero (same point)."""
        viewpoints = np.array(
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        )
        config = TargetOrbitConfig()
        travel_times = compute_all_travel_times(viewpoints, config)
        for i in range(3):
            assert np.isclose(travel_times[i, i], 0.0)

    def test_symmetric(self):
        """Travel time should be symmetric."""
        viewpoints = np.array(
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        )
        config = TargetOrbitConfig()
        travel_times = compute_all_travel_times(viewpoints, config)
        for i in range(3):
            for j in range(3):
                assert np.isclose(travel_times[i, j], travel_times[j, i])

    def test_all_positive(self):
        """All travel times should be >= 0."""
        viewpoints = np.array(
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        )
        config = TargetOrbitConfig()
        travel_times = compute_all_travel_times(viewpoints, config)
        assert np.all(travel_times >= 0)


class TestIntegration:
    """Integration tests for complete workflow."""

    def test_episode_timeline(self):
        """Test an episode's time progression."""
        config = TargetOrbitConfig(num_orbits=2.0)
        viewpoints = np.array(
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        )

        # Start episode
        current_time = 0.0
        current_view = 0

        # Simulate transitions
        transitions = [
            (0, 1, 0),  # From view 0 to view 1
            (1, 2, 1),  # From view 1 to view 2
            (2, 0, 2),  # From view 2 to view 0
        ]

        for from_view, to_view, expected_from_view in transitions:
            assert from_view == expected_from_view

            # Calculate travel time
            travel_time = get_travel_time(
                viewpoints[from_view], viewpoints[to_view], config
            )

            # Advance time
            new_time = advance_time(
                current_time, travel_time, total_mission_time=config.total_time
            )

            assert new_time <= config.total_time
            assert new_time >= current_time

            current_time = new_time
            current_view = to_view


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
