"""Unit and integration tests for layout parameter randomization ranges and deterministic sampling."""

from __future__ import annotations

import json
import pytest

from genevac.datasets.config import LayoutVariantSpec, PlannedRunSpec, PopulationVariantSpec
from genevac.datasets.runner import create_building_for_spec
from genevac.environment.generation import (
    BottleneckConfig,
    BottleneckGenerator,
    ChoiceRange,
    CorridorNetworkConfig,
    CorridorNetworkGenerator,
    FloatRange,
    IntRange,
    LayoutParameterSampler,
    MultiRoomConfig,
    MultiRoomGenerator,
    OpenHallConfig,
    OpenHallGenerator,
    ParameterRange,
)
from genevac.environment.serialization import building_to_dict


class TestParameterRangeValidation:
    """Tests for ParameterRange construction, validation, and serialization."""

    def test_invalid_range_bounds_rejected(self):
        """min_value > max_value must raise ValueError."""
        with pytest.raises(ValueError, match="cannot exceed max_value"):
            ParameterRange(min_value=25.0, max_value=15.0)

    def test_invalid_step_rejected(self):
        """step <= 0 must raise ValueError."""
        with pytest.raises(ValueError, match="step must be strictly positive"):
            ParameterRange(min_value=10.0, max_value=20.0, step=0.0)

        with pytest.raises(ValueError, match="step must be strictly positive"):
            ParameterRange(min_value=10.0, max_value=20.0, step=-1.5)

    def test_empty_choice_range_rejected(self):
        """ChoiceRange cannot be empty."""
        with pytest.raises(ValueError, match="choices cannot be empty"):
            ChoiceRange([])

    def test_range_serialization_dict(self):
        """ParameterRange and ChoiceRange serialize cleanly to dictionaries."""
        r = FloatRange(10.0, 20.0, step=2.5)
        d = r.to_dict()
        assert d["min"] == 10.0
        assert d["max"] == 20.0
        assert d["step"] == 2.5
        assert d["is_integer"] is False

        c = ChoiceRange(["flanking", "single_sided"])
        dc = c.to_dict()
        assert dc["type"] == "choices"
        assert dc["choices"] == ["flanking", "single_sided"]


class TestLayoutParameterSampler:
    """Tests for deterministic parameter sampling across layout families."""

    def test_scalar_parameters_pass_through_unaltered(self):
        """Pure scalar configurations are returned unchanged with empty range records."""
        params = {"room_width": 15.0, "room_height": 12.0, "num_rooms": 4}
        sampled, ranges = LayoutParameterSampler.sample("multi_room", params, seed=42)
        assert sampled == params
        assert ranges == {}

    def test_deterministic_seed_reproducibility(self):
        """Identical seed produces identical sampled parameters and identical building geometry."""
        range_params = {
            "room_width": FloatRange(12.0, 18.0),
            "room_height": FloatRange(10.0, 14.0),
            "num_rooms": IntRange(2, 6, step=2),
            "door_width": FloatRange(1.0, 1.6),
        }

        sampled_1, _ = LayoutParameterSampler.sample("multi_room", range_params, seed=12345)
        sampled_2, _ = LayoutParameterSampler.sample("multi_room", range_params, seed=12345)

        assert sampled_1 == sampled_2

        cfg_1 = MultiRoomConfig(building_id="mr_rep_1", **sampled_1)
        cfg_2 = MultiRoomConfig(building_id="mr_rep_2", **sampled_2)

        res_1 = MultiRoomGenerator().generate(cfg_1, seed=12345)
        res_2 = MultiRoomGenerator().generate(cfg_2, seed=12345)

        d1 = building_to_dict(res_1.building)
        d2 = building_to_dict(res_2.building)
        d1["id"] = "common"
        d2["id"] = "common"
        d1["metadata"].pop("generated_at", None)
        d2["metadata"].pop("generated_at", None)

        assert json.dumps(d1, sort_keys=True) == json.dumps(d2, sort_keys=True)

    def test_different_seeds_produce_variation(self):
        """Different seeds produce variation in sampled parameter values when ranges permit."""
        range_params = {
            "room_width": FloatRange(10.0, 30.0),
            "room_height": FloatRange(8.0, 20.0),
        }

        samples = set()
        for seed in [1, 2, 3, 4, 5, 6, 7, 8]:
            sampled, _ = LayoutParameterSampler.sample("multi_room", range_params, seed=seed)
            samples.add((sampled["room_width"], sampled["room_height"]))

        # Out of 8 different seeds, we should observe multiple distinct values
        assert len(samples) > 1

    def test_stepped_and_integer_ranges_enforce_discrete_values(self):
        """IntRange and stepped FloatRange strictly enforce discretization."""
        range_params = {
            "num_rooms": IntRange(2, 8, step=2),
            "room_width": FloatRange(10.0, 20.0, step=2.5),
        }

        for seed in range(20):
            sampled, _ = LayoutParameterSampler.sample("multi_room", range_params, seed=seed)
            assert sampled["num_rooms"] in [2, 4, 6, 8]
            assert isinstance(sampled["num_rooms"], int)
            assert sampled["room_width"] in [10.0, 12.5, 15.0, 17.5, 20.0]

    def test_joint_domain_constraints_enforced(self):
        """Sampler enforces geometric domain rules (even rooms in flanking, door clearance)."""
        # Flanking with range containing odd numbers must only resolve to even room counts
        range_params = {
            "arrangement": "flanking",
            "num_rooms": IntRange(2, 7),  # contains 3, 5, 7
            "room_width": FloatRange(12.0, 16.0),
            "door_width": FloatRange(1.0, 1.8),
        }

        for seed in range(15):
            sampled, _ = LayoutParameterSampler.sample("multi_room", range_params, seed=seed)
            assert sampled["num_rooms"] % 2 == 0
            assert sampled["door_width"] < sampled["room_width"] - 0.2

    def test_all_four_families_support_parameter_ranges(self):
        """Verify parameter range sampling works across Bottleneck, OpenHall, CorridorNetwork, and MultiRoom."""
        # 1. Bottleneck
        b_params = {
            "room_width": FloatRange(18.0, 25.0),
            "room_height": FloatRange(12.0, 16.0),
            "constriction_width": FloatRange(1.0, 2.5),
        }
        b_cfg = LayoutParameterSampler.sample_config("bottleneck", b_params, seed=101)
        b_res = BottleneckGenerator().generate(b_cfg, seed=101)
        assert b_res.success is True
        assert 18.0 <= b_cfg.room_width <= 25.0
        assert 1.0 <= b_cfg.constriction_width <= 2.5

        # 2. OpenHall
        o_params = {
            "width": FloatRange(35.0, 45.0),
            "height": FloatRange(25.0, 35.0),
            "pillar_rows": IntRange(1, 3),
            "pillar_cols": IntRange(2, 4),
        }
        o_cfg = LayoutParameterSampler.sample_config("open_hall", o_params, seed=202)
        o_res = OpenHallGenerator().generate(o_cfg, seed=202)
        assert o_res.success is True
        assert 35.0 <= o_cfg.width <= 45.0
        assert o_cfg.pillar_rows in [1, 2, 3]

        # 3. CorridorNetwork
        c_params = {
            "spine_length": FloatRange(25.0, 40.0),
            "junction_type": ChoiceRange(["STRAIGHT", "T_JUNCTION", "L_JUNCTION"]),
        }
        c_cfg = LayoutParameterSampler.sample_config("corridor_network", c_params, seed=303)
        c_res = CorridorNetworkGenerator().generate(c_cfg, seed=303)
        assert c_res.success is True
        assert 25.0 <= c_cfg.spine_length <= 40.0
        assert c_cfg.junction_type in ["STRAIGHT", "T_JUNCTION", "L_JUNCTION"]

        # 4. MultiRoom
        m_params = {
            "room_width": FloatRange(14.0, 18.0),
            "num_rooms": IntRange(2, 6, step=2),
        }
        m_cfg = LayoutParameterSampler.sample_config("multi_room", m_params, seed=404)
        m_res = MultiRoomGenerator().generate(m_cfg, seed=404)
        assert m_res.success is True
        assert 14.0 <= m_cfg.room_width <= 18.0
        assert m_cfg.num_rooms in [2, 4, 6]


class TestDatasetPipelineRandomizationIntegration:
    """Tests for integration of parameter ranges in Dataset generation pipelines."""

    def test_dataset_runner_samples_ranges_deterministically(self):
        """create_building_for_spec resolves ranges deterministically using spec.env_seed."""
        spec = PlannedRunSpec(
            run_id="run_rand_mr",
            full_spec_fingerprint="a" * 64,
            layout=LayoutVariantSpec(
                family="multi_room",
                variant_name="dynamic_flanking",
                parameters={
                    "room_width": FloatRange(12.0, 18.0),
                    "room_height": FloatRange(10.0, 14.0),
                    "num_rooms": IntRange(2, 6, step=2),
                },
            ),
            population=PopulationVariantSpec(count=4),
            env_seed=777,
            pop_seed=888,
        )

        bld_1 = create_building_for_spec(spec)
        bld_2 = create_building_for_spec(spec)

        assert bld_1.width == bld_2.width
        assert bld_1.height == bld_2.height
        assert len(bld_1.walkable_areas) == len(bld_2.walkable_areas)

        # Metadata discoverability: exact sampled values in parameters
        assert "room_width" in bld_1.metadata["parameters"]
        assert 12.0 <= bld_1.metadata["parameters"]["room_width"] <= 18.0
        assert "_configured_ranges" in bld_1.metadata
        assert "room_width" in bld_1.metadata["_configured_ranges"]
        assert bld_1.metadata["complexity_score"] > 0.0

    def test_plain_tuple_ranges_in_dataset_spec(self):
        """LayoutVariantSpec accepts plain 2-tuples as range specifications."""
        spec = PlannedRunSpec(
            run_id="run_tuple_mr",
            full_spec_fingerprint="b" * 64,
            layout=LayoutVariantSpec(
                family="multi_room",
                variant_name="tuple_flanking",
                parameters={
                    "room_width": (12.0, 16.0),
                    "room_height": (10.0, 12.0),
                },
            ),
            population=PopulationVariantSpec(count=4),
            env_seed=555,
            pop_seed=666,
        )

        bld = create_building_for_spec(spec)
        assert bld is not None
        assert 12.0 <= bld.metadata["parameters"]["room_width"] <= 16.0
        assert 10.0 <= bld.metadata["parameters"]["room_height"] <= 12.0
        bld.validate()

