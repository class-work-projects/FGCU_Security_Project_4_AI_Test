"""
tests/test_research_task_3.py
Tests for the Research Task 3 Digital Twin module.
"""

import sys
import os
import math
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from research_task_3.digital_twin import (
    CardholderTwin,
    DigitalTwinLayer,
    make_decision,
    DECISION_APPROVED,
    DECISION_FLAGGED,
    DECISION_BLOCKED,
    _haversine_km,
)


# ---------------------------------------------------------------------------
# make_decision
# ---------------------------------------------------------------------------

class TestMakeDecision:
    def test_approved_below_threshold(self):
        assert make_decision(0.00) == DECISION_APPROVED
        assert make_decision(0.20) == DECISION_APPROVED
        assert make_decision(0.39) == DECISION_APPROVED

    def test_flagged_middle_range(self):
        assert make_decision(0.40) == DECISION_FLAGGED
        assert make_decision(0.57) == DECISION_FLAGGED
        assert make_decision(0.74) == DECISION_FLAGGED

    def test_blocked_at_or_above_threshold(self):
        assert make_decision(0.75) == DECISION_BLOCKED
        assert make_decision(0.90) == DECISION_BLOCKED
        assert make_decision(1.00) == DECISION_BLOCKED


# ---------------------------------------------------------------------------
# _haversine_km
# ---------------------------------------------------------------------------

class TestHaversine:
    def test_same_point_is_zero(self):
        assert _haversine_km(0, 0, 0, 0) == pytest.approx(0.0, abs=1e-6)

    def test_known_distance_ny_london(self):
        # New York (40.7128, -74.006) to London (51.5074, -0.1278) ≈ 5570 km
        d = _haversine_km(40.7128, -74.006, 51.5074, -0.1278)
        assert 5500 < d < 5650

    def test_symmetry(self):
        d1 = _haversine_km(26.64, -81.87, 40.71, -74.01)
        d2 = _haversine_km(40.71, -74.01, 26.64, -81.87)
        assert d1 == pytest.approx(d2, rel=1e-6)


# ---------------------------------------------------------------------------
# CardholderTwin
# ---------------------------------------------------------------------------

def _make_twin(
    cardholder_id="CH-TEST",
    avg_amount=100.0,
    std_amount=20.0,
    home_lat=26.64,
    home_lon=-81.87,
    typical_radius_km=50.0,
    typical_hours=None,
) -> CardholderTwin:
    return CardholderTwin(
        cardholder_id=cardholder_id,
        avg_amount=avg_amount,
        std_amount=std_amount,
        home_lat=home_lat,
        home_lon=home_lon,
        typical_radius_km=typical_radius_km,
        typical_hours=typical_hours if typical_hours is not None else list(range(8, 22)),
    )


class TestCardholderTwin:
    def test_score_in_range(self):
        twin = _make_twin()
        score = twin.score_transaction(100.0, 26.64, -81.87, 12)
        assert 0.0 <= score <= 1.0

    def test_normal_transaction_approved(self):
        twin = _make_twin()
        # typical amount, at home location, typical hour
        score = twin.score_transaction(100.0, 26.64, -81.87, 12)
        assert make_decision(score) == DECISION_APPROVED

    def test_overseas_transaction_blocked(self):
        twin = _make_twin(typical_radius_km=50.0)
        # Tokyo: ~12 000 km away from Fort Myers
        score = twin.score_transaction(100.0, 35.68, 139.69, 12)
        assert make_decision(score) in (DECISION_FLAGGED, DECISION_BLOCKED)

    def test_huge_amount_increases_risk(self):
        twin = _make_twin(avg_amount=100.0, std_amount=20.0)
        normal_score = twin.score_transaction(100.0, 26.64, -81.87, 12)
        large_score  = twin.score_transaction(5000.0, 26.64, -81.87, 12)
        assert large_score > normal_score

    def test_offhours_increases_risk(self):
        twin = _make_twin(typical_hours=list(range(8, 22)))
        day_score   = twin.score_transaction(100.0, 26.64, -81.87, 12)
        night_score = twin.score_transaction(100.0, 26.64, -81.87, 3)
        assert night_score > day_score

    def test_std_amount_floor(self):
        # std_amount of 0 should not cause division by zero
        twin = _make_twin(std_amount=0.0)
        score = twin.score_transaction(100.0, 26.64, -81.87, 12)
        assert 0.0 <= score <= 1.0

    def test_get_profile_keys(self):
        twin = _make_twin()
        profile = twin.get_profile()
        expected_keys = {
            "cardholder_id", "avg_amount", "std_amount",
            "home_lat", "home_lon", "typical_radius_km", "typical_hours",
        }
        assert expected_keys == set(profile.keys())

    def test_get_profile_values(self):
        twin = _make_twin(avg_amount=75.0)
        profile = twin.get_profile()
        assert profile["avg_amount"] == 75.0
        assert profile["cardholder_id"] == "CH-TEST"

    def test_simulate_what_if_returns_correct_keys(self):
        twin = _make_twin()
        scenario = {"amount": 100.0, "lat": 26.64, "lon": -81.87, "hour": 12,
                    "description": "Normal purchase"}
        result = twin.simulate_what_if(scenario)
        assert set(result.keys()) == {"description", "risk_score", "decision"}

    def test_simulate_what_if_does_not_mutate_twin(self):
        twin = _make_twin()
        before = twin.get_profile()
        twin.simulate_what_if({"amount": 9999.0, "lat": 0.0, "lon": 0.0, "hour": 3})
        assert twin.get_profile() == before

    def test_simulate_what_if_no_description_defaults(self):
        twin = _make_twin()
        result = twin.simulate_what_if({"amount": 50.0, "lat": 26.64, "lon": -81.87, "hour": 10})
        assert result["description"] == ""


# ---------------------------------------------------------------------------
# DigitalTwinLayer
# ---------------------------------------------------------------------------

class TestDigitalTwinLayer:
    def _layer_with_twins(self):
        layer = DigitalTwinLayer()
        layer.register_twin(_make_twin("CH-A"))
        layer.register_twin(_make_twin("CH-B", avg_amount=500.0, std_amount=100.0))
        return layer

    def test_register_and_retrieve(self):
        layer = DigitalTwinLayer()
        twin = _make_twin("CH-X")
        layer.register_twin(twin)
        assert "CH-X" in layer.twins

    def test_evaluate_transaction_returns_expected_keys(self):
        layer = self._layer_with_twins()
        result = layer.evaluate_transaction("CH-A", 100.0, 26.64, -81.87, 12)
        assert set(result.keys()) == {"cardholder_id", "amount", "risk_score", "decision"}

    def test_evaluate_transaction_decision_is_valid_string(self):
        layer = self._layer_with_twins()
        result = layer.evaluate_transaction("CH-A", 100.0, 26.64, -81.87, 12)
        assert result["decision"] in (DECISION_APPROVED, DECISION_FLAGGED, DECISION_BLOCKED)

    def test_evaluate_unknown_cardholder_raises(self):
        layer = self._layer_with_twins()
        with pytest.raises(KeyError):
            layer.evaluate_transaction("UNKNOWN", 100.0, 0.0, 0.0, 12)

    def test_run_what_if_returns_list_of_same_length(self):
        layer = self._layer_with_twins()
        scenarios = [
            {"amount": 50.0,   "lat": 26.64, "lon": -81.87, "hour": 10},
            {"amount": 5000.0, "lat": 35.68, "lon": 139.69, "hour": 3},
        ]
        results = layer.run_what_if_scenarios("CH-A", scenarios)
        assert len(results) == 2

    def test_run_what_if_results_have_correct_keys(self):
        layer = self._layer_with_twins()
        scenarios = [{"amount": 80.0, "lat": 26.64, "lon": -81.87, "hour": 11,
                      "description": "Test"}]
        result = layer.run_what_if_scenarios("CH-A", scenarios)[0]
        assert "risk_score" in result
        assert "decision"   in result
        assert "description" in result

    def test_run_what_if_unknown_cardholder_raises(self):
        layer = self._layer_with_twins()
        with pytest.raises(KeyError):
            layer.run_what_if_scenarios("GHOST", [])

    def test_normal_scenario_approved(self):
        layer = self._layer_with_twins()
        result = layer.evaluate_transaction("CH-A", 100.0, 26.64, -81.87, 12)
        assert result["decision"] == DECISION_APPROVED

    def test_adversarial_scenario_flagged_or_blocked(self):
        layer = self._layer_with_twins()
        # Far-overseas, off-hours, large amount
        result = layer.evaluate_transaction("CH-A", 5000.0, 35.68, 139.69, 2)
        assert result["decision"] in (DECISION_FLAGGED, DECISION_BLOCKED)
