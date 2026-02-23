"""
main.py  –  Research Task 3
-----------------------------
Digital Twin Layer for Credit Card Fraud Detection

Follows the requirements described in the PowerPoint (Slides 7 & 8):

  1. Behavioral Modeling  – Build virtual replicas (CardholderTwin) that
     capture each cardholder's typical spending amounts, geolocation home
     region, and active-hours window.
  2. Simulation           – Run "what-if" adversarial scenarios (overseas
     usage, abnormal amounts, unusual hours) without affecting live state.
  3. Interpretability     – Report risk scores and decision cues
     (Approved / Flagged / Blocked) for each evaluated transaction.

Usage:
    python research_task_3/main.py
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from research_task_3.digital_twin import (
    CardholderTwin,
    DigitalTwinLayer,
    make_decision,
    DECISION_APPROVED,
    DECISION_FLAGGED,
    DECISION_BLOCKED,
)


def print_section(title: str) -> None:
    print("\n" + "=" * 60)
    print(f"  {title}")
    print("=" * 60)


def print_result(label: str, result: dict) -> None:
    decision = result["decision"]
    icon = {"Approved": "✓", "Flagged": "⚠", "Blocked": "✗"}.get(decision, "?")
    print(
        f"  {icon} {label:<38}  "
        f"Risk: {result['risk_score']:.4f}  →  {decision}"
    )


def main() -> None:
    # ------------------------------------------------------------------
    # 1. Build cardholder twin profiles (Behavioral Modeling)
    # ------------------------------------------------------------------
    print_section("Step 1 – Register Cardholder Digital Twins")

    # Cardholder A: moderate spender, lives in Fort Myers FL, shops locally
    twin_a = CardholderTwin(
        cardholder_id    = "CH-001",
        avg_amount       = 75.0,
        std_amount       = 30.0,
        home_lat         = 26.6406,   # Fort Myers, FL
        home_lon         = -81.8723,
        typical_radius_km= 50.0,
        typical_hours    = list(range(8, 22)),
    )

    # Cardholder B: high spender, lives in New York NY, wider travel radius
    twin_b = CardholderTwin(
        cardholder_id    = "CH-002",
        avg_amount       = 350.0,
        std_amount       = 120.0,
        home_lat         = 40.7128,   # New York, NY
        home_lon         = -74.0060,
        typical_radius_km= 200.0,
        typical_hours    = list(range(7, 23)),
    )

    # Cardholder C: low spender, lives in Austin TX, very local activity
    twin_c = CardholderTwin(
        cardholder_id    = "CH-003",
        avg_amount       = 40.0,
        std_amount       = 15.0,
        home_lat         = 30.2672,   # Austin, TX
        home_lon         = -97.7431,
        typical_radius_km= 30.0,
        typical_hours    = list(range(9, 21)),
    )

    layer = DigitalTwinLayer()
    for twin in (twin_a, twin_b, twin_c):
        layer.register_twin(twin)
        p = twin.get_profile()
        print(
            f"  Registered  {p['cardholder_id']}  |  "
            f"avg_amount=${p['avg_amount']:.0f}  |  "
            f"home=({p['home_lat']:.4f}, {p['home_lon']:.4f})  |  "
            f"radius={p['typical_radius_km']:.0f} km"
        )

    # ------------------------------------------------------------------
    # 2. Evaluate live transactions – normal behaviour (→ Approved)
    # ------------------------------------------------------------------
    print_section("Step 2 – Evaluate Normal Transactions (expect: Approved)")

    normal_txns = [
        # (cardholder_id, label, amount, lat, lon, hour)
        ("CH-001", "CH-001 – local grocery $68",    68.0,  26.5500, -81.9000, 14),
        ("CH-002", "CH-002 – NYC dinner $280",      280.0, 40.7300, -73.9900, 19),
        ("CH-003", "CH-003 – Austin coffee $12",    12.0,  30.2700, -97.7400, 10),
    ]
    for cid, label, amt, lat, lon, hr in normal_txns:
        result = layer.evaluate_transaction(cid, amt, lat, lon, hr)
        print_result(label, result)

    # ------------------------------------------------------------------
    # 3. Evaluate suspicious transactions – anomalous behaviour
    # ------------------------------------------------------------------
    print_section("Step 3 – Evaluate Suspicious Transactions (expect: Flagged/Blocked)")

    suspicious_txns = [
        # Large out-of-region purchase in the middle of the night
        ("CH-001", "CH-001 – Miami purchase $95 @ 03:00",  95.0,  25.7617, -80.1918, 3),
        # Transaction originating overseas (London)
        ("CH-001", "CH-001 – London purchase $420",        420.0, 51.5074,  -0.1278, 14),
        # Amount far above baseline
        ("CH-003", "CH-003 – unusual $2,500 purchase",   2500.0, 30.2672, -97.7431, 11),
        # Remote location + huge amount + off-hours
        ("CH-002", "CH-002 – Tokyo ATM $4,000 @ 02:00", 4000.0, 35.6762, 139.6503,  2),
    ]
    for cid, label, amt, lat, lon, hr in suspicious_txns:
        result = layer.evaluate_transaction(cid, amt, lat, lon, hr)
        print_result(label, result)

    # ------------------------------------------------------------------
    # 4. What-if adversarial scenario simulation (Interpretability)
    # ------------------------------------------------------------------
    print_section("Step 4 – What-If Adversarial Scenario Simulation")

    print("  Simulating adversarial scenarios for CH-001 (Fort Myers, FL)…\n")

    scenarios = [
        {
            "description": "Baseline – normal local purchase",
            "amount": 70.0, "lat": 26.6000, "lon": -81.8500, "hour": 13,
        },
        {
            "description": "Moderate amount, slight distance (Tampa, FL)",
            "amount": 110.0, "lat": 27.9506, "lon": -82.4572, "hour": 15,
        },
        {
            "description": "High amount at home region (gift purchase)",
            "amount": 600.0, "lat": 26.6406, "lon": -81.8723, "hour": 16,
        },
        {
            "description": "Overseas use – Paris, France",
            "amount": 200.0, "lat": 48.8566, "lon":   2.3522, "hour": 12,
        },
        {
            "description": "Card cloning – remote location + huge amount",
            "amount": 3500.0, "lat": 35.6762, "lon": 139.6503, "hour": 3,
        },
    ]

    results = layer.run_what_if_scenarios("CH-001", scenarios)
    for r in results:
        print_result(r["description"], r)

    print("\n  ✓ Research Task 3 complete.\n")


if __name__ == "__main__":
    main()
