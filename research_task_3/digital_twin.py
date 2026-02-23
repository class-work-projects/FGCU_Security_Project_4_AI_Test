"""
digital_twin.py
---------------
Implements the Digital Twin Layer described in the PowerPoint (Slides 7 & 8).

Key capabilities:
  * Behavioral Modeling  – CardholderTwin holds a virtual profile for each
    cardholder: typical spending amounts, geolocation home-region, and
    active-hours window.
  * Risk Scoring         – Each transaction is scored 0.0 (normal) → 1.0
    (highly suspicious) by combining three independent signals:
      - Amount anomaly   (how far the amount deviates from the baseline)
      - Geo anomaly      (how far the location is from the cardholder's
                          home region, via the Haversine formula)
      - Time anomaly     (whether the transaction falls outside the
                          cardholder's typical active hours)
  * Decision cues        – Risk scores are mapped to analyst-facing labels:
      Approved  (score < 0.40)
      Flagged   (0.40 ≤ score < 0.75)
      Blocked   (score ≥ 0.75)
  * What-if simulation   – DigitalTwinLayer.run_what_if_scenarios() lets
    analysts test adversarial scenarios (e.g. card used overseas, sudden
    high-value purchase) without touching any live system state.

Usage:
    from research_task_3.digital_twin import CardholderTwin, DigitalTwinLayer
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DECISION_APPROVED = "Approved"
DECISION_FLAGGED  = "Flagged"
DECISION_BLOCKED  = "Blocked"

_APPROVE_THRESHOLD = 0.40   # risk score below this → Approved
_BLOCK_THRESHOLD   = 0.75   # risk score at/above this → Blocked

# Weight of each signal in the combined risk score
_W_AMOUNT = 0.40
_W_GEO    = 0.40
_W_TIME   = 0.20

# Sigmoid steepness / midpoint used for amount and geo signals
_SIG_K    = 0.80   # steepness
_SIG_MID_AMOUNT = 3.0   # midpoint in std-dev units
_SIG_MID_GEO    = 3.0   # midpoint in "multiples of typical radius" units


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _sigmoid(x: float, k: float = _SIG_K, midpoint: float = 0.0) -> float:
    """Logistic sigmoid centred on *midpoint* with steepness *k*."""
    return 1.0 / (1.0 + math.exp(-k * (x - midpoint)))


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Return the great-circle distance in kilometres between two WGS-84 points."""
    R = 6_371.0  # Earth mean radius in km
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi    = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = (math.sin(dphi / 2) ** 2
         + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2)
    return 2 * R * math.asin(math.sqrt(a))


def make_decision(risk_score: float) -> str:
    """Map a continuous *risk_score* to an analyst decision cue.

    Parameters
    ----------
    risk_score : float
        Value in [0.0, 1.0] produced by :meth:`CardholderTwin.score_transaction`.

    Returns
    -------
    str
        One of ``"Approved"``, ``"Flagged"``, or ``"Blocked"``.
    """
    if risk_score < _APPROVE_THRESHOLD:
        return DECISION_APPROVED
    if risk_score < _BLOCK_THRESHOLD:
        return DECISION_FLAGGED
    return DECISION_BLOCKED


# ---------------------------------------------------------------------------
# CardholderTwin
# ---------------------------------------------------------------------------

class CardholderTwin:
    """Virtual replica of a single cardholder's spending behaviour.

    Parameters
    ----------
    cardholder_id : str
        Unique identifier (e.g. ``"CH-001"``).
    avg_amount : float
        Mean transaction amount for this cardholder (e.g. 85.0).
    std_amount : float
        Standard deviation of transaction amounts; must be > 0.
    home_lat, home_lon : float
        WGS-84 coordinates of the cardholder's home / usual activity region.
    typical_radius_km : float
        Radius (km) within which transactions are considered normal.
    typical_hours : list[int] | None
        Hours of the day (0–23) during which transactions are typical.
        Defaults to 08:00–21:59 if not provided.
    """

    def __init__(
        self,
        cardholder_id: str,
        avg_amount: float,
        std_amount: float,
        home_lat: float,
        home_lon: float,
        typical_radius_km: float,
        typical_hours: list[int] | None = None,
    ) -> None:
        self.cardholder_id     = cardholder_id
        self.avg_amount        = avg_amount
        self.std_amount        = max(float(std_amount), 1.0)
        self.home_lat          = home_lat
        self.home_lon          = home_lon
        self.typical_radius_km = max(float(typical_radius_km), 1.0)
        self.typical_hours     = (
            set(typical_hours) if typical_hours is not None
            else set(range(8, 22))
        )

    # ------------------------------------------------------------------
    # Internal signal scorers
    # ------------------------------------------------------------------

    def _amount_risk(self, amount: float) -> float:
        """Return 0.0–1.0 based on how anomalous *amount* is vs the baseline."""
        z = abs(amount - self.avg_amount) / self.std_amount
        return _sigmoid(z, k=_SIG_K, midpoint=_SIG_MID_AMOUNT)

    def _geo_risk(self, lat: float, lon: float) -> float:
        """Return 0.0–1.0 based on distance from home relative to typical radius."""
        dist_km = _haversine_km(self.home_lat, self.home_lon, lat, lon)
        ratio   = dist_km / self.typical_radius_km
        return _sigmoid(ratio, k=_SIG_K, midpoint=_SIG_MID_GEO)

    def _time_risk(self, hour: int) -> float:
        """Return 0.0 if *hour* is within typical hours, 0.5 otherwise."""
        return 0.0 if hour in self.typical_hours else 0.5

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def score_transaction(
        self,
        amount: float,
        lat: float,
        lon: float,
        hour: int,
    ) -> float:
        """Score a transaction and return a risk value in [0.0, 1.0].

        Parameters
        ----------
        amount : float   Transaction amount.
        lat    : float   Latitude of the transaction.
        lon    : float   Longitude of the transaction.
        hour   : int     Hour of day the transaction occurred (0–23).
        """
        score = (
            _W_AMOUNT * self._amount_risk(amount)
            + _W_GEO  * self._geo_risk(lat, lon)
            + _W_TIME * self._time_risk(hour)
        )
        return round(min(1.0, max(0.0, score)), 4)

    def simulate_what_if(self, scenario: dict) -> dict:
        """Simulate a what-if scenario **without** modifying the twin's state.

        Parameters
        ----------
        scenario : dict
            Must contain ``amount``, ``lat``, ``lon``, ``hour``.
            An optional ``description`` key is passed through to the result.

        Returns
        -------
        dict
            ``{ "description", "risk_score", "decision" }``
        """
        risk_score = self.score_transaction(
            amount=scenario["amount"],
            lat=scenario["lat"],
            lon=scenario["lon"],
            hour=scenario["hour"],
        )
        return {
            "description": scenario.get("description", ""),
            "risk_score":  risk_score,
            "decision":    make_decision(risk_score),
        }

    def get_profile(self) -> dict:
        """Return the twin's behavioural profile as a plain dict."""
        return {
            "cardholder_id":     self.cardholder_id,
            "avg_amount":        self.avg_amount,
            "std_amount":        self.std_amount,
            "home_lat":          self.home_lat,
            "home_lon":          self.home_lon,
            "typical_radius_km": self.typical_radius_km,
            "typical_hours":     sorted(self.typical_hours),
        }


# ---------------------------------------------------------------------------
# DigitalTwinLayer
# ---------------------------------------------------------------------------

class DigitalTwinLayer:
    """Orchestrates a collection of :class:`CardholderTwin` instances.

    Acts as the central Digital Twin Layer described in the PowerPoint:
    it registers twins, evaluates live transactions, and runs adversarial
    what-if simulations for security testing.
    """

    def __init__(self) -> None:
        self.twins: dict[str, CardholderTwin] = {}

    def register_twin(self, twin: CardholderTwin) -> None:
        """Add *twin* to the layer."""
        self.twins[twin.cardholder_id] = twin

    def evaluate_transaction(
        self,
        cardholder_id: str,
        amount: float,
        lat: float,
        lon: float,
        hour: int,
    ) -> dict:
        """Evaluate a live transaction against the cardholder's twin.

        Returns
        -------
        dict
            ``{ "cardholder_id", "amount", "risk_score", "decision" }``

        Raises
        ------
        KeyError
            If no twin has been registered for *cardholder_id*.
        """
        if cardholder_id not in self.twins:
            raise KeyError(
                f"No twin registered for cardholder '{cardholder_id}'."
            )
        twin       = self.twins[cardholder_id]
        risk_score = twin.score_transaction(amount, lat, lon, hour)
        return {
            "cardholder_id": cardholder_id,
            "amount":        amount,
            "risk_score":    risk_score,
            "decision":      make_decision(risk_score),
        }

    def run_what_if_scenarios(
        self,
        cardholder_id: str,
        scenarios: list[dict],
    ) -> list[dict]:
        """Run a list of what-if scenarios for *cardholder_id*.

        Each scenario is a dict with ``amount``, ``lat``, ``lon``, ``hour``,
        and an optional ``description``.  The twin's state is never modified.

        Returns
        -------
        list[dict]
            One result dict per scenario: ``{ "description", "risk_score",
            "decision" }``.

        Raises
        ------
        KeyError
            If no twin has been registered for *cardholder_id*.
        """
        if cardholder_id not in self.twins:
            raise KeyError(
                f"No twin registered for cardholder '{cardholder_id}'."
            )
        twin = self.twins[cardholder_id]
        return [twin.simulate_what_if(s) for s in scenarios]
