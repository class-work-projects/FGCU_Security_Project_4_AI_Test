"""
test_ccfd_pipeline.py — CI/CD Test Suite
Federated Learning for Credit Card Fraud Detection

Tests:
  1. Model Training          — model trains without errors, metrics meet thresholds
  2. Transaction Verdicts    — APPROVED / FLAGGED / BLOCKED behave correctly
  3. Blockchain Storage      — model update records stored and retrievable
  4. Tamper Detection        — blockchain detects manipulated records
  5. Chain Integrity         — full chain verification passes on clean chain
  6. Peer Addition           — new bank node joins the network correctly
  7. Duplicate Peer          — adding the same peer twice is rejected
  8. Multi-Bank Federation   — 3 banks each store their own update record
  9. Model Retraining (CI)   — retrained model metrics don't regress below floor
  10. Weights Hash Stability  — same weights always produce the same hash
"""

import sys
import time
import traceback
import numpy as np

# ── local modules ─────────────────────────────────────────────
sys.path.insert(0, "/home/claude/ccfd_cicd")
from model import FraudDetectionModel, make_dummy_dataset
from blockchain import DummyBlockchain


# ══════════════════════════════════════════════════════════════
# Minimal test runner (no external deps)
# ══════════════════════════════════════════════════════════════

class TestResult:
    def __init__(self, name, passed, detail="", duration=0.0):
        self.name     = name
        self.passed   = passed
        self.detail   = detail
        self.duration = duration


def run_tests(test_funcs) -> list[TestResult]:
    results = []
    for fn in test_funcs:
        name = fn.__name__.replace("test_", "").replace("_", " ").title()
        t0 = time.perf_counter()
        try:
            detail = fn()
            results.append(TestResult(name, True, detail or "", time.perf_counter()-t0))
        except AssertionError as e:
            results.append(TestResult(name, False, str(e), time.perf_counter()-t0))
        except Exception as e:
            results.append(TestResult(name, False,
                f"UNEXPECTED ERROR: {e}\n{traceback.format_exc()}",
                time.perf_counter()-t0))
    return results


# ══════════════════════════════════════════════════════════════
# Shared fixtures (set up once, reused across tests)
# ══════════════════════════════════════════════════════════════

print("Setting up fixtures …")
X, y = make_dummy_dataset()
TRAINED_MODEL = FraudDetectionModel()
TRAINED_MODEL.train(X, y)

# Grab one clear-fraud and one clear-legit sample from training data
fraud_idx  = np.where(y == 1)[0][0]
legit_idx  = np.where(y == 0)[0][0]
FRAUD_TXN  = X[fraud_idx]
LEGIT_TXN  = X[legit_idx]

# A transaction the model is highly certain about in each direction
# (we find the highest-confidence fraud and legit samples)
probs = TRAINED_MODEL.model.predict_proba(
    TRAINED_MODEL.scaler.transform(X))[:, 1]
HIGH_FRAUD_TXN = X[probs.argmax()]       # most likely fraud
LOW_FRAUD_TXN  = X[probs.argmin()]       # most likely legit
print("Fixtures ready.\n")


# ══════════════════════════════════════════════════════════════
# TEST FUNCTIONS
# ══════════════════════════════════════════════════════════════

# ── 1. Model Training ────────────────────────────────────────
def test_model_training():
    m = FraudDetectionModel()
    metrics = m.train(X, y)
    assert m.trained, "Model should be marked as trained"
    assert metrics["f1"] > 0.0,        f"F1 should be > 0, got {metrics['f1']}"
    assert metrics["recall"] > 0.0,    f"Recall should be > 0, got {metrics['recall']}"
    assert metrics["pr_auc"] > 0.0,    f"PR-AUC should be > 0, got {metrics['pr_auc']}"
    assert metrics["version"] == 1,    "First training should set version=1"
    return (f"F1={metrics['f1']} | Precision={metrics['precision']} | "
            f"Recall={metrics['recall']} | PR-AUC={metrics['pr_auc']}")


# ── 2. Transaction Verdicts ───────────────────────────────────
def test_transaction_verdicts():
    high_verdict = TRAINED_MODEL.classify(HIGH_FRAUD_TXN)
    low_verdict  = TRAINED_MODEL.classify(LOW_FRAUD_TXN)

    high_prob = TRAINED_MODEL.predict_proba(HIGH_FRAUD_TXN)
    low_prob  = TRAINED_MODEL.predict_proba(LOW_FRAUD_TXN)

    assert high_verdict in ("FLAGGED", "BLOCKED"), \
        f"High-fraud transaction should be FLAGGED or BLOCKED, got {high_verdict} (p={high_prob:.3f})"
    assert low_verdict == "APPROVED", \
        f"Low-fraud transaction should be APPROVED, got {low_verdict} (p={low_prob:.3f})"

    return (f"High-risk → {high_verdict} (p={high_prob:.3f}) | "
            f"Low-risk  → {low_verdict} (p={low_prob:.3f})")


# ── 3. Blockchain Storage ─────────────────────────────────────
def test_blockchain_storage():
    chain = DummyBlockchain()
    record = TRAINED_MODEL.to_record("bank_a")
    block = chain.add_model_update(record)

    assert len(chain.chain) == 2, "Chain should have genesis + 1 block"
    assert block.data["bank_id"] == "bank_a"
    assert block.data["weights_hash"] == TRAINED_MODEL.weights_hash()

    latest = chain.get_latest_model_record()
    assert latest is not None
    assert latest["bank_id"] == "bank_a"
    return f"Block #{block.index} stored | hash={block.hash[:16]}…"


# ── 4. Tamper Detection ───────────────────────────────────────
def test_tamper_detection():
    chain = DummyBlockchain()
    chain.add_model_update(TRAINED_MODEL.to_record("bank_a"))

    assert chain.verify_chain(), "Clean chain should verify as valid"

    chain.tamper(1, "bank_id", "evil_actor")  # mutate block data
    assert not chain.verify_chain(), \
        "Tampered chain should FAIL verification"
    return "Tamper correctly detected — chain verification failed as expected"


# ── 5. Chain Integrity ────────────────────────────────────────
def test_chain_integrity():
    chain = DummyBlockchain()
    for bank in ["bank_a", "bank_b", "bank_c"]:
        chain.add_model_update(TRAINED_MODEL.to_record(bank))

    assert chain.verify_chain(), "3-block chain should pass full verification"
    assert len(chain.chain) == 4, "Should have genesis + 3 update blocks"
    return f"Chain of {len(chain.chain)} blocks verified clean ✓"


# ── 6. Peer Addition ──────────────────────────────────────────
def test_peer_addition():
    chain = DummyBlockchain()
    initial_count = chain.peer_count()

    success = chain.add_peer("bank_d")
    assert success,                         "Adding new peer should return True"
    assert chain.peer_count() == initial_count + 1
    assert "bank_d" in chain.peers,         "bank_d should be in peer list"
    return f"Peers before: {initial_count} → after: {chain.peer_count()} | bank_d added ✓"


# ── 7. Duplicate Peer Rejection ───────────────────────────────
def test_duplicate_peer_rejected():
    chain = DummyBlockchain()
    chain.add_peer("bank_d")
    count_before = chain.peer_count()

    result = chain.add_peer("bank_d")   # add same peer again
    assert not result,                  "Duplicate peer add should return False"
    assert chain.peer_count() == count_before, "Peer count should not increase"
    return "Duplicate peer correctly rejected ✓"


# ── 8. Multi-Bank Federation ──────────────────────────────────
def test_multi_bank_federation():
    chain = DummyBlockchain()
    banks = ["bank_a", "bank_b", "bank_c"]

    for bank_id in banks:
        m = FraudDetectionModel()
        Xi, yi = make_dummy_dataset(seed=hash(bank_id) % 1000)
        m.train(Xi, yi)
        chain.add_model_update(m.to_record(bank_id))

    assert len(chain.chain) == 4    # genesis + 3
    assert chain.verify_chain()

    bank_ids_on_chain = [b.data["bank_id"]
                         for b in chain.chain if b.data.get("type") != "genesis"]
    assert set(bank_ids_on_chain) == set(banks)
    return f"3 banks stored their updates | chain verified ✓"


# ── 9. Model Retraining (CI gate) ────────────────────────────
def test_model_retraining_ci_gate():
    """
    Simulate CI/CD: retrain model, assert metrics don't regress below floor.
    If they do, the pipeline should fail (not deploy the new model).
    """
    F1_FLOOR     = 0.10
    RECALL_FLOOR = 0.40
    PR_AUC_FLOOR = 0.10

    m = FraudDetectionModel()
    X_new, y_new = make_dummy_dataset(n_samples=6000, seed=99)
    metrics = m.train(X_new, y_new)

    assert metrics["f1"]     >= F1_FLOOR,     \
        f"CI GATE FAILED: F1 {metrics['f1']} < floor {F1_FLOOR}"
    assert metrics["recall"] >= RECALL_FLOOR, \
        f"CI GATE FAILED: Recall {metrics['recall']} < floor {RECALL_FLOOR}"
    assert metrics["pr_auc"] >= PR_AUC_FLOOR, \
        f"CI GATE FAILED: PR-AUC {metrics['pr_auc']} < floor {PR_AUC_FLOOR}"

    return (f"Retrained model passed CI gate | "
            f"F1={metrics['f1']} ≥ {F1_FLOOR} | "
            f"Recall={metrics['recall']} ≥ {RECALL_FLOOR} | "
            f"PR-AUC={metrics['pr_auc']} ≥ {PR_AUC_FLOOR}")


# ── 10. Weights Hash Stability ────────────────────────────────
def test_weights_hash_stability():
    """Same training data + seed should always produce the same hash."""
    m1 = FraudDetectionModel()
    m2 = FraudDetectionModel()
    X_s, y_s = make_dummy_dataset(seed=42)
    m1.train(X_s, y_s)
    m2.train(X_s, y_s)

    h1 = m1.weights_hash()
    h2 = m2.weights_hash()
    assert h1 == h2, f"Hash mismatch: {h1[:16]}… ≠ {h2[:16]}…"
    return f"Weights hash stable across two identical trainings: {h1[:24]}…"


# ══════════════════════════════════════════════════════════════
# RUNNER & REPORT
# ══════════════════════════════════════════════════════════════

ALL_TESTS = [
    test_model_training,
    test_transaction_verdicts,
    test_blockchain_storage,
    test_tamper_detection,
    test_chain_integrity,
    test_peer_addition,
    test_duplicate_peer_rejected,
    test_multi_bank_federation,
    test_model_retraining_ci_gate,
    test_weights_hash_stability,
]

if __name__ == "__main__":
    results = run_tests(ALL_TESTS)

    # ── console report ────────────────────────────────────────
    W = 72
    print("=" * W)
    print("  CI/CD TEST REPORT — CCFD Federated Learning Pipeline")
    print("=" * W)

    passed = sum(r.passed for r in results)
    failed = len(results) - passed

    for i, r in enumerate(results, 1):
        status = "PASS ✓" if r.passed else "FAIL ✗"
        print(f"\n[{i:02d}] {status}  {r.name}  ({r.duration*1000:.1f}ms)")
        if r.detail:
            # indent detail lines
            for line in r.detail.strip().splitlines():
                print(f"       {line}")

    print("\n" + "=" * W)
    print(f"  Results: {passed} passed / {failed} failed / {len(results)} total")
    print("=" * W)

    # ── write HTML report ─────────────────────────────────────
    rows = ""
    for i, r in enumerate(results, 1):
        color  = "#d4edda" if r.passed else "#f8d7da"
        status = "✓ PASS" if r.passed else "✗ FAIL"
        detail = r.detail.replace("\n", "<br>") if r.detail else "—"
        rows += f"""
        <tr style="background:{color}">
          <td>{i}</td>
          <td><strong>{r.name}</strong></td>
          <td style="font-weight:bold">{status}</td>
          <td style="font-family:monospace;font-size:0.85em">{detail}</td>
          <td>{r.duration*1000:.1f}ms</td>
        </tr>"""

    summary_color = "#d4edda" if failed == 0 else "#f8d7da"
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>CCFD CI/CD Test Report</title>
<style>
  body {{ font-family: 'Segoe UI', Arial, sans-serif; margin: 0; background: #f4f6f9; color: #222; }}
  header {{ background: #065A82; color: white; padding: 24px 40px; }}
  header h1 {{ margin: 0; font-size: 1.5rem; }}
  header p  {{ margin: 4px 0 0; opacity: 0.85; font-size: 0.95rem; }}
  .summary  {{ display:flex; gap:20px; padding: 20px 40px; }}
  .card     {{ background:white; border-radius:8px; padding:16px 24px;
               box-shadow:0 1px 4px rgba(0,0,0,.08); min-width:120px; text-align:center; }}
  .card .num {{ font-size:2rem; font-weight:700; }}
  .card .lbl {{ font-size:0.8rem; color:#666; text-transform:uppercase; letter-spacing:.5px; }}
  .pass .num {{ color:#1a7f37; }}
  .fail .num {{ color:#d73a49; }}
  .total .num{{ color:#065A82; }}
  table  {{ width:calc(100% - 80px); margin: 0 40px 40px; border-collapse:collapse;
             background:white; border-radius:8px; overflow:hidden;
             box-shadow:0 1px 4px rgba(0,0,0,.08); }}
  th     {{ background:#065A82; color:white; padding:10px 14px; text-align:left;
             font-size:0.85rem; text-transform:uppercase; letter-spacing:.5px; }}
  td     {{ padding:10px 14px; border-bottom:1px solid #e8eaf0; vertical-align:top; }}
  tr:last-child td {{ border-bottom:none; }}
  .banner {{ margin: 0 40px 20px; padding:14px 20px; border-radius:8px;
             background:{summary_color}; font-weight:600; font-size:1.05rem; }}
</style>
</head>
<body>
<header>
  <h1>CI/CD Test Report — CCFD Federated Learning Pipeline</h1>
  <p>Credit Card Fraud Detection · Blockchain Integration · Peer Network Tests</p>
</header>
<div class="summary">
  <div class="card total"><div class="num">{len(results)}</div><div class="lbl">Total</div></div>
  <div class="card pass"><div class="num">{passed}</div><div class="lbl">Passed</div></div>
  <div class="card fail"><div class="num">{failed}</div><div class="lbl">Failed</div></div>
</div>
<div class="banner">
  {'✓ All tests passed — pipeline is healthy.' if failed == 0 else f'✗ {failed} test(s) failed — pipeline blocked.'}
</div>
<table>
  <thead>
    <tr><th>#</th><th>Test</th><th>Status</th><th>Detail</th><th>Time</th></tr>
  </thead>
  <tbody>{rows}</tbody>
</table>
</body>
</html>"""

    report_path = "/mnt/user-data/outputs/ccfd_cicd_report.html"
    with open(report_path, "w") as f:
        f.write(html)
    print(f"\nHTML report → {report_path}")

    sys.exit(0 if failed == 0 else 1)
