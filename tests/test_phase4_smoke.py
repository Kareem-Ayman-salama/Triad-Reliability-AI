import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_checkpoint_validation_exists_and_passes():
    p = ROOT / "CHECKPOINT_VALIDATION.json"
    assert p.exists(), "CHECKPOINT_VALIDATION.json missing"
    data = json.loads(p.read_text(encoding="utf-8"))
    for name, info in data.items():
        assert info["exists"], f"Checkpoint {name} missing"
        assert info["sha256_match"], f"SHA256 mismatch for {name}"
        assert info["strict_load"] == "<All keys matched successfully>"


def test_smoke_test_results_pass():
    p = ROOT / "SMOKE_TEST_RESULTS.json"
    assert p.exists(), "SMOKE_TEST_RESULTS.json missing"
    res = json.loads(p.read_text(encoding="utf-8"))
    t = res["acceptance_tests"]
    assert t["1_checkpoint_downloaded"] is True
    assert t["3_encoder_initialized"] is True
    assert t["4_strict_load_status"] == "<All keys matched successfully>"
    assert t["7_forward_pass_ok"] is True
    assert t["10_backward_pass_ok"] is True
    assert t["12_reload_equivalent"] is True
    assert t["15_deterministic_ok"] is True
    assert t["16_encoder_strictly_frozen"] is True
    assert res["dev_subset_signal_sanity_check"]["4fold_cv_balanced_accuracy"] > 0.3333


def test_manifest_and_benchmark_csv():
    import pandas as pd

    m = pd.read_csv(ROOT / "DATA_MANIFEST.csv")
    assert len(m) == 74
    assert m["finite_ok"].all()
    assert m["patient_id"].nunique() == 37

    g = pd.read_csv(ROOT / "GPU_BENCHMARK.csv")
    assert len(g) >= 3
