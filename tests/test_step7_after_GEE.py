from __future__ import annotations

from datapreparation import step7_after_GEE as step7


def test_step7_default_gee_input_uses_step6_results() -> None:
    assert step7.GEE_INPUT_DIR == step7.PROJECT_ROOT / "sync" / "step6" / "results"
    assert step7.GBIF_INPUT_DIR == step7.PROJECT_ROOT / "sync" / "step4_clean"
