import json
from pathlib import Path

import numpy as np
import pytest

from scripts.export_canonical_forward_paper import (
    build_report,
    descriptive_metrics,
    main,
    select_least_shared_patterns,
)


def _stats(values):
    values = np.asarray(values, dtype=float)
    return {
        "n": len(values), "mean": float(values.mean()),
        "median": float(np.median(values)), "min": float(values.min()),
        "max": float(values.max()),
    }


def _fixture(n_subjects=3):
    rng = np.random.default_rng(19)
    channels = ["Fp1", "Fp2", "Fz", "Cz", "Pz", "Oz", "T7", "T8"]
    tasks = ["eyesclosed", "mathematic"]
    r0, max_specific = 6, 16
    correlations = np.linspace(0.999, 0.1, max_specific)
    patterns = np.zeros((n_subjects, 2, len(channels), r0 + max_specific))
    centered = np.eye(len(channels)) - np.ones((len(channels), len(channels))) / len(channels)
    basis = np.linalg.qr(centered)[0][:, :8]
    for s in range(n_subjects):
        for c in range(2):
            for j in range(max_specific):
                source = basis[:, (2 * j + c) % 7]
                patterns[s, c, :, r0 + j] = source + 0.001 * rng.normal(size=len(channels))
    forward = {
        "all_activation_patterns_per_sd": patterns,
        "subjects": np.arange(1, n_subjects + 1), "tasks": np.asarray(tasks),
        "ch_names": np.asarray(channels), "canonical_correlations": correlations,
        "r0": np.asarray(r0), "max_specific": np.asarray(max_specific),
        "selected_canonical_indices": np.asarray([15, 14]),
    }
    selected = select_least_shared_patterns(forward, 4)
    desc = descriptive_metrics(selected, forward["selected_canonical_indices"])
    forward_metrics = {
        "group_mean_cross_condition_signed": [
            desc["modes"][j]["group_mean_cross_condition_signed"] for j in range(2)
        ],
        "subject_cross_condition": {
            "mean_absolute": [desc["modes"][j]["subject_cross_condition"]["mean_absolute"] for j in range(2)],
            "n_absolute_gt_0_8": [0, 0],
        },
        "within_condition_pairwise": {
            f"condition_{c}_CSD{j + 1}": desc["modes"][j]["within_condition_pairwise"][tasks[c]]
            for c in range(2) for j in range(2)
        },
        "leave_one_subject_out_group_min": [
            [desc["modes"][j]["leave_one_subject_out_group_min"][c] for j in range(2)]
            for c in range(2)
        ],
    }
    stats = _stats([0.99, 0.98, 0.97])
    split = {
        label: {
            "within_eyesclosed": stats, "within_mathematic": stats,
            "cross_condition_mean": _stats([0.01, 0.02, 0.03]),
            "within_minus_cross": _stats([0.95, 0.94, 0.93]),
            "n_contrast_at_least_0_4": n_subjects,
        }
        for label in ["CSD1", "CSD2"]
    }
    ablation = {}
    for task in tasks:
        ablation[task] = {
            key: {"mean": value, "n_positive": n_subjects}
            for key, value in zip(
                ["without_CSD1", "without_CSD2", "without_CSD1_CSD2"],
                [0.001, 0.002, 0.004],
            )
        }
        ablation[task]["both_pair_percentile"] = {"median": 0.75}
    closure = {
        "status": "complete",
        "metrics": {
            "closure_supported": True, "n_subjects": n_subjects,
            "n_channels": len(channels), "subjects": list(range(1, n_subjects + 1)),
            "tasks": tasks, "labels": ["CSD1", "CSD2"], "r0": r0,
            "max_specific": max_specific,
            "selected_canonical_correlations": [0.1, 0.1599333333],
            "Q_selected": 0.12, "mean_cv_r2": [0.95, 0.94],
            "forward": forward_metrics, "split_half": split, "ablation": ablation,
        },
    }
    return forward, closure


def test_selection_uses_canonical_order_and_preserves_signs():
    forward, _ = _fixture()
    selected = select_least_shared_patterns(forward, 4)
    assert selected["selected_indices"].tolist() == [15, 14, 13, 12]
    assert selected["mode_labels"] == ["CSD1", "CSD2", "CSD3", "CSD4"]
    raw = forward["all_activation_patterns_per_sd"][:, :, :, 6 + selected["selected_indices"]]
    expected = raw / np.max(np.abs(raw), axis=2, keepdims=True)
    np.testing.assert_allclose(selected["patterns_maxabs"], expected)
    np.testing.assert_array_equal(
        np.sign(selected["patterns_maxabs"]), np.sign(raw),
    )
    assert np.max(np.abs(selected["patterns_maxabs"])) == pytest.approx(1.0)


def test_metrics_mark_only_original_pair_as_validated():
    forward, closure = _fixture()
    selected = select_least_shared_patterns(forward, 4)
    metrics = descriptive_metrics(selected, forward["selected_canonical_indices"])
    flags = [m["validated_by_split_half_and_ablation"] for m in metrics["modes"]]
    assert flags == [True, True, False, False]
    report = build_report(closure, metrics, "session-test")
    assert "CSD3 y CSD4" in report
    assert "extensión" in report
    assert "no demuestran clasificación" in report
    assert "Los 3 sujetos" in report
    assert "6 grabaciones" in report


def test_invalid_number_of_modes_is_rejected():
    forward, _ = _fixture()
    with pytest.raises(ValueError, match="n_modes"):
        select_least_shared_patterns(forward, 17)


def test_canonical_ties_use_stable_order_without_visual_selection():
    forward, _ = _fixture()
    forward["canonical_correlations"][:] = 0.5
    selected = select_least_shared_patterns(forward, 4)
    assert selected["selected_indices"].tolist() == [0, 1, 2, 3]


def test_nonfinite_canonical_correlation_is_rejected():
    forward, _ = _fixture()
    forward["canonical_correlations"][15] = np.nan
    with pytest.raises(ValueError, match="Correlaciones canónicas"):
        select_least_shared_patterns(forward, 4)


def test_zero_pattern_is_rejected_before_normalization():
    forward, _ = _fixture()
    forward["all_activation_patterns_per_sd"][0, 0, :, 6 + 15] = 0.0
    with pytest.raises(ValueError, match="constante o nulo"):
        select_least_shared_patterns(forward, 4)


def test_constant_pattern_cannot_produce_nan_metrics():
    forward, _ = _fixture()
    forward["all_activation_patterns_per_sd"][0, 0, :, 6 + 15] = 2.0
    selected = select_least_shared_patterns(forward, 4)
    with pytest.raises(ValueError, match="no finitas"):
        descriptive_metrics(selected, forward["selected_canonical_indices"])


def test_twenty_subject_selection_and_metrics_are_finite():
    forward, _ = _fixture(n_subjects=20)
    selected = select_least_shared_patterns(forward, 4)
    metrics = descriptive_metrics(selected, forward["selected_canonical_indices"])
    assert selected["patterns_maxabs"].shape == (20, 2, 8, 4)
    assert metrics["n_subjects"] == 20
    for mode in metrics["modes"]:
        assert np.isfinite(mode["group_mean_cross_condition_signed"])
        for task in forward["tasks"]:
            assert mode["within_condition_pairwise"][str(task)]["n"] == 190


def test_report_rejects_split_half_below_threshold():
    forward, closure = _fixture()
    selected = select_least_shared_patterns(forward, 4)
    metrics = descriptive_metrics(selected, forward["selected_canonical_indices"])
    closure["metrics"]["split_half"]["CSD1"]["within_eyesclosed"]["min"] = 0.69
    with pytest.raises(ValueError, match="r>=0.7"):
        build_report(closure, metrics, "session-test")


def test_report_rejects_nonpositive_or_incomplete_ablation():
    forward, closure = _fixture()
    selected = select_least_shared_patterns(forward, 4)
    metrics = descriptive_metrics(selected, forward["selected_canonical_indices"])
    closure["metrics"]["ablation"]["eyesclosed"]["without_CSD1"]["mean"] = 0.0
    with pytest.raises(ValueError, match="ablación"):
        build_report(closure, metrics, "session-test")
    _, closure = _fixture()
    closure["metrics"]["ablation"]["mathematic"]["without_CSD2"]["n_positive"] = 2
    with pytest.raises(ValueError, match="ablación"):
        build_report(closure, metrics, "session-test")


def _write_inputs(root: Path):
    forward, closure = _fixture()
    forward_dir, closure_dir = root / "forward", root / "closure"
    forward_dir.mkdir()
    closure_dir.mkdir()
    np.savez_compressed(forward_dir / "canonical_forward_patterns.npz", **forward)
    (closure_dir / "resumen_cierre.json").write_text(
        json.dumps(closure), encoding="utf-8",
    )
    return forward_dir, closure_dir


def test_cli_exports_report_figure_and_traceable_values(tmp_path):
    forward_dir, closure_dir = _write_inputs(tmp_path)
    out_dir = tmp_path / "paper"
    result = main([
        "--forward-dir", str(forward_dir), "--closure-dir", str(closure_dir),
        "--out-dir", str(out_dir), "--session-label", "session-test", "--dpi", "30",
    ])
    assert result == 0
    assert (out_dir / "resultados_para_paper.tex").is_file()
    assert (out_dir / "patrones_forward_20x2.png").read_bytes().startswith(b"\x89PNG")
    assert (out_dir / "patrones_forward_20x2.pdf").read_bytes().startswith(b"%PDF")
    metrics = json.loads((out_dir / "metricas_figura_20x2.json").read_text(encoding="utf-8"))
    assert len(metrics["modes"]) == 4
    with np.load(out_dir / "patrones_forward_20x2.npz") as saved:
        assert saved["selected_patterns_maxabs"].shape == (3, 2, 8, 4)
        assert saved["validated_canonical_indices"].tolist() == [15, 14]


def test_cli_refuses_unfavorable_closure_and_nested_output(tmp_path):
    forward_dir, closure_dir = _write_inputs(tmp_path)
    closure_path = closure_dir / "resumen_cierre.json"
    closure = json.loads(closure_path.read_text(encoding="utf-8"))
    closure["metrics"]["closure_supported"] = False
    closure_path.write_text(json.dumps(closure), encoding="utf-8")
    out_dir = tmp_path / "paper"
    assert main([
        "--forward-dir", str(forward_dir), "--closure-dir", str(closure_dir),
        "--out-dir", str(out_dir),
    ]) == 1
    assert not out_dir.exists()
    closure["metrics"]["closure_supported"] = True
    closure_path.write_text(json.dumps(closure), encoding="utf-8")
    nested = forward_dir / "paper"
    assert main([
        "--forward-dir", str(forward_dir), "--closure-dir", str(closure_dir),
        "--out-dir", str(nested),
    ]) == 1
    assert not nested.exists()
