import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from scripts.consolidate_canonical_forward_report import (
    ABLATION_LABELS,
    build_closure_metrics,
    build_markdown,
    build_narrative,
    group_pattern_metrics,
    main,
    within_condition_reproducibility,
)


def _arrays(n_subjects=3):
    rng = np.random.default_rng(81)
    centered = np.eye(8) - np.ones((8, 8)) / 8
    basis = np.linalg.qr(centered)[0][:, :4]
    ec, ma = basis[:, :2], basis[:, 2:]
    patterns = np.empty((n_subjects, 2, 8, 2))
    for s in range(n_subjects):
        for c, condition in enumerate((ec, ma)):
            patterns[s, c] = condition + 0.0001 * rng.normal(size=(8, 2))
    subjects = np.arange(1, n_subjects + 1)
    tasks = np.asarray(["eyesclosed", "mathematic"])
    labels = np.asarray(["CSD1", "CSD2"])
    forward = {
        "selected_patterns_maxabs": patterns,
        "cv_r2": np.full((n_subjects, 2), 0.95),
        "subjects": subjects, "tasks": tasks,
        "ch_names": np.asarray([f"Ch{i}" for i in range(8)]),
        "latent_dim_labels": labels,
        "r0": np.asarray(6), "k": np.asarray(2),
        "max_specific": np.asarray(16),
        "Q_selected": np.asarray(0.12),
        "canonical_correlations": np.linspace(0.999, 0.1, 16),
        "selected_canonical_indices": np.asarray([15, 14]),
    }
    within = np.full((n_subjects, 2, 2), 0.995)
    within += rng.normal(scale=0.0001, size=within.shape)
    cross = np.full((n_subjects, 2), 0.02)
    split = {
        "within_condition_r": within,
        "cross_condition_mean_r": cross,
        "within_minus_cross_r": np.mean(within, axis=1) - cross,
        "subjects": subjects, "tasks": tasks, "latent_dim_labels": labels,
    }
    delta = np.asarray([0.0015, 0.0020, 0.0040])[None, None, :]
    delta = np.repeat(np.repeat(delta, n_subjects, axis=0), 2, axis=1)
    ablation = {
        "delta_r2": delta,
        "both_pair_percentile": np.full((n_subjects, 2), 0.75),
        "reproducibility_absolute_error": np.zeros((n_subjects, 2)),
        "ablation_labels": np.asarray(ABLATION_LABELS),
        "subjects": subjects, "tasks": tasks, "latent_dim_labels": labels,
    }
    return forward, split, ablation


def test_spatial_aggregation_does_not_mix_conditions():
    forward, _, _ = _arrays()
    patterns = forward["selected_patterns_maxabs"]
    within = within_condition_reproducibility(patterns)
    assert set(within) == {
        "condition_0_CSD1", "condition_0_CSD2",
        "condition_1_CSD1", "condition_1_CSD2",
    }
    assert all(item["n"] == 3 for item in within.values())
    assert all(item["mean"] > 0.999 for item in within.values())
    group = group_pattern_metrics(patterns)
    assert np.max(np.abs(group["group_mean_cross_condition_signed"])) < 0.01
    assert np.min(group["leave_one_subject_out_group_min"]) > 0.999


def test_closure_metrics_and_narrative_follow_saved_numbers():
    metrics = build_closure_metrics(*_arrays())
    assert metrics["closure_supported"]
    assert metrics["decision"] == "close_keep_cdhsa"
    assert metrics["criteria"]["all_single_ablations_positive"]
    assert metrics["selected_canonical_correlations"] == pytest.approx([0.1, 0.1599333333])
    narrative = build_narrative(metrics)
    markdown = build_markdown(metrics, narrative)
    assert "No se ejecutó ningún ajuste nuevo" in markdown
    assert "última consolidación descriptiva" in markdown
    assert "0,004000" in markdown
    assert "no demuestra clasificación" in markdown
    assert "figura_1_patrones_forward.png" in markdown


def test_unfavorable_inputs_cannot_produce_favorable_closure():
    forward, split, ablation = _arrays()
    ablation["delta_r2"][0, 0, 2] = -0.0001
    metrics = build_closure_metrics(forward, split, ablation)
    assert not metrics["closure_supported"]
    assert metrics["decision"] == "favorable_closure_not_supported"
    narrative = build_narrative(metrics)
    assert "no respaldan un cierre favorable" in narrative["decision"]
    assert "No puede afirmarse una contribución única consistente" in narrative["ablation_interpretation"]
    markdown = build_markdown(metrics, narrative)
    assert "CSD1 y CSD2 aportan información única" not in markdown
    split["within_condition_r"][0, 0, 0] = 0.2
    metrics = build_closure_metrics(forward, split, ablation)
    assert not metrics["criteria"]["all_within_ec_at_least_0_7"]

    forward, split, ablation = _arrays()
    split["within_condition_r"][0, 1, 0] = 0.2
    metrics = build_closure_metrics(forward, split, ablation)
    assert not metrics["closure_supported"]
    assert not metrics["criteria"]["all_within_ma_at_least_0_7"]

    forward, split, ablation = _arrays()
    split["within_minus_cross_r"][0, 0] = 0.1
    metrics = build_closure_metrics(forward, split, ablation)
    assert not metrics["closure_supported"]
    assert not metrics["criteria"]["all_contrasts_at_least_0_4"]

    forward, split, ablation = _arrays()
    ablation["delta_r2"][0, 0, 0] = -0.0001
    metrics = build_closure_metrics(forward, split, ablation)
    assert metrics["closure_supported"]
    narrative = build_narrative(metrics)
    assert "No todas las ablaciones individuales son positivas" in narrative["ablation_interpretation"]


def test_mismatched_or_nonfinite_inputs_are_rejected():
    forward, split, ablation = _arrays()
    split["subjects"] = split["subjects"] + 1
    with pytest.raises(ValueError, match="metadatos"):
        build_closure_metrics(forward, split, ablation)
    forward, split, ablation = _arrays()
    ablation["delta_r2"][0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="no finitos"):
        build_closure_metrics(forward, split, ablation)


def _write_inputs(root: Path):
    forward, split, ablation = _arrays()
    forward_dir = root / "forward"
    validation_dir = root / "validation"
    forward_dir.mkdir()
    validation_dir.mkdir()
    np.savez_compressed(forward_dir / "canonical_forward_patterns.npz", **forward)
    np.savez_compressed(validation_dir / "forward_split_half.npz", **split)
    np.savez_compressed(validation_dir / "forward_ablation.npz", **ablation)
    (forward_dir / "canonical_forward_summary.json").write_text(
        json.dumps({"status": "complete"}), encoding="utf-8",
    )
    (validation_dir / "forward_validation_summary.json").write_text(
        json.dumps({
            "status": "complete",
            "max_full_cv_r2_reproducibility_error": 0.0,
        }), encoding="utf-8",
    )
    for path in (
        forward_dir / "group_average_forward_topoplots.png",
        validation_dir / "split_half_reliability.png",
        validation_dir / "ablation_delta_r2.png",
    ):
        Image.new("RGB", (800, 500), color=(235, 240, 245)).save(path)
    return forward_dir, validation_dir


def test_cli_generates_independent_pdf_markdown_and_byte_exact_figures(tmp_path):
    forward_dir, validation_dir = _write_inputs(tmp_path)
    out_dir = tmp_path / "closure"
    result = main([
        "--forward-dir", str(forward_dir),
        "--validation-dir", str(validation_dir),
        "--out-dir", str(out_dir),
    ])
    assert result == 0
    assert (out_dir / "informe_final_cdhsa.pdf").read_bytes().startswith(b"%PDF")
    assert (out_dir / "informe_final_cdhsa.md").is_file()
    summary = json.loads((out_dir / "resumen_cierre.json").read_text(encoding="utf-8"))
    assert summary["metrics"]["decision"] == "close_keep_cdhsa"
    assert (out_dir / "figura_1_patrones_forward.png").read_bytes() == (
        forward_dir / "group_average_forward_topoplots.png"
    ).read_bytes()


def test_cli_refuses_to_write_inside_an_input_directory(tmp_path):
    forward_dir, validation_dir = _write_inputs(tmp_path)
    nested = forward_dir / "closure"
    result = main([
        "--forward-dir", str(forward_dir),
        "--validation-dir", str(validation_dir),
        "--out-dir", str(nested),
    ])
    assert result == 1
    assert not nested.exists()
