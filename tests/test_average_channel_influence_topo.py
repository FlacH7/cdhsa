"""Pruebas del promedio post-hoc de influencia por condicion y familia."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from scripts import average_channel_influence_topo as average_topo


CH_NAMES = ["Fp1", "Fp2", "Cz"]


def _write_cell(
    root: Path,
    ss: int,
    condition: str,
    specific_weights: np.ndarray,
    common_weights: np.ndarray,
    *,
    energy: bool = True,
    reverse_specific_channels: bool = False,
) -> Path:
    cell = root / f"ss{ss}_c1_{condition}"
    cell.mkdir(parents=True)
    ch_names = CH_NAMES[::-1] if reverse_specific_channels else CH_NAMES
    np.savez_compressed(
        cell / "channel_influence_data.npz",
        influence_weights=specific_weights,
        ch_names=np.asarray(ch_names),
        latent_dim_labels=np.asarray(["SM2", "SM5"]),
        mode_indices_in_W=np.asarray([2, 5]),
        eigenvalues=np.asarray([0.99, 0.98]),
    )

    n_common = common_weights.shape[1]
    common_payload = {
        "influence_weights": common_weights,
        "ch_names": np.asarray(CH_NAMES),
        "common_mode_labels": np.asarray([f"CM{j}" for j in range(n_common)]),
        "lambda0": np.linspace(0.99, 0.97, n_common),
        "order_by_energy": np.argsort(
            -np.asarray([0.1, 0.8, 0.3])[:n_common]
        ),
    }
    if energy:
        common_payload["energy"] = np.asarray([10.0, 80.0, 30.0])[:n_common]
        common_payload["energy_frac"] = np.asarray([0.1, 0.8, 0.3])[:n_common]
    np.savez_compressed(cell / "common_channel_influence_data.npz", **common_payload)
    return cell


def _two_inputs(root: Path, condition: str = "eyesclosed", **kwargs):
    specific_1 = np.asarray([[1.0, 0.2], [0.4, -0.4], [0.0, 0.6]])
    specific_2 = np.asarray([[-1.0, 0.4], [0.2, 0.4], [0.2, -0.6]])
    common_1 = np.asarray([
        [1.0, 0.1, 0.2],
        [0.2, 0.3, 0.4],
        [-0.2, 0.5, 0.6],
    ])
    common_2 = np.asarray([
        [-1.0, 0.3, 0.4],
        [0.4, 0.5, 0.6],
        [0.2, 0.7, 0.8],
    ])
    paths = []
    for ss, specific, common in (
        (1, specific_1, common_1),
        (2, specific_2, common_2),
    ):
        paths.append(_write_cell(
            root, ss, condition, specific, common, **kwargs,
        ))
    return (
        paths,
        np.stack([specific_1, specific_2]),
        np.stack([common_1, common_2]),
    )


def test_condition_generates_separate_specific_and_common_means(
    tmp_path, monkeypatch,
):
    root = tmp_path / "results"
    out_dir = tmp_path / "average"
    _, specific, common = _two_inputs(root)

    # Otro estado no debe entrar en ninguna de las dos medias.
    _write_cell(
        root, 1, "mathematic",
        np.full((3, 2), 100.0), np.full((3, 3), 100.0),
    )

    plot_calls = []

    def fake_plot(weights, ch_names, out_path, **kwargs):
        Path(out_path).write_bytes(b"test figure")
        plot_calls.append((weights.copy(), ch_names, kwargs))
        return out_path, weights.shape[1], []

    monkeypatch.setattr(average_topo, "plot_specific_topoplots", fake_plot)

    exit_code = average_topo.main([
        str(root), "--condition", "eyesclosed",
        "--out-dir", str(out_dir), "--common-top-k", "2",
    ])
    assert exit_code == 0

    assert (out_dir / "specific_channel_influence_topo_mean.png").is_file()
    assert (out_dir / "common_channel_influence_topo_mean.png").is_file()
    assert len(plot_calls) == 2
    assert all(call[2]["vmax"] == 1.0 for call in plot_calls)

    with np.load(out_dir / "specific_channel_influence_mean_data.npz") as data:
        np.testing.assert_allclose(data["influence_weights"], specific.mean(axis=0))
        assert int(data["n_inputs"]) == 2
        assert data["latent_dim_labels"].tolist() == ["SM2", "SM5"]
        assert not np.any(np.abs(data["influence_weights"]) > 2)

    # La energia fraccionaria media ordena CM1 > CM2 > CM0.
    with np.load(out_dir / "common_channel_influence_mean_data.npz") as data:
        np.testing.assert_allclose(
            data["influence_weights"], common.mean(axis=0)[:, [1, 2]],
        )
        assert data["common_mode_labels"].tolist() == ["CM1", "CM2"]
        assert str(data["selection_method"]) == "mean_energy_frac"
        assert int(data["n_inputs"]) == 2

    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["condition"] == "eyesclosed"
    assert set(summary["families"]) == {"specific", "common"}
    assert all(
        "mathematic" not in path
        for family in summary["families"].values()
        for path in family["source_files"]
    )


def test_common_modes_fall_back_to_mean_energy_rank(tmp_path):
    root = tmp_path / "results"
    paths, _, common = _two_inputs(root, energy=False)
    items = [
        average_topo.load_influence(path / "common_channel_influence_data.npz", "common")
        for path in paths
    ]

    result = average_topo.average_family(items, "common", top_k=2)

    assert result["selection_method"] == "mean_energy_rank"
    assert result["labels"] == ["CM1", "CM2"]
    np.testing.assert_allclose(result["mean"], common.mean(axis=0)[:, [1, 2]])


def test_incompatible_channels_abort_before_writing(tmp_path, capsys):
    root = tmp_path / "results"
    out_dir = tmp_path / "average"
    _write_cell(
        root, 1, "eyesclosed", np.zeros((3, 2)), np.zeros((3, 3)),
    )
    _write_cell(
        root, 2, "eyesclosed", np.zeros((3, 2)), np.zeros((3, 3)),
        reverse_specific_channels=True,
    )

    exit_code = average_topo.main([
        str(root), "--condition", "eyesclosed", "--out-dir", str(out_dir),
    ])

    assert exit_code == 1
    assert "Canales u orden distintos" in capsys.readouterr().err
    assert not out_dir.exists()
