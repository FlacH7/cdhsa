#!/usr/bin/env python3
"""Influencia de canales sobre los MODOS COMUNES CD-HSA en rejilla 20x2.

Réplica EXACTA de la métrica del ``run_batch`` (bloque
``common_mode_analysis`` del pipeline latente v5.2, el mismo que produce
``common_channel_influence_topo.png``), solo que aquí la presentación es
la rejilla sujetos x condiciones con los r0 topoplots por celda y el
promedio entre sujetos. NO es un ajuste forward/ridge: es la correlación
canal–modo con normalización max-abs, idéntica a
``compute_common_channel_influence`` / ``compute_channel_latent_correlation``
del repo.

Método por grabación (identico al pipeline real, sin recálculo de W0):
1. W0 desde ``cdhsa_arrays.npz`` (``A6__W0``; fallback ``R__W[:, :r0]``
   con la misma semántica del paso 1, o ``--directions-npz``).
2. Proyección por bloques ``Y0 = W0^T H_block`` sobre la block-Hankel
   de nivel 2 (``project_common_modes``, chunked), series centradas por
   fila.
3. Canales originales recuperados de la Hankel de nivel 1
   (``recover_channels_from_level1_hankel``) — la MISMA X_filtered con la
   que corre el pipeline.
4. Influencia = correlación de Pearson canal–modo con segmento centrado
   (``compute_channel_latent_correlation``) + normalización max-abs por
   columna (signo preservado) => ``(p, r0)`` en ``[-1, 1]``.

Salidas en ``--out-dir`` (default ``results/common_modes``):
- ``common_modes_20x2.png/.pdf``  rejilla sujetos x condiciones, r0=6
  topoplots por celda (colormap RdBu_r, vlim=(-1, 1), como el
  ``plot_topomap_grid`` del repo).
- ``common_modes_group_average.png``  promedio entre sujetos, una fila
  por condición con r0 topoplots.
- ``common_modes_influence.npz``  pesos (S, C, p, r0) + metadatos.
- ``common_modes_summary.json``      métricas y parámetros.
- ``ssNN/TAREA_common_channel_influence.png``  heatmap canales x r0 por
  grabación (idéntico al ``common_channel_influence.png`` del pipeline).
- ``ssNN/TAREA_common_channel_influence_data.npz``  por grabación, mismo
  formato que el del pipeline.

Uso desde la raíz del repo::

    python scripts/analyze_common_mode_forward_patterns.py \\
        --results-dir results/test_retest_gedai_session1_super_subject \\
        --out-dir results/common_modes
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.spectral_analysis.influence_metrics import (  # noqa: E402
    compute_channel_latent_correlation,
)
from scripts.analyze_channel_influence_taskshuffle import (  # noqa: E402
    recover_channels_from_level1_hankel,
)
from scripts.regen_specific_influence_topo import build_positions  # noqa: E402

DEFAULT_OUT = "results/common_modes"
METHOD = "correlation_fallback(cdhsa_common_modes)|X_filtered|from_hankel|maxabs_norm"


# ---------------------------------------------------------------------------
# Carga de W0 (idéntica numerología; nunca recalcula)
# ---------------------------------------------------------------------------

def load_common_subspace(
    results_dir: Path, directions_path: Path | None, r0_hint: int,
) -> tuple[np.ndarray, str, np.ndarray | None]:
    """Carga W0 (d, r0) con la misma precedencia del pipeline.

    Devuelve ``(W0, source, lambda0)``.
    """
    if directions_path is not None:
        with np.load(directions_path, allow_pickle=True) as z:
            if "W0" not in z.files:
                raise KeyError(f"--directions-npz sin W0: {directions_path}")
            W0 = np.asarray(z["W0"], dtype=np.float64)
        return W0, f"directions_npz:{directions_path.name}", None

    arrays_path = results_dir / "cdhsa_arrays.npz"
    if not arrays_path.is_file():
        raise FileNotFoundError(f"Falta cdhsa_arrays.npz en {results_dir}.")
    with np.load(arrays_path, allow_pickle=True) as z:
        if "A6__W0" in z.files:
            W0 = np.asarray(z["A6__W0"], dtype=np.float64)
            lambda0 = (
                np.ravel(np.asarray(z["A6__lambda0"], dtype=np.float64))
                if "A6__lambda0" in z.files else None
            )
            return W0, "cdhsa_arrays.npz:A6__W0", lambda0
        if "R__W" in z.files:
            pool = np.asarray(z["R__W"], dtype=np.float64)
            if pool.ndim != 2 or pool.shape[1] < r0_hint:
                raise ValueError(
                    f"R__W tiene shape {pool.shape}; se necesitan al menos "
                    f"{r0_hint} columnas (usa --r0)."
                )
            print(f"[WARN] Sin A6__W0; usando R__W[:, :{r0_hint}] "
                  "(misma semántica que el paso 1).")
            return pool[:, :r0_hint], f"cdhsa_arrays.npz:R__W[:,:{r0_hint}]", None
    raise KeyError(
        "cdhsa_arrays.npz sin A6__W0 ni R__W; usa --directions-npz."
    )


def check_orthonormal(W0: np.ndarray, tol: float = 1e-6) -> np.ndarray:
    """Re-ortonormaliza por QR solo si la ortogonalidad se degradó."""
    if np.allclose(W0.T @ W0, np.eye(W0.shape[1]), atol=tol):
        return W0
    print("[WARN] W0 no ortonormal (tol 1e-6); re-ortogonalizando por QR.")
    Q, _ = np.linalg.qr(W0)
    return np.asarray(Q, dtype=np.float64)


# ---------------------------------------------------------------------------
# Métrica de influencia (idéntica a compute_common_channel_influence)
# ---------------------------------------------------------------------------

def channel_influence_from_series(X: np.ndarray, Y_series: np.ndarray) -> np.ndarray:
    """Correlación canal-modo + max-abs. Réplica exacta del pipeline.

    ``X``: (p, T) canales originales recuperados de la Hankel de nivel 1.
    ``Y_series``: (r0, n_samples) series de los modos, centradas por fila.
    Devuelve (p, r0) en [-1, 1] — exactamente los ``influence_weights``
    del ``common_channel_influence_data.npz`` del run_batch.
    """
    latent = np.asarray(Y_series, dtype=float).T          # (n_samples, r0)
    weights = compute_channel_latent_correlation(X, latent)
    weights = np.asarray(weights, dtype=float)
    col_max = np.abs(weights).max(axis=0, keepdims=True)
    col_max[col_max == 0.0] = 1.0
    return weights / col_max


# ---------------------------------------------------------------------------
# Figuras (rejilla 20x2 con r0 topoplots por celda + promedio)
# ---------------------------------------------------------------------------

def plot_influence_grid(
    weights: np.ndarray,
    subjects: np.ndarray,
    tasks: list[str],
    labels: list[str],
    ch_names: list[str],
    png_path: Path,
    pdf_path: Path,
    montage: str,
    dpi: int,
    session_label: str,
    title: str,
    topo_res: int = 256,
) -> list[str]:
    """Rejilla sujetos x condiciones con ``r0`` topoplots por celda.

    Escala de color fija [-1, 1] (los pesos ya están en max-abs), colormap
    RdBu_r simétrico como el ``plot_topomap_grid`` de referencia.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import mne
    from matplotlib import cm, colors

    n_subjects, C, _, k = weights.shape
    pos, kept, dropped = build_positions(ch_names, montage)
    if dropped:
        print(f"[WARN] Canales sin posición en {montage}: {dropped}")

    fig = plt.figure(figsize=(4.0 * k, 2.55 * n_subjects + 1.2))
    outer = fig.add_gridspec(
        n_subjects, C, left=0.045, right=0.995, top=0.985, bottom=0.045,
        wspace=0.08, hspace=0.30,
    )
    for s in range(n_subjects):
        for c in range(C):
            inner = outer[s, c].subgridspec(1, k, wspace=0.18)
            cell = outer[s, c].get_position(fig)
            fig.text(
                (cell.x0 + cell.x1) / 2, cell.y0 - 0.12 * cell.height,
                f"S{int(subjects[s]):02d} | {tasks[c]}", ha="center", va="top",
                fontsize=9, fontweight="bold",
            )
            for j, label in enumerate(labels):
                ax = fig.add_subplot(inner[0, j])
                mne.viz.plot_topomap(
                    weights[s, c, kept, j], pos, axes=ax, show=False,
                    cmap="RdBu_r", vlim=(-1.0, 1.0), contours=0, sensors=True,
                    image_interp="cubic", extrapolate="head", res=topo_res,
                )
                ax.set_title(label, fontsize=8, pad=1)
    fig.suptitle(title, fontsize=16, fontweight="bold", y=0.998)
    scalar = cm.ScalarMappable(norm=colors.Normalize(-1.0, 1.0), cmap="RdBu_r")
    cax = fig.add_axes([0.20, 0.015, 0.60, 0.005])
    cbar = fig.colorbar(scalar, cax=cax, orientation="horizontal")
    cbar.set_label("Influencia canal-modo (correlación, max-abs)", fontsize=10)
    fig.savefig(png_path, dpi=dpi, facecolor="white")
    fig.savefig(pdf_path, facecolor="white")
    plt.close(fig)
    return dropped


def plot_group_average(
    weights: np.ndarray,
    tasks: list[str],
    labels: list[str],
    ch_names: list[str],
    out_path: Path,
    montage: str,
    dpi: int,
    title: str,
    topo_res: int = 256,
) -> None:
    """Promedio entre sujetos: una fila por condición, r0 topoplots."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import mne

    mean_w = np.mean(weights, axis=0)          # (C, p, k)
    C, _, k = mean_w.shape
    pos, kept, dropped = build_positions(ch_names, montage)
    if dropped:
        print(f"[WARN] Canales sin posición: {dropped}")
    vmax = float(np.max(np.abs(mean_w[:, kept, :])))
    if vmax == 0.0:
        vmax = 1.0
    fig, axes = plt.subplots(
        C, k, figsize=(4.1 * k, 4.0 * C), squeeze=False,
    )
    for c in range(C):
        for j in range(k):
            ax = axes[c, j]
            im, _ = mne.viz.plot_topomap(
                mean_w[c, kept, j], pos, axes=ax, show=False,
                cmap="RdBu_r", vlim=(-vmax, vmax), contours=0, sensors=True,
                image_interp="cubic", extrapolate="head", res=topo_res,
            )
            ax.set_title(f"{tasks[c]} — {labels[j]}", fontsize=11)
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle(title, fontsize=13)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)


def plot_channel_influence_heatmap(
    weights: np.ndarray,
    ch_names: list[str],
    mode_labels: list[str],
    out_path: Path,
) -> None:
    """Heatmap canales x r0 por grabación (idéntico al del pipeline)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n_ch, k = weights.shape
    fig_h = max(4.0, 0.22 * n_ch + 1.5)
    fig_w = max(6.0, 0.55 * k + 3.0)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), constrained_layout=True)
    im = ax.imshow(weights, aspect="auto", cmap="RdBu_r", vmin=-1.0, vmax=1.0,
                   interpolation="nearest")
    step = max(1, k // 40)
    ax.set_xticks(np.arange(0, k, step))
    ax.set_xticklabels(
        [mode_labels[j] for j in range(0, k, step)], fontsize=7, rotation=90,
    )
    ax.set_yticks(np.arange(n_ch))
    ax.set_yticklabels(ch_names, fontsize=7)
    ax.set_xlabel("Common mode (model order, CM1..CMr0)", fontsize=10)
    ax.set_ylabel("Original EEG channel", fontsize=10)
    ax.set_title(
        "Channel influence on ALL common modes (A6)\n"
        "(channel–latent Pearson correlation, max-abs normalised per mode)",
        fontsize=11, fontweight="bold",
    )
    fig.colorbar(im, ax=ax, shrink=0.85, label="Influence (norm., signed)")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Programa principal
# ---------------------------------------------------------------------------

def _fail(msg: str) -> int:
    print(f"[ERROR] {msg}")
    return 2


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--results-dir", required=True,
                        help="Run original con Hankel y cdhsa_arrays; solo lectura.")
    parser.add_argument("--out-dir", default=DEFAULT_OUT,
                        help=f"Carpeta de salida (default: {DEFAULT_OUT}).")
    parser.add_argument("--directions-npz", default=None,
                        help="canonical_specific_directions.npz del paso 1; "
                             "si se pasa, su W0 se usa tal cual.")
    parser.add_argument("--r0", type=int, default=6,
                        help="Solo delimita el fallback R__W[:, :r0] cuando "
                             "no hay A6__W0; el r0 real es siempre el del "
                             "W0 cargado (default: 6).")
    parser.add_argument("--session-label", default="session1")
    parser.add_argument("--subjects", default=None,
                        help="Subconjunto 1-based separado por comas; default: todos.")
    parser.add_argument("--chunk-cols", type=int, default=50_000,
                        help="Columnas por bloque en la proyección chunked "
                             "(default: 50000, igual que el pipeline).")
    parser.add_argument("--montage", default="standard_1020")
    parser.add_argument("--dpi", type=int, default=220)
    parser.add_argument("--topo-res", type=int, default=256)
    parser.add_argument("--no-topo", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    t0 = time.time()

    results_dir = Path(args.results_dir).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve()
    directions_path = (
        Path(args.directions_npz).expanduser().resolve()
        if args.directions_npz else None
    )
    if not results_dir.is_dir():
        return _fail(f"No existe --results-dir: {results_dir}")
    if directions_path is not None and not directions_path.is_file():
        return _fail(f"No existe --directions-npz: {directions_path}")
    if out_dir.exists() and any(out_dir.iterdir()) and not args.overwrite:
        return _fail(f"La salida {out_dir} no está vacía; usa --overwrite u otra carpeta.")
    if args.topo_res < 64:
        return _fail("--topo-res debe ser al menos 64.")
    required = ["hankel_info.json", "config.json", "hankel_matrices.npz",
                "cdhsa_arrays.npz"]
    missing = [name for name in required if not (results_dir / name).exists()]
    if missing:
        return _fail(f"Faltan en {results_dir}: {', '.join(missing)}")

    hankel_info = json.loads((results_dir / "hankel_info.json").read_text())
    config = json.loads((results_dir / "config.json").read_text())
    S, C = int(hankel_info["S"]), int(hankel_info["C"])
    tasks = [str(x) for x in hankel_info["tasks"]]
    ch_names = [str(x) for x in hankel_info["global_channels"]]
    depth = int(hankel_info["depth_common"])
    L = int(config.get("L") or hankel_info.get("L") or 0)
    if L < 1:
        return _fail("No se pudo determinar L desde config.json/hankel_info.json.")
    if args.subjects:
        try:
            subjects = sorted({int(x) for x in args.subjects.split(",")})
        except ValueError:
            return _fail("--subjects debe ser una lista como 1,10,20.")
        if not subjects or subjects[0] < 1 or subjects[-1] > S:
            return _fail(f"--subjects fuera del rango 1..{S}.")
    else:
        subjects = list(range(1, S + 1))

    try:
        W0, W0_source, lambda0 = load_common_subspace(
            results_dir, directions_path, args.r0,
        )
    except (FileNotFoundError, KeyError, ValueError) as exc:
        return _fail(str(exc))
    W0 = check_orthonormal(np.asarray(W0, dtype=np.float64))
    r0 = int(W0.shape[1])
    if r0 != args.r0:
        print(f"[INFO] r0 real del subespacio cargado = {r0} (W0 {W0.shape}); "
              "se dibujan esos modos tal cual, igual que el run_batch "
              "(top_k efectivo = min(top_k, r0)).")
    if lambda0 is not None and len(lambda0) >= r0:
        lambda0 = np.asarray(lambda0[:r0], dtype=float)
    else:
        lambda0 = np.full(r0, np.nan)
    d = W0.shape[0]
    labels = [f"CM{j + 1}" for j in range(r0)]
    n_channels = len(ch_names)

    if directions_path is not None:
        with np.load(directions_path, allow_pickle=True) as z:
            reference_tasks = [str(x) for x in z["tasks"]]
        if reference_tasks != tasks:
            return _fail("Las tareas de --directions-npz no coinciden con el run.")

    out_dir.mkdir(parents=True, exist_ok=True)
    print("=" * 72)
    print("INFLUENCIA DE CANALES SOBRE MODOS COMUNES — REJILLA 20x2")
    print("=" * 72)
    print(f"Hankel de entrada: {results_dir}")
    if directions_path is not None:
        print(f"Direcciones:        {directions_path}")
    print(f"Fuente de W0:       {W0_source} (r0={r0})")
    print(f"Salida:            {out_dir}")
    print(f"L={L}, depth={depth}, chunk_cols={args.chunk_cols}")
    print(f"Sujetos: {subjects}")
    print(f"Métrica: {METHOD}")

    from src.latent_space_extraction.common_mode_analysis import (
        energy_variance_metrics,
        project_common_modes,
    )

    weights_all = np.full((S, C, n_channels, r0), np.nan)
    energy_frac_all = np.full((S, C, r0), np.nan)
    order_all = np.zeros((S, C, r0), dtype=int)
    records = []

    with np.load(results_dir / "hankel_matrices.npz", allow_pickle=True) as hankel:
        for s in subjects:
            ss_dir = out_dir / f"ss{s:02d}"
            ss_dir.mkdir(parents=True, exist_ok=True)
            for c in range(C):
                key = f"H_ss{s}_c{c + 1}"
                if key not in hankel.files:
                    return _fail(f"Falta {key} en hankel_matrices.npz.")
                cell_t0 = time.time()
                H = np.asarray(hankel[key], dtype=np.float64)
                if H.ndim != 2 or H.shape[0] != n_channels * depth:
                    return _fail(f"Shape Hankel incompatible en {key}: {H.shape}.")
                if d % H.shape[0] != 0:
                    return _fail(f"d={d} no divisible por p={H.shape[0]} en {key}.")
                L_cell = d // H.shape[0]
                if L_cell != L:
                    return _fail(
                        f"L derivado ({L_cell}) != L de config ({L}) en {key}."
                    )
                proj = project_common_modes(
                    H, {"common": W0}, L, chunk_cols=args.chunk_cols,
                )
                Y0 = proj["projections"]["common"]          # (r0, n_samples)
                metrics = energy_variance_metrics(
                    Y0, W0, proj["mu"], proj["fro_total"], proj["n_cols"],
                )
                Y_series = Y0 - Y0.mean(axis=1, keepdims=True)   # convención pipeline
                X = recover_channels_from_level1_hankel(H, depth)
                w = channel_influence_from_series(X, Y_series)   # (p, r0)
                weights_all[s - 1, c] = w
                energy_frac_all[s - 1, c] = metrics["energy_frac"]
                order_all[s - 1, c] = np.argsort(-metrics["energy"])
                np.savez_compressed(
                    ss_dir / f"{tasks[c]}_common_channel_influence_data.npz",
                    influence_weights=w,
                    ch_names=np.asarray(ch_names),
                    common_mode_labels=np.asarray(labels),
                    lambda0=lambda0,
                    energy=metrics["energy"],
                    energy_frac=metrics["energy_frac"],
                    var_frac=metrics["var_frac"],
                    cum_var_frac=metrics["cum_var_frac"],
                    order_by_energy=order_all[s - 1, c],
                    method=METHOD + "|common_grid",
                )
                plot_channel_influence_heatmap(
                    w, ch_names, labels,
                    ss_dir / f"{tasks[c]}_common_channel_influence.png",
                )
                records.append({
                    "subject": s, "task": tasks[c],
                    "energy_frac": metrics["energy_frac"].tolist(),
                    "total_var_frac": float(metrics["cum_var_frac"][-1]),
                    "elapsed_seconds": time.time() - cell_t0,
                })
                print(f"  SS{s:02d} {tasks[c]}: energía común "
                      f"{100 * float(np.sum(metrics['energy_frac'])):.2f}%",
                      flush=True)
                del H, proj, Y0, X, w, metrics, Y_series

    selected = np.asarray(subjects) - 1
    sel_weights = weights_all[selected]

    np.savez_compressed(
        out_dir / "common_modes_influence.npz",
        influence_weights=sel_weights,
        W0_selected=W0,
        lambda0=lambda0, W0_source=W0_source, method=METHOD,
        energy_frac=energy_frac_all[selected],
        order_by_energy=order_all[selected],
        subjects=np.asarray(subjects), tasks=np.asarray(tasks),
        ch_names=np.asarray(ch_names), mode_labels=np.asarray(labels),
        r0=r0,
    )

    if not args.no_topo:
        plot_influence_grid(
            sel_weights, np.asarray(subjects), tasks, labels, ch_names,
            out_dir / "common_modes_20x2.png",
            out_dir / "common_modes_20x2.pdf",
            args.montage, args.dpi, args.session_label,
            title=(f"Channel influence on common modes (A6) — "
                   f"{args.session_label}"),
            topo_res=args.topo_res,
        )
        plot_group_average(
            sel_weights, tasks, labels, ch_names,
            out_dir / "common_modes_group_average.png",
            args.montage, args.dpi,
            title=(f"Group average ({len(subjects)} subjects) — channel "
                   f"influence on common modes"),
            topo_res=args.topo_res,
        )

    summary = {
        "analysis": "common_mode_channel_influence_grid",
        "status": "complete",
        "input_results_dir": str(results_dir),
        "directions_npz": str(directions_path) if directions_path else None,
        "output_dir": str(out_dir),
        "W0_source": W0_source,
        "parameters": {
            "r0": r0, "L": L, "depth": depth,
            "subjects": subjects, "chunk_cols": args.chunk_cols,
        },
        "tasks": tasks,
        "mode_labels": labels,
        "lambda0": lambda0.tolist(),
        "method": METHOD,
        "cells": records,
        "group_mean_weights": np.mean(sel_weights, axis=0).tolist(),
        "interpretation_warning": (
            "Métrica descriptiva idéntica a la del bloque common_mode_analysis "
            "del pipeline latente (correlación canal-modo, max-abs); no es "
            "inferencia held-out ni localización de fuentes."
        ),
        "elapsed_seconds": time.time() - t0,
    }
    (out_dir / "common_modes_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8",
    )
    print("=" * 72)
    print(f"[OK] Rejilla: {out_dir / 'common_modes_20x2.png'}")
    print(f"[OK] Promedio: {out_dir / 'common_modes_group_average.png'}")
    print(f"[OK] Datos: {out_dir / 'common_modes_influence.npz'}")
    print(f"[OK] Resumen: {out_dir / 'common_modes_summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
