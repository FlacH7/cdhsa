#!/usr/bin/env python3
"""Patrones espaciales forward multivariantes de los MODOS COMUNES CD-HSA.

Análisis POST-HOC, gemelo de ``analyze_canonical_forward_patterns.py`` pero
para los modos comunes (``CM``) en lugar de las direcciones específicas
canónicas (``CSD``). No repite preprocesado, construcción de Hankel, A6,
Step D, LOSO ni permutaciones: reutiliza las Hankel guardadas del run
original y el subespacio común ``W0`` ya calculado por el pipeline.

Fuentes de ``W0`` (en orden de precedencia):
1. ``--directions-npz``: ``canonical_specific_directions.npz`` del análisis
   canónico previo (paso 1 de la secuencia). Garantiza EXACTAMENTE la misma
   numerología que las figuras CSD.
2. ``cdhsa_arrays.npz`` del run: clave ``A6__W0`` (d, r0) — el subespacio
   común validado por Step A6.
3. Fallback: ``R__W`` del mismo archivo, cortado a ``--r0`` columnas (misma
   semántica que usa el análisis canónico).

Método (idéntico al del análisis forward específico):
- Proyecta la block-Hankel de nivel 2 de cada grabación sobre ``W0``
  (``project_common_modes``) y recupera los canales de la Hankel de nivel 1
  (``recover_channels_from_level1_hankel``), con el segmento centrado.
- Ajusta ``X(t) = A Y(t) + error`` conjuntamente para los modos comunes
  seleccionados, con ridge por validación cruzada de bloques temporales
  contiguos (``fit_forward_model``). Las columnas de ``A`` son patrones de
  activación por una desviación estándar de cada modo común.
- ``--n-modes`` (default: ``r0``) controla cuántos modos comunes se dibujan:
  las primeras ``n_modes`` columnas de ``W0`` en el orden del modelo
  (lambda0 descendente, CM1..CMn). Con r0=6 y default se dibujan 6 topoplots
  por celda.

Salidas por defecto en ``results/common_modes``:
- ``patrones_comunes_20x2.png/.pdf``  rejilla sujetos x condiciones; cada
  celda contiene ``n_modes`` topoplots (estilo figura del paper).
- ``group_average_common_topoplots.png``  promedio entre sujetos, una fila
  por condición con ``n_modes`` topoplots.
- ``common_forward_patterns.npz``, ``ssNN/paired_common_forward_topoplots.png``
  y ``ssNN/TAREA/common_forward_patterns.npz`` por grabación.

Uso desde la raíz del repo::

    python scripts/analyze_common_mode_forward_patterns.py \
        --results-dir results/test_retest_gedai_session1_super_subject \
        --out-dir results/common_modes \
        --session-label session1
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

from scripts.analyze_canonical_forward_patterns import (  # noqa: E402
    DEFAULT_ALPHAS,
    fit_forward_model,
    normalize_columns,
    task_topography_correlations,
)
from scripts.analyze_canonical_specific_influence import (  # noqa: E402
    _fail,
    plot_paired_topoplots,
    validate_output_dir,
)
from scripts.analyze_channel_influence_taskshuffle import (  # noqa: E402
    recover_channels_from_level1_hankel,
)
from scripts.regen_specific_influence_topo import build_positions  # noqa: E402

DEFAULT_OUT = "results/common_modes"
DEFAULT_DIRECTIONS = (
    "results/test_retest_gedai_session1_canonical_specific/"
    "canonical_specific_directions.npz"
)


def load_common_subspace(
    results_dir: Path, directions_path: Path | None, r0_hint: int,
) -> tuple[np.ndarray, str, float | None]:
    """Carga W0 (d, r0) desde las fuentes disponibles, sin recalcular nada.

    Devuelve ``(W0, source, lambda0)``; ``lambda0`` puede ser None.
    """
    if directions_path is not None:
        with np.load(directions_path, allow_pickle=True) as z:
            if "W0" not in z.files:
                raise KeyError(f"--directions-npz no contiene W0: {directions_path}")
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
            W0 = pool[:, :r0_hint]
            print(f"[WARN] A6__W0 no está en cdhsa_arrays.npz; usando R__W "
                  f"cortado a r0={r0_hint} (misma semántica que el paso 1).")
            return W0, f"cdhsa_arrays.npz:R__W[:,:{r0_hint}]", None
    raise KeyError(
        "cdhsa_arrays.npz no contiene A6__W0 ni R__W; pasa --directions-npz "
        "del análisis canónico previo."
    )


def check_orthonormal(W0: np.ndarray, tol: float = 1e-6) -> np.ndarray:
    """Re-ortonormaliza por QR solo si la ortogonalidad se degradó."""
    gram = W0.T @ W0
    if np.allclose(gram, np.eye(W0.shape[1]), atol=tol):
        return W0
    print("[WARN] W0 no ortonormal (tol 1e-6); re-ortogonalizando por QR.")
    Q, _ = np.linalg.qr(W0)
    return np.asarray(Q, dtype=np.float64)


def plot_subject_condition_grid(
    patterns: np.ndarray,
    subjects: np.ndarray,
    tasks: list[str],
    labels: list[str],
    ch_names: list[str],
    png_path: Path,
    pdf_path: Path,
    montage: str,
    dpi: int,
    session_label: str,
    topo_res: int = 256,
) -> list[str]:
    """Figura S x 2 con ``n_modes`` topoplots por celda y escala común [-1, 1].

    Réplica del estilo de ``patrones_forward_20x2`` del exportador del paper
    (subgridspec por celda, interpolación cúbica, extrapolación a la cabeza y
    colorbar horizontal común).
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import mne
    from matplotlib import cm, colors

    n_subjects, _, _, n_modes = patterns.shape
    pos, kept, dropped = build_positions(ch_names, montage)
    if dropped:
        print(f"[WARN] Canales sin posición en {montage}: {dropped}")

    fig = plt.figure(figsize=(4.0 * n_modes, 2.55 * n_subjects + 1.2))
    outer = fig.add_gridspec(
        n_subjects, 2, left=0.045, right=0.995, top=0.985, bottom=0.045,
        wspace=0.08, hspace=0.30,
    )
    for s in range(n_subjects):
        for c, task in enumerate(tasks):
            inner = outer[s, c].subgridspec(1, n_modes, wspace=0.18)
            cell = outer[s, c].get_position(fig)
            fig.text(
                (cell.x0 + cell.x1) / 2, cell.y0 - 0.12 * cell.height,
                f"S{int(subjects[s]):02d} | {task}", ha="center", va="top",
                fontsize=9, fontweight="bold",
            )
            for j, label in enumerate(labels):
                ax = fig.add_subplot(inner[0, j])
                mne.viz.plot_topomap(
                    patterns[s, c, kept, j], pos, axes=ax, show=False,
                    cmap="RdBu_r", vlim=(-1.0, 1.0), contours=0, sensors=True,
                    image_interp="cubic", extrapolate="head", res=topo_res,
                )
                ax.set_title(label, fontsize=8, pad=1)
    fig.suptitle(
        f"Patrones forward de modos comunes — {session_label}",
        fontsize=16, fontweight="bold", y=0.998,
    )
    scalar = cm.ScalarMappable(norm=colors.Normalize(-1.0, 1.0), cmap="RdBu_r")
    colorbar_axis = fig.add_axes([0.20, 0.015, 0.60, 0.005])
    colorbar = fig.colorbar(scalar, cax=colorbar_axis, orientation="horizontal")
    colorbar.set_label("Patrón forward normalizado (max-abs)", fontsize=10)
    fig.savefig(png_path, dpi=dpi, facecolor="white")
    fig.savefig(pdf_path, facecolor="white")
    plt.close(fig)
    return dropped


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--results-dir", required=True,
                        help="Run original con Hankel y cdhsa_arrays; solo lectura.")
    parser.add_argument("--out-dir", default=DEFAULT_OUT,
                        help=f"Carpeta de salida (default: {DEFAULT_OUT}).")
    parser.add_argument("--directions-npz", default=None,
                        help="canonical_specific_directions.npz del paso 1; "
                             "si se pasa, su W0 se usa tal cual.")
    parser.add_argument("--r0", type=int, default=6,
                        help="Solo para el fallback R__W: modos comunes a cortar "
                             "(default: 6, como el paso 1).")
    parser.add_argument("--n-modes", type=int, default=None,
                        help="Modos comunes a dibujar (default: r0, todas las "
                             "columnas de W0 en orden del modelo).")
    parser.add_argument("--session-label", default="session1")
    parser.add_argument("--subjects", default=None,
                        help="Subconjunto 1-based separado por comas; default: todos.")
    parser.add_argument("--alphas", default=",".join(str(x) for x in DEFAULT_ALPHAS),
                        help="Valores ridge separados por comas.")
    parser.add_argument("--cv-blocks", type=int, default=5)
    parser.add_argument("--chunk-cols", type=int, default=20_000)
    parser.add_argument("--no-topo", action="store_true")
    parser.add_argument("--montage", default="standard_1020")
    parser.add_argument("--dpi", type=int, default=220)
    parser.add_argument("--topo-res", type=int, default=256,
                        help="Resolución de cada malla topográfica; solo dibujo.")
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
    try:
        validate_output_dir(results_dir, out_dir)
        if directions_path is not None:
            validate_output_dir(directions_path.parent, out_dir)
        alphas = tuple(float(x) for x in args.alphas.split(","))
        if not alphas or any(x <= 0 for x in alphas):
            raise ValueError("Los valores --alphas deben ser positivos.")
    except ValueError as exc:
        return _fail(str(exc))
    if out_dir.exists() and any(out_dir.iterdir()) and not args.overwrite:
        return _fail(f"La salida {out_dir} no está vacía. Usa otra carpeta o --overwrite.")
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
    L_config = int(config.get("L") or hankel_info.get("L") or 0)
    if C != 2 or len(tasks) != 2:
        return _fail("Este script requiere exactamente dos condiciones.")
    if L_config < 1:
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
        W0_full, W0_source, lambda0 = load_common_subspace(
            results_dir, directions_path, args.r0,
        )
    except (FileNotFoundError, KeyError, ValueError) as exc:
        return _fail(str(exc))
    W0_full = check_orthonormal(np.asarray(W0_full, dtype=np.float64))
    r0 = int(W0_full.shape[1])
    n_modes = args.n_modes if args.n_modes is not None else r0
    if not 1 <= n_modes <= r0:
        return _fail(f"--n-modes debe estar entre 1 y r0={r0}.")
    W0 = W0_full[:, :n_modes]
    if lambda0 is not None and len(lambda0) >= n_modes:
        lambda0 = np.asarray(lambda0[:n_modes], dtype=float)
    else:
        lambda0 = np.full(n_modes, np.nan)
    d = W0.shape[0]
    labels = [f"CM{j + 1}" for j in range(n_modes)]
    n_channels = len(ch_names)

    if directions_path is not None:
        with np.load(directions_path, allow_pickle=True) as z:
            reference_tasks = [str(x) for x in z["tasks"]]
        if reference_tasks != tasks:
            return _fail("Las tareas de --directions-npz no coinciden con el run.")

    out_dir.mkdir(parents=True, exist_ok=True)
    print("=" * 72)
    print("PATRONES FORWARD DE MODOS COMUNES — POST-HOC")
    print("=" * 72)
    print(f"Hankel de entrada: {results_dir}")
    if directions_path is not None:
        print(f"Direcciones:        {directions_path}")
    print(f"Fuente de W0:       {W0_source} (r0={r0}, se usan {n_modes})")
    print(f"Salida:            {out_dir}")
    print(f"L={L_config}, depth={depth}, bloques CV={args.cv_blocks}")
    print(f"Sujetos: {subjects}")

    from src.latent_space_extraction.common_mode_analysis import (
        energy_variance_metrics,
        project_common_modes,
    )

    full_weights = np.full((S, C, n_channels, n_modes), np.nan)
    full_raw = np.full_like(full_weights, np.nan)
    full_alpha = np.full((S, C), np.nan)
    full_cv_r2 = np.full((S, C), np.nan)
    full_insample_r2 = np.full((S, C), np.nan)
    full_mode_sd = np.full((S, C, n_modes), np.nan)
    full_energy_frac = np.full((S, C, n_modes), np.nan)
    records = []

    try:
        with np.load(results_dir / "hankel_matrices.npz", allow_pickle=True) as hankel:
            for s in subjects:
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
                    L = d // H.shape[0]
                    if L != L_config:
                        return _fail(
                            f"L derivado ({L}) != L de config ({L_config}) en {key}."
                        )
                    projected = project_common_modes(
                        H, {"common": W0}, L, chunk_cols=args.chunk_cols,
                    )
                    Y0 = projected["projections"]["common"]   # (n_modes, n_samples)
                    metrics = energy_variance_metrics(
                        Y0, W0, projected["mu"], projected["fro_total"],
                        projected["n_cols"],
                    )
                    Xh = recover_channels_from_level1_hankel(H, depth)
                    n_samples = Y0.shape[1]
                    if n_samples > Xh.shape[1]:
                        return _fail(f"Serie latente más larga que canales en {key}.")
                    offset = (Xh.shape[1] - n_samples) // 2
                    X = Xh[:, offset:offset + n_samples].T
                    fit = fit_forward_model(X, Y0.T, alphas, args.cv_blocks)
                    A = fit["patterns"]                       # (p, n_modes)
                    full_raw[s - 1, c] = A
                    full_weights[s - 1, c] = normalize_columns(A)
                    full_alpha[s - 1, c] = fit["alpha"]
                    full_cv_r2[s - 1, c] = fit["cv_r2"]
                    full_insample_r2[s - 1, c] = fit["in_sample_r2"]
                    full_mode_sd[s - 1, c] = fit["mode_sd"]
                    full_energy_frac[s - 1, c] = metrics["energy_frac"]
                    cell_dir = out_dir / f"ss{s:02d}" / tasks[c]
                    cell_dir.mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(
                        cell_dir / "common_forward_patterns.npz",
                        activation_patterns_per_sd=A,
                        patterns_maxabs=normalize_columns(A),
                        ridge_alpha=fit["alpha"], cv_r2=fit["cv_r2"],
                        in_sample_r2=fit["in_sample_r2"], mode_sd=fit["mode_sd"],
                        cv_baseline=fit["cv_baseline"],
                        cv_mse_by_alpha=fit["cv_mse_by_alpha"],
                        alphas=fit["alphas"],
                        energy_frac=metrics["energy_frac"],
                        ch_names=np.asarray(ch_names),
                        mode_labels=np.asarray(labels),
                        subject=s, task=tasks[c], r0=r0, n_modes=n_modes,
                        channel_segment_offset=offset, n_samples=n_samples,
                    )
                    records.append({
                        "subject": s, "task": tasks[c],
                        "ridge_alpha": fit["alpha"], "cv_r2": fit["cv_r2"],
                        "in_sample_r2": fit["in_sample_r2"],
                        "energy_frac": metrics["energy_frac"].tolist(),
                        "n_samples": n_samples,
                        "elapsed_seconds": time.time() - cell_t0,
                    })
                    print(f"  SS{s:02d} {tasks[c]}: alpha={fit['alpha']:g}, "
                          f"CV R2={fit['cv_r2']:.4f}", flush=True)
                    del H, projected, Y0, Xh, X, fit, A, metrics
                if not args.no_topo:
                    plot_paired_topoplots(
                        full_weights[s - 1], ch_names, tasks, labels,
                        out_dir / f"ss{s:02d}" / "paired_common_forward_topoplots.png",
                        f"SS{s:02d} — patrones forward de modos comunes",
                        montage=args.montage, dpi=args.dpi,
                    )
    finally:
        pass

    selected = np.asarray(subjects) - 1
    selected_weights = full_weights[selected]
    selected_raw = full_raw[selected]
    np.savez_compressed(
        out_dir / "common_forward_patterns.npz",
        common_patterns_maxabs=selected_weights,
        common_patterns_per_sd=selected_raw,
        W0_selected=W0,
        ridge_alpha=full_alpha[selected], cv_r2=full_cv_r2[selected],
        in_sample_r2=full_insample_r2[selected],
        mode_sd=full_mode_sd[selected],
        energy_frac=full_energy_frac[selected],
        lambda0=lambda0, W0_source=W0_source,
        subjects=np.asarray(subjects), tasks=np.asarray(tasks),
        ch_names=np.asarray(ch_names), mode_labels=np.asarray(labels),
        r0=r0, n_modes=n_modes,
    )

    if not args.no_topo:
        plot_subject_condition_grid(
            selected_weights, np.asarray(subjects), tasks, labels, ch_names,
            out_dir / "patrones_comunes_20x2.png",
            out_dir / "patrones_comunes_20x2.pdf",
            args.montage, args.dpi, args.session_label,
            topo_res=args.topo_res,
        )
        plot_paired_topoplots(
            np.nanmean(selected_weights, axis=0), ch_names, tasks, labels,
            out_dir / "group_average_common_topoplots.png",
            f"Promedio de {len(subjects)} sujetos — "
            f"{n_modes} modos comunes forward",
            montage=args.montage, dpi=args.dpi,
        )

    summary = {
        "analysis": "common_mode_forward_patterns",
        "status": "complete",
        "input_results_dir": str(results_dir),
        "directions_npz": str(directions_path) if directions_path else None,
        "output_dir": str(out_dir),
        "parameters": {
            "r0": r0, "n_modes": n_modes, "W0_source": W0_source,
            "subjects": subjects, "alphas": list(alphas),
            "cv_blocks": args.cv_blocks, "chunk_cols": args.chunk_cols,
        },
        "tasks": tasks,
        "mode_labels": labels,
        "lambda0": lambda0.tolist(),
        "method": {
            "model": "X = A Y + error; Y = [selected common modes] "
                     "(projection of the level-2 block-Hankel onto W0)",
            "coefficient_units": "channel units per one SD of latent mode",
            "normalization_for_topography": "maxabs per mode",
            "mode_order": "model order (lambda0 descending, CM1..CMn)",
            "ridge_selection": "contiguous temporal blocks; train-only "
                               "centering/scaling",
            "channel_alignment": (
                "Centered segment with offset floor((n_channel-n_latent)/2), "
                "matching the canonical forward analysis."
            ),
            "scope": (
                "Patterns conditional on the modeled common latent set; "
                "not a biophysical source-localization solution."
            ),
        },
        "cells": records,
        "common_task_topography_correlation": task_topography_correlations(
            selected_weights,
        ),
        "mean_cv_r2": np.nanmean(full_cv_r2[selected], axis=0).tolist(),
        "mean_in_sample_r2": np.nanmean(full_insample_r2[selected], axis=0).tolist(),
        "mean_energy_frac": np.nanmean(full_energy_frac[selected], axis=0).tolist(),
        "elapsed_seconds": time.time() - t0,
        "interpretation_warning": (
            "Full-fit descriptive spatial patterns of the common subspace; "
            "they are not evidence of condition specificity, decoding or "
            "independent held-out generalization."
        ),
        "artifacts": {
            "patterns": "common_forward_patterns.npz",
            "grid": None if args.no_topo else "patrones_comunes_20x2.png",
            "group_average": (
                None if args.no_topo else "group_average_common_topoplots.png"
            ),
        },
    }
    (out_dir / "common_forward_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8",
    )
    readme = f"""PATRONES FORWARD DE MODOS COMUNES — POST-HOC
=============================================

Entrada Hankel (solo lectura): {results_dir}
Fuente de W0:                  {W0_source} (r0={r0})
Salida independiente:         {out_dir}

Modelo: X = A Y + error, con los {n_modes} modos comunes seleccionados (CM1..
CM{n_modes}, orden del modelo por lambda0). A está en unidades de canal por una
desviación estándar del modo. Ridge seleccionado con {args.cv_blocks} bloques
temporales; medias y escalas estimadas solo en el entrenamiento.

Archivos principales
--------------------
patrones_comunes_20x2.png/.pdf       Rejilla sujetos x condiciones; cada
                                    celda lleva {n_modes} topoplots.
group_average_common_topoplots.png   Promedio entre sujetos, {n_modes} por
                                    condición.
common_forward_patterns.npz          Pesos completos y métricas.
common_forward_summary.json         Resumen numérico.
ssNN/paired_common_forward_topoplots.png           Por sujeto.
ssNN/TAREA/common_forward_patterns.npz            Ajuste por grabación.

Método idéntico al del análisis forward específico (proyección
project_common_modes + recover_channels_from_level1_hankel + ridge por
bloques), cambiando las direcciones CSD por las columnas de W0.

Los patrones del ajuste completo son descriptivos y post-hoc: no constituyen
inferencia held-out, localización de fuentes ni evidencia de especificidad
condicional (los modos comunes son, por construcción, compartidos entre
condiciones).
"""
    (out_dir / "README.txt").write_text(readme, encoding="utf-8")
    print("=" * 72)
    print(f"[OK] Análisis completo en {(time.time() - t0) / 60:.1f} min")
    print(f"[OK] Rejilla: {out_dir / 'patrones_comunes_20x2.png'}")
    print(f"[OK] Promedio: {out_dir / 'group_average_common_topoplots.png'}")
    print(f"[OK] Resumen: {out_dir / 'common_forward_summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
