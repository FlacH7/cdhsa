#!/usr/bin/env python3
"""Influencia de canales sobre direcciones canónicas poco compartidas.

Análisis POST-HOC para dos condiciones. Reutiliza ``cdhsa_arrays.npz`` y
``hankel_matrices.npz``: no repite preprocesado, construcción de Hankel,
A6, Step D, validación cruzada ni permutaciones.

El ajuste final usa todos los sujetos y es DESCRIPTIVO (para figuras). La
inferencia held-out debe proceder del análisis de validación, no de estas
figuras.

Método
------
1. Toma las primeras ``r0`` columnas de ``R__W`` y residualiza cada base
   local ``R__U[s,c]`` sin truncamiento adicional.
2. Ajusta ``max_specific`` modos por condición mediante pooling/SVD.
3. Si C=2, calcula W_EC^T W_MA = U diag(sigma) V^T y rota ambos
   subespacios a sus direcciones canónicas. Selecciona las ``k`` menores
   sigma, ordenadas de menor a mayor: CSD1 es la menos compartida.
4. Proyecta cada Hankel guardada sobre los seis modos comunes y sus CSD.
   Calcula influencia canal-modo cruda y parcial. En la parcial, tanto el
   canal como la CSD se residualizan respecto de los modos comunes.
5. Escribe figuras emparejadas por sujeto y promedio, además de NPZ/JSON.

Salida por defecto: ``results/test_retest_gedai_canonical_specific``.
Nunca se permite escribir dentro del ``--results-dir`` de entrada.

Uso desde la raíz del repo::

    python scripts/analyze_canonical_specific_influence.py \
        --results-dir results/test_retest_gedai_super_subject

Prueba rápida del ajuste, sin leer las Hankel::

    python scripts/analyze_canonical_specific_influence.py \
        --results-dir results/test_retest_gedai_super_subject \
        --directions-only
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.linalg import qr
from scipy.sparse.linalg import svds

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.spectral_analysis.influence_metrics import (  # noqa: E402
    compute_channel_latent_correlation,
)
from scripts.regen_specific_influence_topo import build_positions  # noqa: E402

DEFAULT_OUT = "results/test_retest_gedai_canonical_specific"
METHOD_RAW = "pearson(channel,canonical_mode)|maxabs_norm"
METHOD_PARTIAL = (
    "partial_pearson(channel,canonical_mode|common_modes)|maxabs_norm"
)


def _fail(message: str) -> int:
    print(f"[ERROR] {message}", file=sys.stderr)
    return 1


def validate_output_dir(results_dir: Path, out_dir: Path) -> None:
    """Impedir colisión con la entrada o escritura en una raíz contenedora."""
    if (
        out_dir == results_dir
        or results_dir in out_dir.parents
        or out_dir in results_dir.parents
    ):
        raise ValueError(
            "La carpeta de salida debe ser independiente de --results-dir; "
            f"no se permite {out_dir} frente a la entrada {results_dir}."
        )


def _local_basis(npz, s: int, c: int) -> np.ndarray:
    key = f"R__U__{s}__{c}"
    if key in npz.files:
        return np.asarray(npz[key], dtype=np.float64)
    if f"R__U__{s}" in npz.files:
        return np.asarray(npz[f"R__U__{s}"][c], dtype=np.float64)
    if "R__U" in npz.files:
        return np.asarray(npz["R__U"][s, c], dtype=np.float64)
    raise KeyError(f"No se encuentra la base local {key} ni un formato equivalente.")


def orthogonalize_residual(U: np.ndarray, W0: np.ndarray) -> np.ndarray:
    """Base ortonormal de (I-W0 W0^T)U, sin truncamiento residual."""
    Y = U - W0 @ (W0.T @ U)
    Q, _ = qr(Y, mode="economic", check_finite=False)
    return np.asarray(Q, dtype=np.float64)


def pool_leading_directions(
    bases: list[np.ndarray], n_modes: int, seed: int = 123,
) -> tuple[np.ndarray, np.ndarray]:
    """Pooling CD-HSA y SVD parcial de las direcciones dominantes."""
    valid = [np.asarray(B, dtype=np.float64) for B in bases if B.shape[1] > 0]
    if not valid:
        raise ValueError("No hay bases residuales con rango positivo.")
    B = np.concatenate(valid, axis=1) / np.sqrt(len(valid))
    q = min(int(n_modes), B.shape[0], B.shape[1])
    ncv = min(min(B.shape), max(32, q + 12))
    W, sv, _ = svds(
        B, k=q, which="LM", tol=2e-7, ncv=ncv, random_state=seed,
    )
    order = np.argsort(sv)[::-1]
    return np.asarray(W[:, order]), np.asarray(sv[order])


def least_shared_canonical(
    W_specific: list[np.ndarray], k: int,
) -> dict:
    """Rotación canónica para C=2 y selección de las k menores sigma."""
    if len(W_specific) != 2:
        raise ValueError("La selección canónica emparejada requiere exactamente C=2.")
    if W_specific[0].shape[1] != W_specific[1].shape[1]:
        raise ValueError("Ambas condiciones deben tener el mismo número de modos.")
    q = W_specific[0].shape[1]
    if not 1 <= k <= q:
        raise ValueError(f"k={k} fuera de rango [1, {q}].")
    Uc, sigma, Vtc = np.linalg.svd(
        W_specific[0].T @ W_specific[1], full_matrices=False,
    )
    W_canonical = [W_specific[0] @ Uc, W_specific[1] @ Vtc.T]
    # Menor sigma primero: CSD1 = dirección menos compartida.
    selected = list(range(q - 1, q - k - 1, -1))
    W_selected = [W[:, selected] for W in W_canonical]
    Q = float(np.sum(sigma[-k:] ** 2) / k)
    return {
        "W_canonical": W_canonical,
        "W_selected": W_selected,
        "canonical_correlations": sigma,
        "selected_indices": np.asarray(selected, dtype=int),
        "Q_selected": Q,
    }


def fit_canonical_model(
    npz, S: int, C: int, r0: int, k: int, max_specific: int,
) -> dict:
    """Ajuste final completo usando los arrays ya guardados."""
    if C != 2:
        raise ValueError(f"Este análisis requiere C=2; se recibió C={C}.")
    if "R__W" not in npz.files:
        raise KeyError(
            "Falta R__W. Es necesario el pool común extendido; A6__W0 solo "
            "contiene el r0 truncado del run original."
        )
    W_pool = np.asarray(npz["R__W"], dtype=np.float64)
    if W_pool.ndim != 2 or W_pool.shape[1] < r0:
        raise ValueError(
            f"R__W tiene shape {W_pool.shape}; se necesitan al menos {r0} columnas."
        )
    W0 = W_pool[:, :r0]
    d = W0.shape[0]
    U_residual = [[None] * C for _ in range(S)]
    residual_rank = np.zeros((S, C), dtype=int)
    for s in range(S):
        for c in range(C):
            U = _local_basis(npz, s, c)
            if U.shape[0] != d:
                raise ValueError(
                    f"R__U__{s}__{c} tiene {U.shape[0]} filas; se esperaban {d}."
                )
            Ur = orthogonalize_residual(U, W0)
            U_residual[s][c] = Ur
            residual_rank[s, c] = Ur.shape[1]

    W_specific, lambdas = [], []
    for c in range(C):
        Wc, svc = pool_leading_directions(
            [U_residual[s][c] for s in range(S)], max_specific,
        )
        W_specific.append(Wc)
        lambdas.append(svc)
    canonical = least_shared_canonical(W_specific, k)
    return {
        "W0": W0,
        "U_residual": U_residual,
        "residual_rank": residual_rank,
        "W_specific": W_specific,
        "lambda_specific": lambdas,
        **canonical,
    }


def normalize_influence(corr: np.ndarray) -> np.ndarray:
    weights = np.asarray(corr, dtype=np.float64)
    col_max = np.abs(weights).max(axis=0, keepdims=True)
    col_max[col_max == 0.0] = 1.0
    return weights / col_max


def raw_channel_influence(X: np.ndarray, Y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    corr = compute_channel_latent_correlation(X, np.asarray(Y).T)
    return normalize_influence(corr), corr


def partial_channel_influence(
    X: np.ndarray, Y: np.ndarray, Y_common: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Correlación parcial canal-CSD controlando las series comunes.

    Usa exactamente el segmento centrado de canales de la métrica cruda.
    Se ajusta por mínimos cuadrados un modelo con intercepto implícito
    (centrado previo) para canal y CSD por separado frente a Y_common.
    """
    X = np.asarray(X, dtype=np.float64)
    latent = np.asarray(Y, dtype=np.float64).T
    controls = np.asarray(Y_common, dtype=np.float64).T
    n_samples = latent.shape[0]
    if controls.shape != (n_samples, Y_common.shape[0]):
        raise ValueError("Y e Y_common tienen longitudes incompatibles.")
    if n_samples > X.shape[1]:
        raise ValueError("La serie latente es más larga que los canales.")
    offset = (X.shape[1] - n_samples) // 2
    segment = X[:, offset:offset + n_samples].T
    if n_samples < 3:
        raise ValueError("Se necesitan al menos tres muestras.")

    Z = controls - controls.mean(axis=0, keepdims=True)
    specific_var = np.sum((latent - latent.mean(axis=0)) ** 2, axis=0)
    A = np.concatenate([segment, latent], axis=1)
    A = A - A.mean(axis=0, keepdims=True)
    coef, _, _, _ = np.linalg.lstsq(Z, A, rcond=1e-10)
    R = A - Z @ coef
    n_channels = segment.shape[1]
    R_channel = R[:, :n_channels].T
    R_specific = R[:, n_channels:].T

    def zscore_rows(V: np.ndarray) -> np.ndarray:
        V = V - V.mean(axis=1, keepdims=True)
        sd = V.std(axis=1, keepdims=True)
        sd[sd == 0.0] = 1.0
        return V / sd

    corr = (zscore_rows(R_channel) @ zscore_rows(R_specific).T) / n_samples
    residual_var = np.sum(R_specific ** 2, axis=1)
    frac = residual_var / np.maximum(specific_var, np.finfo(float).tiny)
    diagnostics = {
        "specific_residual_variance_fraction": frac,
        "n_samples": int(n_samples),
        "channel_segment_offset": int(offset),
        "controls_rank": int(np.linalg.matrix_rank(Z)),
    }
    return normalize_influence(corr), corr, diagnostics


def plot_paired_topoplots(
    weights: np.ndarray,
    ch_names: list[str],
    tasks: list[str],
    mode_labels: list[str],
    out_path: Path,
    title: str,
    montage: str = "standard_1020",
    dpi: int = 150,
) -> None:
    """Figura C x k con escala de color común para todas las condiciones."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import mne

    weights = np.asarray(weights, dtype=np.float64)
    C, _, k = weights.shape
    pos, kept, dropped = build_positions(ch_names, montage)
    if dropped:
        print(f"  [WARN] Canales sin posición, excluidos del topoplot: {dropped}")
    vmax = float(np.max(np.abs(weights[:, kept, :])))
    if vmax == 0.0:
        vmax = 1.0
    fig, axes = plt.subplots(
        C, k, figsize=(4.1 * k, 4.0 * C), squeeze=False,
    )
    for c in range(C):
        for j in range(k):
            ax = axes[c, j]
            im, _ = mne.viz.plot_topomap(
                weights[c, kept, j], pos, axes=ax, show=False,
                cmap="RdBu_r", vlim=(-vmax, vmax), contours=0, sensors=True,
            )
            ax.set_title(f"{tasks[c]} — {mode_labels[j]}", fontsize=11)
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle(title, fontsize=13)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)


def _paired_correlations(weights: np.ndarray) -> dict:
    """Correlación EC-MA entre canales para cada sujeto y CSD."""
    S, C, _, k = weights.shape
    if C != 2:
        raise ValueError("Se requieren dos condiciones.")
    corr = np.full((S, k), np.nan)
    for s in range(S):
        for j in range(k):
            a, b = weights[s, 0, :, j], weights[s, 1, :, j]
            if np.std(a) == 0 or np.std(b) == 0:
                continue
            corr[s, j] = np.corrcoef(a, b)[0, 1]
    return {
        "by_subject": corr.tolist(),
        "mean_signed": np.nanmean(corr, axis=0).tolist(),
        "mean_absolute": np.nanmean(np.abs(corr), axis=0).tolist(),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--results-dir", required=True,
                        help="Carpeta del run original, solo lectura.")
    parser.add_argument("--out-dir", default=DEFAULT_OUT,
                        help=f"Salida independiente (default: {DEFAULT_OUT}).")
    parser.add_argument("--r0", type=int, default=6)
    parser.add_argument("--k", type=int, default=2)
    parser.add_argument("--max-specific", type=int, default=16)
    parser.add_argument("--chunk-cols", type=int, default=20_000,
                        help="Columnas Hankel nivel 2 por bloque (default: 20000).")
    parser.add_argument("--subjects", default=None,
                        help="Subconjunto 1-based separado por comas; default: todos.")
    parser.add_argument("--directions-only", action="store_true",
                        help="Ajustar direcciones sin leer hankel_matrices.npz.")
    parser.add_argument("--no-topo", action="store_true")
    parser.add_argument("--montage", default="standard_1020")
    parser.add_argument("--dpi", type=int, default=150)
    parser.add_argument("--overwrite", action="store_true",
                        help="Permitir reescribir artefactos en --out-dir.")
    args = parser.parse_args(argv)
    t_start = time.time()

    results_dir = Path(args.results_dir).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve()
    if not results_dir.is_dir():
        return _fail(f"No existe --results-dir: {results_dir}")
    try:
        validate_output_dir(results_dir, out_dir)
    except ValueError as exc:
        return _fail(str(exc))
    if args.r0 < 1 or args.k < 1 or args.max_specific < args.k:
        return _fail("Se requiere r0>=1 y 1<=k<=max-specific.")
    if out_dir.exists() and any(out_dir.iterdir()) and not args.overwrite:
        return _fail(
            f"La salida {out_dir} no está vacía. Usa otra carpeta o --overwrite."
        )
    required = ["cdhsa_arrays.npz", "hankel_info.json", "config.json"]
    if not args.directions_only:
        required.append("hankel_matrices.npz")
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
    if C != 2 or len(tasks) != 2:
        return _fail("Este script requiere exactamente dos condiciones.")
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

    out_dir.mkdir(parents=True, exist_ok=True)
    print("=" * 72)
    print("DIRECCIONES CANÓNICAS POCO COMPARTIDAS — ANÁLISIS POST-HOC")
    print("=" * 72)
    print(f"Entrada (solo lectura): {results_dir}")
    print(f"Salida independiente:  {out_dir}")
    print(f"r0={args.r0}, k={args.k}, max_specific={args.max_specific}, L={L}")
    print(f"Sujetos: {subjects}")

    with np.load(results_dir / "cdhsa_arrays.npz", allow_pickle=True) as npz:
        model = fit_canonical_model(
            npz, S=S, C=C, r0=args.r0, k=args.k,
            max_specific=args.max_specific,
        )
    W0 = model["W0"]
    W_selected = model["W_selected"]
    d = W0.shape[0]
    labels = [f"CSD{j + 1}" for j in range(args.k)]
    sigma = model["canonical_correlations"]
    selected_idx = model["selected_indices"]
    Q = float(model["Q_selected"])
    print(f"Q seleccionado (ajuste completo): {Q:.8f}")
    print("Correlaciones canónicas seleccionadas: "
          + ", ".join(f"{labels[j]}={sigma[selected_idx[j]]:.6f}"
                      for j in range(args.k)))
    ortho_error = max(
        float(np.max(np.abs(W.T @ W - np.eye(args.k)))) for W in W_selected
    )
    if ortho_error > 1e-8:
        return _fail(f"Error de ortonormalidad excesivo: {ortho_error:.3e}")

    np.savez_compressed(
        out_dir / "canonical_specific_directions.npz",
        W0=W0,
        W_specific=np.stack(model["W_specific"]),
        lambda_specific=np.stack(model["lambda_specific"]),
        W_canonical=np.stack(model["W_canonical"]),
        W_selected=np.stack(W_selected),
        canonical_correlations=sigma,
        selected_canonical_indices=selected_idx,
        Q_selected=Q,
        residual_rank=model["residual_rank"],
        r0=args.r0, k=args.k, max_specific=args.max_specific,
        tasks=np.asarray(tasks), latent_dim_labels=np.asarray(labels),
        orthogonality_error=ortho_error,
    )

    summary = {
        "analysis": "least_shared_canonical_specific_influence",
        "status": "directions_only" if args.directions_only else "running",
        "input_results_dir": str(results_dir),
        "output_dir": str(out_dir),
        "parameters": {
            "r0": args.r0, "k": args.k, "max_specific": args.max_specific,
            "residual_truncation": "none", "L": L, "depth": depth,
            "chunk_cols": args.chunk_cols, "subjects": subjects,
        },
        "tasks": tasks,
        "mode_labels": labels,
        "canonical_correlations": sigma.tolist(),
        "selected_canonical_indices_zero_based": selected_idx.tolist(),
        "Q_selected_full_fit": Q,
        "orthogonality_error": ortho_error,
        "interpretation_warning": (
            "Ajuste completo para visualización descriptiva; no constituye "
            "validación held-out ni una nueva selección de hiperparámetros."
        ),
    }
    (out_dir / "canonical_specific_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8",
    )
    if args.directions_only:
        summary["status"] = "directions_complete"
        summary["elapsed_seconds"] = time.time() - t_start
        (out_dir / "canonical_specific_summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8",
        )
        print(f"[OK] Direcciones guardadas en {out_dir}")
        return 0

    # Importaciones pesadas solo cuando realmente se proyectarán las Hankel.
    from src.latent_space_extraction.common_mode_analysis import project_common_modes
    from scripts.analyze_channel_influence_taskshuffle import (
        recover_channels_from_level1_hankel,
    )

    n_channels = len(ch_names)
    raw_all = np.full((S, C, n_channels, args.k), np.nan)
    partial_all = np.full_like(raw_all, np.nan)
    cell_records = []
    with np.load(results_dir / "hankel_matrices.npz", allow_pickle=True) as hankel:
        for s in subjects:
            for c in range(C):
                key = f"H_ss{s}_c{c + 1}"
                if key not in hankel.files:
                    return _fail(f"Falta {key} en hankel_matrices.npz.")
                cell_t0 = time.time()
                print(f"  SS{s:02d} — {tasks[c]} ({key})", flush=True)
                H = np.asarray(hankel[key], dtype=np.float64)
                if H.ndim != 2 or H.shape[0] != n_channels * depth:
                    return _fail(
                        f"{key}: shape {H.shape}; se esperaban "
                        f"{n_channels * depth} filas."
                    )
                if H.shape[0] * L != d:
                    return _fail(
                        f"{key}: p*L={H.shape[0] * L} no coincide con d={d}."
                    )
                projections = project_common_modes(
                    H, {"common": W0, "specific": W_selected[c]}, L,
                    chunk_cols=args.chunk_cols,
                )
                Y0 = projections["projections"]["common"]
                Ys = projections["projections"]["specific"]
                X = recover_channels_from_level1_hankel(H, depth)
                del H
                raw_w, raw_corr = raw_channel_influence(X, Ys)
                partial_w, partial_corr, diagnostics = partial_channel_influence(
                    X, Ys, Y0,
                )
                raw_all[s - 1, c] = raw_w
                partial_all[s - 1, c] = partial_w
                cell_dir = out_dir / f"ss{s:02d}" / tasks[c]
                cell_dir.mkdir(parents=True, exist_ok=True)
                common_payload = {
                    "ch_names": np.asarray(ch_names),
                    "latent_dim_labels": np.asarray(labels),
                    "task": tasks[c], "subject": s,
                    "r0": args.r0, "k": args.k,
                    "n_samples": diagnostics["n_samples"],
                }
                np.savez_compressed(
                    cell_dir / "canonical_influence_raw.npz",
                    influence_weights=raw_w, raw_correlations=raw_corr,
                    method=METHOD_RAW, **common_payload,
                )
                np.savez_compressed(
                    cell_dir / "canonical_influence_partial.npz",
                    influence_weights=partial_w, partial_correlations=partial_corr,
                    method=METHOD_PARTIAL,
                    specific_residual_variance_fraction=diagnostics[
                        "specific_residual_variance_fraction"
                    ],
                    **common_payload,
                )
                cell_records.append({
                    "subject": s, "task": tasks[c],
                    "n_samples": diagnostics["n_samples"],
                    "controls_rank": diagnostics["controls_rank"],
                    "specific_residual_variance_fraction": diagnostics[
                        "specific_residual_variance_fraction"
                    ].tolist(),
                    "elapsed_seconds": time.time() - cell_t0,
                })
                del X, Y0, Ys, projections
            if not args.no_topo:
                ss_dir = out_dir / f"ss{s:02d}"
                plot_paired_topoplots(
                    raw_all[s - 1], ch_names, tasks, labels,
                    ss_dir / "paired_raw_topoplots.png",
                    f"SS{s:02d} — influencia cruda | r0={args.r0}, k={args.k}",
                    montage=args.montage, dpi=args.dpi,
                )
                plot_paired_topoplots(
                    partial_all[s - 1], ch_names, tasks, labels,
                    ss_dir / "paired_partial_topoplots.png",
                    f"SS{s:02d} — influencia parcial controlando {args.r0} comunes",
                    montage=args.montage, dpi=args.dpi,
                )

    selected_raw = raw_all[np.asarray(subjects) - 1]
    selected_partial = partial_all[np.asarray(subjects) - 1]
    np.savez_compressed(
        out_dir / "canonical_influence_summary.npz",
        raw_weights=selected_raw, partial_weights=selected_partial,
        subjects=np.asarray(subjects), tasks=np.asarray(tasks),
        ch_names=np.asarray(ch_names), latent_dim_labels=np.asarray(labels),
        Q_selected=Q, canonical_correlations=sigma,
        selected_canonical_indices=selected_idx,
    )
    if not args.no_topo:
        plot_paired_topoplots(
            np.nanmean(selected_raw, axis=0), ch_names, tasks, labels,
            out_dir / "group_average_raw_topoplots.png",
            f"Promedio de {len(subjects)} sujetos — influencia cruda",
            montage=args.montage, dpi=args.dpi,
        )
        plot_paired_topoplots(
            np.nanmean(selected_partial, axis=0), ch_names, tasks, labels,
            out_dir / "group_average_partial_topoplots.png",
            f"Promedio de {len(subjects)} sujetos — controlando {args.r0} comunes",
            montage=args.montage, dpi=args.dpi,
        )

    summary.update({
        "status": "complete",
        "elapsed_seconds": time.time() - t_start,
        "cells": cell_records,
        "raw_task_topography_correlation": _paired_correlations(selected_raw),
        "partial_task_topography_correlation": _paired_correlations(selected_partial),
        "artifacts": {
            "directions": "canonical_specific_directions.npz",
            "influence_arrays": "canonical_influence_summary.npz",
            "group_raw": None if args.no_topo else "group_average_raw_topoplots.png",
            "group_partial": None if args.no_topo else "group_average_partial_topoplots.png",
        },
    })
    (out_dir / "canonical_specific_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8",
    )
    readme = f"""DIRECCIONES CANÓNICAS POCO COMPARTIDAS — RESULTADOS POST-HOC
============================================================

Entrada (solo lectura): {results_dir}
Salida independiente:   {out_dir}

Parámetros: r0={args.r0}, k={args.k}, max_specific={args.max_specific},
sin truncamiento residual adicional. CSD1 es la dirección canónica menos
compartida; CSD2 la siguiente (si k=2).

No se repitió preprocesado, construcción de Hankel, A6, Step D, LOSO ni
permutaciones. El ajuste con todos los sujetos es para visualización
descriptiva, no evidencia held-out.

Archivos principales
--------------------
canonical_specific_directions.npz   W0, modos completos, CSD y sigma.
canonical_influence_summary.npz    Pesos crudos/parciales de los sujetos.
canonical_specific_summary.json    Metadatos y diagnósticos numéricos.
ssNN/paired_raw_topoplots.png      EC/MA emparejadas, correlación cruda.
ssNN/paired_partial_topoplots.png  EC/MA controlando los {args.r0} comunes.
ssNN/TAREA/canonical_influence_*.npz  Pesos y correlaciones por grabación.
group_average_*_topoplots.png      Promedios de los sujetos analizados.

Métrica parcial
---------------
Se alinean canales y series latentes con el mismo segmento centrado de la
métrica original. Canal y CSD se residualizan por separado respecto de las
series de los {args.r0} modos comunes y después se calcula Pearson entre
residuos. Los pesos mostrados se normalizan por máximo absoluto por modo;
las correlaciones sin normalizar también están en los NPZ por celda.

La correlación parcial controla la actividad común modelada; no elimina
por sí sola conducción de volumen ni todas las fuentes de referencia.
"""
    (out_dir / "README.txt").write_text(readme, encoding="utf-8")
    print("=" * 72)
    print(f"[OK] Análisis completo en {(time.time() - t_start) / 60:.1f} min")
    print(f"[OK] Salida: {out_dir}")
    print(f"[OK] Resumen: {out_dir / 'canonical_specific_summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
