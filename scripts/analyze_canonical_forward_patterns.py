#!/usr/bin/env python3
"""Patrones espaciales multivariantes de direcciones canónicas CD-HSA.

Análisis POST-HOC. No repite preprocesado, construcción de Hankel, A6, Step D,
LOSO ni permutaciones. Reutiliza las direcciones obtenidas por
``analyze_canonical_specific_influence.py`` y las Hankel guardadas.

A diferencia de las correlaciones canal--modo por separado, ajusta conjuntamente

    X(t) = A Y(t) + error,

con los seis modos comunes y los 16 modos específicos canónicos. Las columnas
de A son patrones de activación por una desviación estándar de cada modo,
controlando los demás modos modelados. Ridge se selecciona por validación
cruzada con bloques temporales contiguos; centrado y escala se estiman solo
en el entrenamiento de cada fold.

``--loso-specific`` repite el ajuste específico/canónico excluyendo cada sujeto,
con W0 fijo. Es un análisis de SENSIBILIDAD, no validación completamente
held-out: el pool común R__W guardado fue ajustado con todos los sujetos.

Salida predeterminada: ``results/test_retest_gedai_forward_patterns``.

Uso desde la raíz del repo::

    python scripts/analyze_canonical_forward_patterns.py \
        --results-dir results/test_retest_gedai_super_subject \
        --loso-specific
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

from scripts.analyze_canonical_specific_influence import (  # noqa: E402
    _local_basis,
    least_shared_canonical,
    orthogonalize_residual,
    plot_paired_topoplots,
    pool_leading_directions,
    validate_output_dir,
)

DEFAULT_OUT = "results/test_retest_gedai_forward_patterns"
DEFAULT_DIRECTIONS = (
    "results/test_retest_gedai_canonical_specific/"
    "canonical_specific_directions.npz"
)
DEFAULT_CORRELATION_SUMMARY = (
    "results/test_retest_gedai_canonical_specific/"
    "canonical_influence_summary.npz"
)
DEFAULT_ALPHAS = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0)


def _fail(message: str) -> int:
    print(f"[ERROR] {message}", file=sys.stderr)
    return 1


def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.std() <= np.finfo(float).eps or b.std() <= np.finfo(float).eps:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def normalize_columns(A: np.ndarray) -> np.ndarray:
    scale = np.max(np.abs(A), axis=0, keepdims=True)
    scale[scale == 0.0] = 1.0
    return A / scale


def _block_moments(
    X: np.ndarray, Y: np.ndarray, indices: np.ndarray,
) -> dict[str, np.ndarray | int]:
    xb, yb = X[indices], Y[indices]
    return {
        "n": len(indices), "sx": xb.sum(axis=0), "sy": yb.sum(axis=0),
        "xx": np.sum(xb * xb, axis=0), "xy": xb.T @ yb,
        "yy": yb.T @ yb,
    }


def _sum_moments(blocks: list[dict]) -> dict[str, np.ndarray | int]:
    return {
        key: sum(int(block[key]) for block in blocks)
        if key == "n" else sum(block[key] for block in blocks)
        for key in ("n", "sx", "sy", "xx", "xy", "yy")
    }


def _centered_moments(M: dict) -> tuple[np.ndarray, ...]:
    n = int(M["n"])
    mx, my = M["sx"] / n, M["sy"] / n
    xx = M["xx"] / n - mx * mx
    B = M["xy"] / n - np.outer(mx, my)
    C = M["yy"] / n - np.outer(my, my)
    return mx, my, xx, B, C


def _validation_moments(
    V: dict, mx: np.ndarray, my: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Momentos de validación usando medias del entrenamiento."""
    n = int(V["n"])
    vx, vy = V["sx"] / n, V["sy"] / n
    xx = V["xx"] / n - 2.0 * mx * vx + mx * mx
    B = (
        V["xy"] / n - np.outer(vx, my) - np.outer(mx, vy)
        + np.outer(mx, my)
    )
    C = (
        V["yy"] / n - np.outer(vy, my) - np.outer(my, vy)
        + np.outer(my, my)
    )
    return xx, B, C


def _ridge_from_moments(
    B: np.ndarray, C: np.ndarray, alpha: float,
) -> np.ndarray:
    """A (canales x modos) para X = A Y, con B=X Y^T/n y C=Y Y^T/n."""
    return np.linalg.solve(C + alpha * np.eye(C.shape[0]), B.T).T


def _mean_mse(
    A: np.ndarray, xx: np.ndarray, B: np.ndarray, C: np.ndarray,
) -> float:
    per_channel = xx - 2.0 * np.sum(A * B, axis=1)
    per_channel += np.sum((A @ C) * A, axis=1)
    return float(np.mean(per_channel))


def fit_forward_model(
    X: np.ndarray, Y: np.ndarray, alphas=DEFAULT_ALPHAS, n_blocks: int = 5,
) -> dict:
    """Ajuste X=A Y con Y estandarizado y ridge por bloques temporales.

    X tiene forma (muestras, canales), Y (muestras, modos). En cada fold,
    medias y desviaciones de X/Y proceden exclusivamente del entrenamiento.
    A se devuelve en unidades de canal por desviación estándar del modo.
    """
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    if X.ndim != 2 or Y.ndim != 2 or X.shape[0] != Y.shape[0]:
        raise ValueError("X e Y deben ser matrices con el mismo número de muestras.")
    n = X.shape[0]
    if n_blocks < 2 or n < 4 * n_blocks:
        raise ValueError("Se requieren n_blocks>=2 y al menos 4 muestras por bloque.")
    alphas = np.asarray(list(alphas), dtype=float)
    if alphas.ndim != 1 or len(alphas) == 0 or np.any(alphas <= 0):
        raise ValueError("Todos los valores ridge deben ser positivos.")

    blocks = [
        _block_moments(X, Y, idx)
        for idx in np.array_split(np.arange(n), n_blocks)
    ]
    total = _sum_moments(blocks)
    cv_mse = np.zeros(len(alphas), dtype=float)
    cv_baseline = 0.0
    for v in blocks:
        train = _sum_moments([b for b in blocks if b is not v])
        mx, my, _, Btr, Ctr = _centered_moments(train)
        sd = np.sqrt(np.maximum(np.diag(Ctr), 0.0))
        if np.any(sd <= np.finfo(float).eps):
            raise ValueError("Un modo tiene varianza nula en un fold de entrenamiento.")
        xxv, Bv, Cv = _validation_moments(v, mx, my)
        cv_baseline += int(v["n"]) * float(np.mean(xxv))
        Ctr = Ctr / np.outer(sd, sd)
        Btr = Btr / sd[None, :]
        Cv = Cv / np.outer(sd, sd)
        Bv = Bv / sd[None, :]
        for j, alpha in enumerate(alphas):
            A = _ridge_from_moments(Btr, Ctr, float(alpha))
            cv_mse[j] += int(v["n"]) * _mean_mse(A, xxv, Bv, Cv)
    cv_mse /= n
    cv_baseline /= n
    best = int(np.argmin(cv_mse))
    alpha = float(alphas[best])

    _, _, xx, B, C = _centered_moments(total)
    sd = np.sqrt(np.maximum(np.diag(C), 0.0))
    if np.any(sd <= np.finfo(float).eps):
        raise ValueError("Un modo tiene varianza nula en la grabación.")
    B = B / sd[None, :]
    C = C / np.outer(sd, sd)
    A = _ridge_from_moments(B, C, alpha)
    baseline = float(np.mean(xx))
    cv_r2 = 1.0 - float(cv_mse[best]) / max(cv_baseline, np.finfo(float).tiny)
    return {
        "patterns": A,
        "alpha": alpha,
        "cv_mse": float(cv_mse[best]),
        "cv_baseline": float(cv_baseline),
        "cv_r2": cv_r2,
        "in_sample_r2": 1.0 - _mean_mse(A, xx, B, C) / max(
            baseline, np.finfo(float).tiny
        ),
        "cv_mse_by_alpha": cv_mse,
        "alphas": alphas,
        "mode_sd": sd,
    }


def fit_specific_given_common(
    npz, W0: np.ndarray, subjects: list[int], C: int, k: int,
    max_specific: int,
) -> dict:
    """Reajusta específicos/canónicos para subjects 0-based, con W0 fijo."""
    residual = {c: [] for c in range(C)}
    for s in subjects:
        for c in range(C):
            U = _local_basis(npz, s, c)
            if U.shape[0] != W0.shape[0]:
                raise ValueError(f"Dimensión incompatible en R__U__{s}__{c}.")
            residual[c].append(orthogonalize_residual(U, W0))
    W_specific = []
    for c in range(C):
        Wc, _ = pool_leading_directions(residual[c], max_specific)
        W_specific.append(Wc)
    return least_shared_canonical(W_specific, k)


def align_selected_signs(W: np.ndarray, reference: np.ndarray, selected: np.ndarray) -> np.ndarray:
    """Alinea signos de CSD a una referencia sin cambiar los subespacios."""
    W = np.array(W, dtype=np.float64, copy=True)
    for c in range(W.shape[0]):
        for idx in selected:
            if np.dot(W[c, :, idx], reference[c, :, idx]) < 0.0:
                W[c, :, idx] *= -1.0
    return W


def task_topography_correlations(weights: np.ndarray) -> dict:
    S, C, _, k = weights.shape
    if C != 2:
        raise ValueError("Se requieren dos condiciones.")
    corr = np.full((S, k), np.nan)
    for s in range(S):
        for j in range(k):
            corr[s, j] = _safe_corr(weights[s, 0, :, j], weights[s, 1, :, j])
    return {
        "by_subject_signed": corr.tolist(),
        "mean_signed": np.nanmean(corr, axis=0).tolist(),
        "mean_absolute": np.nanmean(np.abs(corr), axis=0).tolist(),
        "median_absolute": np.nanmedian(np.abs(corr), axis=0).tolist(),
        "n_absolute_gt_0_8": np.sum(np.abs(corr) > 0.8, axis=0).tolist(),
    }


def _mean_abs_corr(A: np.ndarray, B: np.ndarray) -> dict:
    S, C, _, k = A.shape
    out = np.full((S, C, k), np.nan)
    for s in range(S):
        for c in range(C):
            for j in range(k):
                out[s, c, j] = _safe_corr(A[s, c, :, j], B[s, c, :, j])
    return {
        "mean_absolute": np.nanmean(np.abs(out), axis=0).tolist(),
        "median_absolute": np.nanmedian(np.abs(out), axis=0).tolist(),
        "by_subject_condition_signed": out.tolist(),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--results-dir", required=True,
                        help="Run original con Hankel; solo lectura.")
    parser.add_argument("--directions-npz", default=DEFAULT_DIRECTIONS,
                        help="Direcciones del análisis canónico previo.")
    parser.add_argument("--correlation-summary", default=DEFAULT_CORRELATION_SUMMARY,
                        help="Resumen previo para comparación; opcional si no existe.")
    parser.add_argument("--out-dir", default=DEFAULT_OUT)
    parser.add_argument("--subjects", default=None,
                        help="Subconjunto 1-based separado por comas; default: todos.")
    parser.add_argument("--loso-specific", action="store_true",
                        help="Sensibilidad dejando fuera cada sujeto, con W0 fijo.")
    parser.add_argument("--alphas", default=",".join(str(x) for x in DEFAULT_ALPHAS),
                        help="Valores ridge separados por comas.")
    parser.add_argument("--cv-blocks", type=int, default=5)
    parser.add_argument("--chunk-cols", type=int, default=20_000)
    parser.add_argument("--no-topo", action="store_true")
    parser.add_argument("--montage", default="standard_1020")
    parser.add_argument("--dpi", type=int, default=150)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    t0 = time.time()

    results_dir = Path(args.results_dir).expanduser().resolve()
    directions_path = Path(args.directions_npz).expanduser().resolve()
    correlation_path = Path(args.correlation_summary).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve()
    if not results_dir.is_dir():
        return _fail(f"No existe --results-dir: {results_dir}")
    if not directions_path.is_file():
        return _fail(f"No existe --directions-npz: {directions_path}")
    try:
        validate_output_dir(results_dir, out_dir)
        validate_output_dir(directions_path.parent, out_dir)
        alphas = tuple(float(x) for x in args.alphas.split(","))
        if not alphas or any(x <= 0 for x in alphas):
            raise ValueError("Los valores --alphas deben ser positivos.")
    except ValueError as exc:
        return _fail(str(exc))
    if out_dir.exists() and any(out_dir.iterdir()) and not args.overwrite:
        return _fail(f"La salida {out_dir} no está vacía. Usa otra carpeta o --overwrite.")
    required = ["hankel_info.json", "config.json", "hankel_matrices.npz"]
    if args.loso_specific:
        required.append("cdhsa_arrays.npz")
    missing = [name for name in required if not (results_dir / name).exists()]
    if missing:
        return _fail(f"Faltan en {results_dir}: {', '.join(missing)}")

    hankel_info = json.loads((results_dir / "hankel_info.json").read_text())
    S, C = int(hankel_info["S"]), int(hankel_info["C"])
    tasks = [str(x) for x in hankel_info["tasks"]]
    ch_names = [str(x) for x in hankel_info["global_channels"]]
    depth = int(hankel_info["depth_common"])
    if C != 2:
        return _fail("Se requieren exactamente dos condiciones.")
    if args.subjects:
        try:
            subjects = sorted({int(x) for x in args.subjects.split(",")})
        except ValueError:
            return _fail("--subjects debe ser una lista como 1,10,20.")
        if not subjects or subjects[0] < 1 or subjects[-1] > S:
            return _fail(f"--subjects fuera del rango 1..{S}.")
    else:
        subjects = list(range(1, S + 1))

    with np.load(directions_path, allow_pickle=True) as z:
        W0 = np.asarray(z["W0"], dtype=np.float64)
        W_reference = np.asarray(z["W_canonical"], dtype=np.float64)
        selected_idx = np.asarray(z["selected_canonical_indices"], dtype=int)
        reference_tasks = [str(x) for x in z["tasks"]]
        r0 = int(z["r0"])
        k = int(z["k"])
        max_specific = int(z["max_specific"])
        canonical_correlations = np.asarray(z["canonical_correlations"], dtype=float)
        Q_selected = float(z["Q_selected"])
    d = W0.shape[0]
    if W0.shape != (d, r0) or W_reference.shape != (2, d, max_specific):
        return _fail("Shapes incompatibles en las direcciones de referencia.")
    if selected_idx.shape != (k,) or reference_tasks != tasks:
        return _fail("Las direcciones no coinciden con tareas o k del análisis actual.")

    labels = [f"CSD{j + 1}" for j in range(k)]
    mode_labels = [f"CM{j + 1}" for j in range(r0)] + [
        f"CAN{j + 1:02d}" for j in range(max_specific)
    ]
    selected_columns = r0 + selected_idx
    n_channels = len(ch_names)
    full_weights = np.full((S, C, n_channels, k), np.nan)
    full_selected_raw = np.full_like(full_weights, np.nan)
    full_all_patterns = np.full((S, C, n_channels, r0 + max_specific), np.nan)
    full_alpha = np.full((S, C), np.nan)
    full_cv_r2 = np.full((S, C), np.nan)
    full_insample_r2 = np.full((S, C), np.nan)
    full_mode_sd = np.full((S, C, r0 + max_specific), np.nan)
    records = []

    loso_weights = np.full_like(full_weights, np.nan) if args.loso_specific else None
    loso_selected_raw = np.full_like(full_weights, np.nan) if args.loso_specific else None
    loso_alpha = np.full((S, C), np.nan) if args.loso_specific else None
    loso_cv_r2 = np.full((S, C), np.nan) if args.loso_specific else None
    loso_mode_sd = (
        np.full((S, C, r0 + max_specific), np.nan) if args.loso_specific else None
    )
    loso_Q = np.full(S, np.nan) if args.loso_specific else None
    loso_principal_cosines = (
        np.full((S, C, k), np.nan) if args.loso_specific else None
    )
    loso_records = []

    from src.latent_space_extraction.common_mode_analysis import project_common_modes
    from scripts.analyze_channel_influence_taskshuffle import (
        recover_channels_from_level1_hankel,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    print("=" * 72)
    print("PATRONES ESPACIALES MULTIVARIANTES — POST-HOC")
    print("=" * 72)
    print(f"Hankel de entrada: {results_dir}")
    print(f"Direcciones:       {directions_path}")
    print(f"Salida:            {out_dir}")
    print(f"r0={r0}, específicos={max_specific}, k={k}, bloques CV={args.cv_blocks}")
    print(f"Sujetos: {subjects}; sensibilidad LOSO específica={args.loso_specific}")

    arrays_context = (
        np.load(results_dir / "cdhsa_arrays.npz", allow_pickle=True)
        if args.loso_specific else None
    )
    try:
        with np.load(results_dir / "hankel_matrices.npz", allow_pickle=True) as hankel:
            for s in subjects:
                if args.loso_specific:
                    fold = fit_specific_given_common(
                        arrays_context, W0, [i for i in range(S) if i != s - 1],
                        C, k, max_specific,
                    )
                    W_fold = align_selected_signs(
                        np.stack(fold["W_canonical"]), W_reference, selected_idx,
                    )
                    loso_Q[s - 1] = fold["Q_selected"]
                    for c in range(C):
                        ref_sel = W_reference[c][:, selected_idx]
                        fold_sel = W_fold[c][:, selected_idx]
                        loso_principal_cosines[s - 1, c] = np.linalg.svd(
                            ref_sel.T @ fold_sel, compute_uv=False,
                        )
                    print(f"  SS{s:02d}: reajuste específico sin el sujeto; "
                          f"Q={fold['Q_selected']:.6f}", flush=True)
                for c in range(C):
                    key = f"H_ss{s}_c{c + 1}"
                    if key not in hankel.files:
                        return _fail(f"Falta {key} en hankel_matrices.npz.")
                    cell_t0 = time.time()
                    H = np.asarray(hankel[key], dtype=np.float64)
                    if H.ndim != 2 or H.shape[0] != n_channels * depth:
                        return _fail(f"Shape Hankel incompatible en {key}: {H.shape}.")
                    if d % H.shape[0] != 0:
                        return _fail(f"d={d} no es divisible por p={H.shape[0]} en {key}.")
                    L = d // H.shape[0]
                    projected = project_common_modes(
                        H, {"common": W0, "specific": W_reference[c]}, L,
                        chunk_cols=args.chunk_cols,
                    )
                    Y0 = projected["projections"]["common"]
                    Ys = projected["projections"]["specific"]
                    Y = np.concatenate([Y0, Ys], axis=0).T
                    Xh = recover_channels_from_level1_hankel(H, depth)
                    n_samples = Y.shape[0]
                    if n_samples > Xh.shape[1]:
                        return _fail(f"Serie latente más larga que canales en {key}.")
                    offset = (Xh.shape[1] - n_samples) // 2
                    X = Xh[:, offset:offset + n_samples].T
                    fit = fit_forward_model(X, Y, alphas, args.cv_blocks)
                    A = fit["patterns"]
                    full_all_patterns[s - 1, c] = A
                    full_selected_raw[s - 1, c] = A[:, selected_columns]
                    full_weights[s - 1, c] = normalize_columns(A[:, selected_columns])
                    full_alpha[s - 1, c] = fit["alpha"]
                    full_cv_r2[s - 1, c] = fit["cv_r2"]
                    full_insample_r2[s - 1, c] = fit["in_sample_r2"]
                    full_mode_sd[s - 1, c] = fit["mode_sd"]
                    cell_dir = out_dir / f"ss{s:02d}" / tasks[c]
                    cell_dir.mkdir(parents=True, exist_ok=True)
                    payload = {
                        "ch_names": np.asarray(ch_names), "mode_labels": np.asarray(mode_labels),
                        "latent_dim_labels": np.asarray(labels),
                        "selected_canonical_indices": selected_idx,
                        "subject": s, "task": tasks[c], "r0": r0, "k": k,
                        "channel_segment_offset": offset, "n_samples": n_samples,
                    }
                    np.savez_compressed(
                        cell_dir / "canonical_forward_patterns.npz",
                        activation_patterns_per_sd=A,
                        selected_patterns_per_sd=A[:, selected_columns],
                        selected_patterns_maxabs=normalize_columns(A[:, selected_columns]),
                        ridge_alpha=fit["alpha"], cv_r2=fit["cv_r2"],
                        in_sample_r2=fit["in_sample_r2"], mode_sd=fit["mode_sd"],
                        cv_baseline=fit["cv_baseline"],
                        cv_mse_by_alpha=fit["cv_mse_by_alpha"], alphas=fit["alphas"],
                        **payload,
                    )
                    records.append({
                        "subject": s, "task": tasks[c], "ridge_alpha": fit["alpha"],
                        "cv_r2": fit["cv_r2"], "in_sample_r2": fit["in_sample_r2"],
                        "n_samples": n_samples, "elapsed_seconds": time.time() - cell_t0,
                    })
                    print(f"    {tasks[c]}: alpha={fit['alpha']:g}, "
                          f"CV R2={fit['cv_r2']:.4f}", flush=True)

                    if args.loso_specific:
                        fold_proj = project_common_modes(
                            H, {"common": W0, "specific": W_fold[c]}, L,
                            chunk_cols=args.chunk_cols,
                        )
                        Yf = np.concatenate([
                            fold_proj["projections"]["common"],
                            fold_proj["projections"]["specific"],
                        ], axis=0).T
                        fold_fit = fit_forward_model(X, Yf, alphas, args.cv_blocks)
                        Af = fold_fit["patterns"][:, selected_columns]
                        loso_selected_raw[s - 1, c] = Af
                        loso_weights[s - 1, c] = normalize_columns(Af)
                        loso_alpha[s - 1, c] = fold_fit["alpha"]
                        loso_cv_r2[s - 1, c] = fold_fit["cv_r2"]
                        loso_mode_sd[s - 1, c] = fold_fit["mode_sd"]
                        loso_records.append({
                            "subject": s, "task": tasks[c],
                            "ridge_alpha": fold_fit["alpha"], "cv_r2": fold_fit["cv_r2"],
                        })
                        del fold_proj, Yf, fold_fit, Af
                    del H, projected, Y0, Ys, Y, Xh, X, fit, A
                if not args.no_topo:
                    plot_paired_topoplots(
                        full_weights[s - 1], ch_names, tasks, labels,
                        out_dir / f"ss{s:02d}" / "paired_forward_topoplots.png",
                        f"SS{s:02d} — patrones directos multivariantes",
                        montage=args.montage, dpi=args.dpi,
                    )
    finally:
        if arrays_context is not None:
            arrays_context.close()

    selected = np.asarray(subjects) - 1
    selected_weights = full_weights[selected]
    selected_raw = full_selected_raw[selected]
    np.savez_compressed(
        out_dir / "canonical_forward_patterns.npz",
        selected_patterns_maxabs=selected_weights,
        selected_patterns_per_sd=selected_raw,
        all_activation_patterns_per_sd=full_all_patterns[selected],
        ridge_alpha=full_alpha[selected], cv_r2=full_cv_r2[selected],
        in_sample_r2=full_insample_r2[selected], mode_sd=full_mode_sd[selected],
        subjects=np.asarray(subjects), tasks=np.asarray(tasks),
        ch_names=np.asarray(ch_names), latent_dim_labels=np.asarray(labels),
        mode_labels=np.asarray(mode_labels),
        selected_canonical_indices=selected_idx,
        canonical_correlations=canonical_correlations, Q_selected=Q_selected,
        r0=r0, k=k, max_specific=max_specific,
    )

    if not args.no_topo:
        plot_paired_topoplots(
            np.nanmean(selected_weights, axis=0), ch_names, tasks, labels,
            out_dir / "group_average_forward_topoplots.png",
            f"Promedio de {len(subjects)} sujetos — patrones directos multivariantes",
            montage=args.montage, dpi=args.dpi,
        )

    summary = {
        "analysis": "multivariate_canonical_forward_patterns",
        "status": "complete",
        "input_results_dir": str(results_dir),
        "directions_npz": str(directions_path),
        "output_dir": str(out_dir),
        "parameters": {
            "r0": r0, "max_specific": max_specific, "k": k,
            "subjects": subjects, "alphas": list(alphas),
            "cv_blocks": args.cv_blocks, "chunk_cols": args.chunk_cols,
            "loso_specific_sensitivity": args.loso_specific,
        },
        "tasks": tasks,
        "mode_labels": labels,
        "canonical_correlations": canonical_correlations.tolist(),
        "Q_selected_full_fit": Q_selected,
        "method": {
            "model": "X = A Y + error; Y = [common, all canonical specific modes]",
            "coefficient_units": "channel units per one SD of latent mode",
            "normalization_for_topography": "maxabs per mode",
            "ridge_selection": "contiguous temporal blocks; train-only centering/scaling",
            "channel_alignment": (
                "Centered segment with offset floor((n_channel-n_latent)/2), "
                "matching the pairwise influence metric."
            ),
            "scope": (
                "Patterns conditional on the modeled common+specific latent set; "
                "not a biophysical source-localization solution."
            ),
        },
        "cells": records,
        "forward_task_topography_correlation": task_topography_correlations(selected_weights),
        "ridge_alpha_by_subject_condition": full_alpha[selected].tolist(),
        "cv_r2_by_subject_condition": full_cv_r2[selected].tolist(),
        "mean_cv_r2": np.nanmean(full_cv_r2[selected], axis=0).tolist(),
        "mean_in_sample_r2": np.nanmean(full_insample_r2[selected], axis=0).tolist(),
        "elapsed_seconds": time.time() - t0,
        "interpretation_warning": (
            "Full-fit descriptive spatial patterns. They are not evidence of "
            "condition decoding or independent held-out generalization."
        ),
        "artifacts": {
            "patterns": "canonical_forward_patterns.npz",
            "group_topography": None if args.no_topo else "group_average_forward_topoplots.png",
            "sensitivity": "canonical_forward_sensitivity.npz" if args.loso_specific else None,
        },
    }

    if correlation_path.is_file():
        with np.load(correlation_path, allow_pickle=True) as z:
            previous_subjects = [int(x) for x in z["subjects"]]
            if all(s in previous_subjects for s in subjects):
                previous_indices = [previous_subjects.index(s) for s in subjects]
                previous = {
                    "raw_pairwise": task_topography_correlations(
                        np.asarray(z["raw_weights"])[previous_indices]
                    ),
                    "partial_pairwise": task_topography_correlations(
                        np.asarray(z["partial_weights"])[previous_indices]
                    ),
                }
                summary["previous_pairwise_correlation_comparison"] = previous
            else:
                summary["previous_pairwise_correlation_comparison"] = {
                    "warning": "Subjects do not match; comparison omitted."
                }

    if args.loso_specific:
        selected_loso = loso_weights[selected]
        full_vs_loso = _mean_abs_corr(selected_weights, selected_loso)
        principal = loso_principal_cosines[selected]
        np.savez_compressed(
            out_dir / "canonical_forward_sensitivity.npz",
            selected_patterns_maxabs=selected_loso,
            selected_patterns_per_sd=loso_selected_raw[selected],
            ridge_alpha=loso_alpha[selected], cv_r2=loso_cv_r2[selected],
            mode_sd=loso_mode_sd[selected],
            Q_selected_without_subject=loso_Q[selected],
            selected_subspace_principal_cosines=principal,
            full_vs_loso_pattern_correlation=np.asarray(
                full_vs_loso["by_subject_condition_signed"], dtype=float,
            ),
            subjects=np.asarray(subjects), tasks=np.asarray(tasks),
            ch_names=np.asarray(ch_names), latent_dim_labels=np.asarray(labels),
        )
        summary["specific_loso_sensitivity"] = {
            "scope": (
                "Specific/canonical directions refitted without each subject; "
                "W0 remains fixed from the all-subject R__W pool."
            ),
            "validation_warning": (
                "Sensitivity analysis only, not fully subject-held-out validation."
            ),
            "task_topography_correlation": task_topography_correlations(selected_loso),
            "full_vs_sensitivity_pattern_correlation": full_vs_loso,
            "selected_subspace_principal_cosines": {
                "mean": np.nanmean(principal, axis=0).tolist(),
                "min": np.nanmin(principal, axis=0).tolist(),
            },
            "mean_cv_r2": np.nanmean(loso_cv_r2[selected], axis=0).tolist(),
            "cells": loso_records,
        }

    (out_dir / "canonical_forward_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8",
    )
    readme = f"""PATRONES ESPACIALES MULTIVARIANTES — POST-HOC
============================================

Entrada Hankel (solo lectura): {results_dir}
Direcciones (solo lectura):    {directions_path}
Salida independiente:          {out_dir}

Modelo: X = A Y + error, con {r0} modos comunes y {max_specific}
específicos canónicos simultáneamente. A está en unidades de canal por
una desviación estándar del modo. Ridge se selecciona con {args.cv_blocks}
bloques temporales; medias y escalas se estiman en el entrenamiento.

CSD1/CSD2 son las columnas seleccionadas del ajuste conjunto. Los topoplots
usan normalización maxabs por modo; los NPZ conservan también las escalas y
mode_sd permite recuperar coeficientes por unidad latente original (A/mode_sd).

No se repitió preprocesado, Hankel, A6, Step D ni validación de tarea.
Los patrones del ajuste completo son descriptivos y no sustituyen la
inferencia held-out. Controlan los demás modos modelados, pero no constituyen
localización de fuentes ni eliminan por sí solos conducción de volumen.

--loso-specific: {args.loso_specific}. Si está activo, reajusta específicos y
correlaciones canónicas excluyendo cada sujeto con W0 fijo. Es sensibilidad,
no validación completamente independiente, porque R__W usó todos los sujetos.

Archivos principales
--------------------
canonical_forward_summary.json       Métricas, comparación y diagnósticos.
canonical_forward_patterns.npz       Patrones completos y seleccionados.
canonical_forward_sensitivity.npz    Resultados de sensibilidad, si se pidió.
group_average_forward_topoplots.png  Promedio EC/MA de CSD1 y CSD2.
ssNN/paired_forward_topoplots.png    Patrones por sujeto.
ssNN/TAREA/canonical_forward_patterns.npz  Ajuste completo por grabación.
"""
    (out_dir / "README.txt").write_text(readme, encoding="utf-8")
    print("=" * 72)
    print(f"[OK] Análisis completo en {(time.time() - t0) / 60:.1f} min")
    print(f"[OK] Resumen: {out_dir / 'canonical_forward_summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
