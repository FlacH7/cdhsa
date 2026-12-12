#!/usr/bin/env python3
"""Validación post-hoc de patrones directos canónicos CD-HSA.

No repite preprocesado, construcción de Hankel, A6, Step D, LOSO ni
permutaciones. Reutiliza Hankel, direcciones canónicas y el ajuste directo
guardados por los dos análisis anteriores.

Dos controles sobre cada grabación:

1. SPLIT-HALF TEMPORAL. Divide cada pliegue temporal en dos segmentos
   contiguos y alterna su asignación para formar dos mitades que cubren toda
   la grabación y equilibran los segmentos iniciales y finales. Ajusta
   X=A Y por separado en cada mitad con el alpha del análisis directo previo.
   Compara A entre mitades de la misma condición y entre las cuatro parejas
   EC--MA. Las direcciones latentes permanecen fijas.

2. ABLACIÓN. Compara el modelo completo con modelos reajustados sin CSD1,
   sin CSD2 y sin ambas. Todos usan los mismos pliegues, centrado/escala solo
   con entrenamiento y selección ridge por CV. Como referencia, repite la
   ablación por pares sobre las otras 14 direcciones canónicas específicas.

Los momentos por bloques se calculan una sola vez por grabación. Las ablaciones
solo seleccionan submatrices: no vuelven a proyectar Hankel ni recorren todas
las muestras para cada par.

Salida predeterminada: ``results/test_retest_gedai_forward_validation``.
"""
from __future__ import annotations

import argparse
import itertools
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
    DEFAULT_DIRECTIONS,
    _block_moments,
    _centered_moments,
    _mean_mse,
    _ridge_from_moments,
    _safe_corr,
    _sum_moments,
    _validation_moments,
)
from scripts.analyze_canonical_specific_influence import (  # noqa: E402
    validate_output_dir,
)

DEFAULT_OUT = "results/test_retest_gedai_forward_validation"
DEFAULT_FORWARD = (
    "results/test_retest_gedai_forward_patterns/"
    "canonical_forward_patterns.npz"
)
ABLATION_LABELS = ("without_CSD1", "without_CSD2", "without_CSD1_CSD2")


def _fail(message: str) -> int:
    print(f"[ERROR] {message}", file=sys.stderr)
    return 1


def _as_alphas(values) -> np.ndarray:
    alphas = np.asarray(list(values), dtype=float)
    if alphas.ndim != 1 or len(alphas) == 0 or np.any(alphas <= 0):
        raise ValueError("Todos los valores ridge deben ser positivos.")
    return alphas


def subset_block_moments(blocks: list[dict], columns) -> list[dict]:
    """Selecciona modos de momentos ya calculados, sin tocar las muestras."""
    columns = np.asarray(columns, dtype=int)
    if columns.ndim != 1 or len(columns) == 0:
        raise ValueError("Se requiere al menos una columna latente.")
    out = []
    for block in blocks:
        if (
            np.any(columns < 0)
            or np.any(columns >= block["sy"].shape[0])
            or len(np.unique(columns)) != len(columns)
        ):
            raise ValueError("Columnas latentes inválidas o repetidas.")
        out.append({
            "n": int(block["n"]),
            "sx": block["sx"],
            "sy": block["sy"][columns],
            "xx": block["xx"],
            "xy": block["xy"][:, columns],
            "yy": block["yy"][np.ix_(columns, columns)],
        })
    return out


def combine_adjacent_blocks(fine_blocks: list[dict]) -> list[dict]:
    """Convierte 2q bloques finos en q pliegues CV de dos bloques."""
    if len(fine_blocks) < 4 or len(fine_blocks) % 2:
        raise ValueError("Se requiere un número par de bloques, al menos cuatro.")
    return [
        _sum_moments(fine_blocks[i:i + 2])
        for i in range(0, len(fine_blocks), 2)
    ]


def temporal_moment_blocks(X: np.ndarray, Y: np.ndarray, n_cv: int) -> tuple[list[dict], list[dict]]:
    """Divide cada pliegue CV original en dos mitades alternables.

    Agrupando las dos partes se reproduce exactamente np.array_split(n, n_cv),
    incluso cuando n no es divisible entre n_cv. Así split-half y ablación
    comparten momentos sin cambiar los pliegues del análisis directo previo.
    """
    if n_cv < 2 or X.shape[0] != Y.shape[0] or X.shape[0] < 4 * n_cv:
        raise ValueError("Muestras o número de pliegues inválidos.")
    fine_blocks, cv_blocks = [], []
    for fold in np.array_split(np.arange(X.shape[0]), n_cv):
        pair = [
            _block_moments(X, Y, part)
            for part in np.array_split(fold, 2)
        ]
        fine_blocks.extend(pair)
        cv_blocks.append(_sum_moments(pair))
    return fine_blocks, cv_blocks


def split_half_block_groups(fine_blocks: list[dict]) -> list[list[dict]]:
    """Reparte segmentos por pliegue alternando su orden temporal.

    En pliegues pares, el segmento inicial va a la mitad 0 y el final a la 1;
    en impares se invierte. Ambas mitades cubren toda la grabación y reciben
    el mismo número aproximado de segmentos iniciales y finales.
    """
    if len(fine_blocks) < 4 or len(fine_blocks) % 2:
        raise ValueError("Se requiere un número par de bloques, al menos cuatro.")
    groups = [[], []]
    for fold in range(len(fine_blocks) // 2):
        first, second = fine_blocks[2 * fold:2 * fold + 2]
        if fold % 2 == 0:
            groups[0].append(first)
            groups[1].append(second)
        else:
            groups[0].append(second)
            groups[1].append(first)
    return groups


def fit_from_moments(blocks: list[dict], alphas=DEFAULT_ALPHAS) -> dict:
    """Equivalente a fit_forward_model usando momentos precomputados."""
    alphas = _as_alphas(alphas)
    if len(blocks) < 2:
        raise ValueError("Se requieren al menos dos bloques de validación.")
    total = _sum_moments(blocks)
    n = int(total["n"])
    cv_mse = np.zeros(len(alphas), dtype=float)
    cv_baseline = 0.0
    for validation in blocks:
        train = _sum_moments([b for b in blocks if b is not validation])
        mx, my, _, B_train, C_train = _centered_moments(train)
        sd = np.sqrt(np.maximum(np.diag(C_train), 0.0))
        if np.any(sd <= np.finfo(float).eps):
            raise ValueError("Un modo tiene varianza nula en un pliegue de entrenamiento.")
        xxv, Bv, Cv = _validation_moments(validation, mx, my)
        cv_baseline += int(validation["n"]) * float(np.mean(xxv))
        C_train = C_train / np.outer(sd, sd)
        B_train = B_train / sd[None, :]
        Cv = Cv / np.outer(sd, sd)
        Bv = Bv / sd[None, :]
        for j, alpha in enumerate(alphas):
            A = _ridge_from_moments(B_train, C_train, float(alpha))
            cv_mse[j] += int(validation["n"]) * _mean_mse(A, xxv, Bv, Cv)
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
    return {
        "patterns": A,
        "mode_sd": sd,
        "alpha": alpha,
        "cv_mse": float(cv_mse[best]),
        "cv_baseline": float(cv_baseline),
        "cv_r2": 1.0 - float(cv_mse[best]) / max(cv_baseline, np.finfo(float).tiny),
        "in_sample_r2": 1.0 - _mean_mse(A, xx, B, C) / max(
            baseline, np.finfo(float).tiny
        ),
        "cv_mse_by_alpha": cv_mse,
        "alphas": alphas,
    }


def fit_patterns_at_alpha(blocks: list[dict], alpha: float) -> dict:
    """Ajusta patrones con alpha fijo y escalas estimadas en esos bloques."""
    if alpha <= 0:
        raise ValueError("Alpha debe ser positivo.")
    if not blocks:
        raise ValueError("Se requiere al menos un bloque de momentos.")
    total = _sum_moments(blocks)
    _, _, xx, B, C = _centered_moments(total)
    sd = np.sqrt(np.maximum(np.diag(C), 0.0))
    if np.any(sd <= np.finfo(float).eps):
        raise ValueError("Un modo tiene varianza nula en la mitad temporal.")
    B = B / sd[None, :]
    C = C / np.outer(sd, sd)
    A = _ridge_from_moments(B, C, float(alpha))
    baseline = float(np.mean(xx))
    return {
        "patterns": A,
        "mode_sd": sd,
        "alpha": float(alpha),
        "in_sample_r2": 1.0 - _mean_mse(A, xx, B, C) / max(
            baseline, np.finfo(float).tiny
        ),
    }


def split_half_metrics(half_patterns: np.ndarray) -> dict:
    """Correlaciones para patrones (condición, mitad, canal, CSD)."""
    half_patterns = np.asarray(half_patterns, dtype=float)
    if half_patterns.ndim != 4 or half_patterns.shape[:2] != (2, 2):
        raise ValueError("Se esperan dos condiciones y dos mitades.")
    k = half_patterns.shape[-1]
    within = np.full((2, k), np.nan)
    cross = np.full((k, 2, 2), np.nan)
    for c in range(2):
        for j in range(k):
            within[c, j] = _safe_corr(
                half_patterns[c, 0, :, j], half_patterns[c, 1, :, j]
            )
    for j in range(k):
        for h_ec in range(2):
            for h_ma in range(2):
                cross[j, h_ec, h_ma] = _safe_corr(
                    half_patterns[0, h_ec, :, j],
                    half_patterns[1, h_ma, :, j],
                )
    cross_mean = np.nanmean(cross, axis=(1, 2))
    within_mean = np.nanmean(within, axis=0)
    return {
        "within": within,
        "cross_by_half": cross,
        "cross_mean": cross_mean,
        "within_mean": within_mean,
        "contrast": within_mean - cross_mean,
    }


def evaluate_ablations(
    cv_blocks: list[dict], selected_columns, comparison_columns,
    alphas=DEFAULT_ALPHAS,
) -> dict:
    """CV completa y ablaciones; percentil del par CSD frente a otros pares."""
    selected_columns = np.asarray(selected_columns, dtype=int)
    comparison_columns = np.asarray(comparison_columns, dtype=int)
    if selected_columns.shape != (2,):
        raise ValueError("La ablación prevista requiere exactamente CSD1 y CSD2.")
    n_modes = cv_blocks[0]["sy"].shape[0]
    all_columns = np.arange(n_modes)
    full = fit_from_moments(cv_blocks, alphas)

    drop_sets = [
        selected_columns[[0]], selected_columns[[1]], selected_columns,
    ]
    reduced = []
    for drop in drop_sets:
        keep = np.setdiff1d(all_columns, drop)
        reduced.append(fit_from_moments(
            subset_block_moments(cv_blocks, keep), alphas,
        ))
    delta_r2 = np.asarray([full["cv_r2"] - r["cv_r2"] for r in reduced])
    delta_mse = np.asarray([r["cv_mse"] - full["cv_mse"] for r in reduced])

    null_pairs = list(itertools.combinations(comparison_columns.tolist(), 2))
    null_delta_r2 = np.full(len(null_pairs), np.nan)
    for i, pair in enumerate(null_pairs):
        keep = np.setdiff1d(all_columns, np.asarray(pair, dtype=int))
        fit = fit_from_moments(subset_block_moments(cv_blocks, keep), alphas)
        null_delta_r2[i] = full["cv_r2"] - fit["cv_r2"]
    valid_null = np.isfinite(null_delta_r2)
    if np.any(valid_null) and np.isfinite(delta_r2[2]):
        percentile = float(np.mean(null_delta_r2[valid_null] <= delta_r2[2]))
    else:
        percentile = float("nan")
    return {
        "full": full,
        "reduced": reduced,
        "delta_r2": delta_r2,
        "delta_mse": delta_mse,
        "null_pairs": np.asarray(null_pairs, dtype=int).reshape(-1, 2),
        "null_delta_r2": null_delta_r2,
        "both_percentile": percentile,
    }


def _stats(values) -> dict:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return {"mean": float("nan"), "median": float("nan"),
                "min": float("nan"), "max": float("nan")}
    return {
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "min": float(np.min(values)),
        "max": float(np.max(values)),
    }


def plot_split_half(within, cross_mean, subjects, tasks, labels, path, dpi):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(labels), figsize=(12, 5), squeeze=False)
    colors = ("#2878b5", "#c44e52", "#666666")
    rng = np.random.default_rng(7)
    for j, label in enumerate(labels):
        ax = axes[0, j]
        data = [within[:, 0, j], within[:, 1, j], cross_mean[:, j]]
        ax.boxplot(data, positions=[1, 2, 3], widths=0.45, showfliers=False)
        for x, values, color in zip([1, 2, 3], data, colors):
            ax.scatter(x + rng.uniform(-0.09, 0.09, len(values)), values,
                       s=22, alpha=0.75, color=color, zorder=3)
        ax.axhline(0.0, color="black", linewidth=0.8, alpha=0.4)
        ax.set_xticks([1, 2, 3])
        ax.set_xticklabels([
            f"{tasks[0]}\nmitad 1 ↔ 2", f"{tasks[1]}\nmitad 1 ↔ 2",
            f"{tasks[0]} ↔ {tasks[1]}\n4 cruces",
        ])
        ax.set_ylim(-1.05, 1.05)
        ax.set_ylabel("Correlación entre patrones (r)")
        ax.set_title(label)
        ax.grid(axis="y", alpha=0.2)
    fig.suptitle(f"Reproducibilidad split-half — {len(subjects)} sujetos")
    fig.tight_layout()
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_ablation(delta_r2, percentiles, subjects, tasks, n_null_pairs, path, dpi):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(len(tasks), 2, figsize=(12, 8), squeeze=False)
    rng = np.random.default_rng(11)
    for c, task in enumerate(tasks):
        ax = axes[c, 0]
        data = [delta_r2[:, c, j] for j in range(3)]
        ax.boxplot(data, positions=[1, 2, 3], widths=0.45, showfliers=False)
        for x, values in zip([1, 2, 3], data):
            ax.scatter(x + rng.uniform(-0.08, 0.08, len(values)), values,
                       s=20, alpha=0.75, zorder=3)
        ax.axhline(0.0, color="black", linewidth=0.8)
        ax.set_xticks([1, 2, 3])
        ax.set_xticklabels(["−CSD1", "−CSD2", "−CSD1−CSD2"])
        ax.set_ylabel("Δ R² CV frente al modelo completo")
        ax.set_title(f"{task}: coste de la ablación")
        ax.grid(axis="y", alpha=0.2)

        ax = axes[c, 1]
        values = 100.0 * percentiles[:, c]
        ax.boxplot([values], positions=[1], widths=0.4, showfliers=False)
        ax.scatter(1 + rng.uniform(-0.08, 0.08, len(values)), values,
                   s=24, alpha=0.8, color="#c44e52", zorder=3)
        ax.set_xlim(0.5, 1.5)
        ax.set_ylim(-2, 102)
        ax.set_xticks([1])
        ax.set_xticklabels(["CSD1+CSD2"])
        ax.set_ylabel("Percentil frente a otros pares (%)")
        ax.set_title(f"{task}: referencia de {n_null_pairs} pares")
        ax.grid(axis="y", alpha=0.2)
    fig.suptitle(f"Aportación única a la reconstrucción — {len(subjects)} sujetos")
    fig.tight_layout()
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--results-dir", required=True,
                        help="Run original con Hankel; solo lectura.")
    parser.add_argument("--directions-npz", default=DEFAULT_DIRECTIONS)
    parser.add_argument("--forward-npz", default=DEFAULT_FORWARD)
    parser.add_argument("--out-dir", default=DEFAULT_OUT)
    parser.add_argument("--subjects", default=None,
                        help="Subconjunto 1-based separado por comas; default: todos.")
    parser.add_argument("--alphas", default=",".join(str(x) for x in DEFAULT_ALPHAS))
    parser.add_argument("--split-blocks", type=int, default=10,
                        help="Bloques pares para alternar mitades; default: 10.")
    parser.add_argument("--chunk-cols", type=int, default=20_000)
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--dpi", type=int, default=150)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    started = time.time()

    results_dir = Path(args.results_dir).expanduser().resolve()
    directions_path = Path(args.directions_npz).expanduser().resolve()
    forward_path = Path(args.forward_npz).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve()
    if not results_dir.is_dir():
        return _fail(f"No existe --results-dir: {results_dir}")
    if not directions_path.is_file():
        return _fail(f"No existe --directions-npz: {directions_path}")
    if not forward_path.is_file():
        return _fail(f"No existe --forward-npz: {forward_path}")
    try:
        validate_output_dir(results_dir, out_dir)
        validate_output_dir(directions_path.parent, out_dir)
        validate_output_dir(forward_path.parent, out_dir)
        alphas = _as_alphas(float(x) for x in args.alphas.split(","))
        if args.split_blocks < 4 or args.split_blocks % 2:
            raise ValueError("--split-blocks debe ser par y al menos 4.")
    except ValueError as exc:
        return _fail(str(exc))
    if out_dir.exists() and any(out_dir.iterdir()) and not args.overwrite:
        return _fail(f"La salida {out_dir} no está vacía. Usa otra carpeta o --overwrite.")
    missing = [name for name in ("hankel_info.json", "hankel_matrices.npz")
               if not (results_dir / name).exists()]
    if missing:
        return _fail(f"Faltan en {results_dir}: {', '.join(missing)}")

    hankel_info = json.loads((results_dir / "hankel_info.json").read_text())
    S, C = int(hankel_info["S"]), int(hankel_info["C"])
    tasks = [str(x) for x in hankel_info["tasks"]]
    ch_names = [str(x) for x in hankel_info["global_channels"]]
    depth = int(hankel_info["depth_common"])
    if C != 2:
        return _fail("Se requieren exactamente dos condiciones.")

    with np.load(directions_path, allow_pickle=True) as z:
        W0 = np.asarray(z["W0"], dtype=np.float64)
        W_reference = np.asarray(z["W_canonical"], dtype=np.float64)
        selected_idx = np.asarray(z["selected_canonical_indices"], dtype=int)
        direction_tasks = [str(x) for x in z["tasks"]]
        r0, k = int(z["r0"]), int(z["k"])
        max_specific = int(z["max_specific"])
    with np.load(forward_path, allow_pickle=True) as z:
        forward_subjects = [int(x) for x in z["subjects"]]
        forward_tasks = [str(x) for x in z["tasks"]]
        forward_channels = [str(x) for x in z["ch_names"]]
        labels = [str(x) for x in z["latent_dim_labels"]]
        saved_alpha = np.asarray(z["ridge_alpha"], dtype=float)
        saved_cv_r2 = np.asarray(z["cv_r2"], dtype=float)
        forward_selected_idx = np.asarray(z["selected_canonical_indices"], dtype=int)
        forward_r0 = int(z["r0"])
        forward_k = int(z["k"])
        forward_max_specific = int(z["max_specific"])

    d = W0.shape[0]
    if (
        direction_tasks != tasks or forward_tasks != tasks
        or forward_channels != ch_names or k != 2 or labels != ["CSD1", "CSD2"]
        or not np.array_equal(selected_idx, forward_selected_idx)
        or (r0, k, max_specific) != (forward_r0, forward_k, forward_max_specific)
        or W_reference.shape != (C, d, max_specific)
    ):
        return _fail("Los metadatos de Hankel, direcciones y patrones no coinciden.")
    if args.subjects:
        try:
            subjects = sorted({int(x) for x in args.subjects.split(",")})
        except ValueError:
            return _fail("--subjects debe ser una lista como 1,10,20.")
        if not subjects or subjects[0] < 1 or subjects[-1] > S:
            return _fail(f"--subjects fuera del rango 1..{S}.")
    else:
        subjects = list(range(1, S + 1))
    if not all(s in forward_subjects for s in subjects):
        return _fail("Algún sujeto solicitado no está en --forward-npz.")

    n_channels = len(ch_names)
    n_modes = r0 + max_specific
    selected_columns = r0 + selected_idx
    other_idx = np.asarray([
        i for i in range(max_specific) if i not in set(selected_idx.tolist())
    ], dtype=int)
    comparison_columns = r0 + other_idx
    null_pairs = list(itertools.combinations(comparison_columns.tolist(), 2))
    n_subjects = len(subjects)

    half_patterns = np.full((n_subjects, C, 2, n_channels, k), np.nan)
    within = np.full((n_subjects, C, k), np.nan)
    cross_by_half = np.full((n_subjects, k, 2, 2), np.nan)
    cross_mean = np.full((n_subjects, k), np.nan)
    contrast = np.full((n_subjects, k), np.nan)
    delta_r2 = np.full((n_subjects, C, 3), np.nan)
    delta_mse = np.full((n_subjects, C, 3), np.nan)
    reduced_cv_r2 = np.full((n_subjects, C, 3), np.nan)
    reduced_alpha = np.full((n_subjects, C, 3), np.nan)
    full_cv_r2 = np.full((n_subjects, C), np.nan)
    full_alpha = np.full((n_subjects, C), np.nan)
    null_delta_r2 = np.full((n_subjects, C, len(null_pairs)), np.nan)
    both_percentile = np.full((n_subjects, C), np.nan)
    reproducibility_error = np.full((n_subjects, C), np.nan)
    records = []

    from src.latent_space_extraction.common_mode_analysis import project_common_modes
    from scripts.analyze_channel_influence_taskshuffle import (
        recover_channels_from_level1_hankel,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    print("=" * 72)
    print("VALIDACIÓN SPLIT-HALF Y ABLACIÓN — POST-HOC")
    print("=" * 72)
    print(f"Hankel:      {results_dir}")
    print(f"Direcciones: {directions_path}")
    print(f"Patrones:    {forward_path}")
    print(f"Salida:      {out_dir}")
    print(f"Sujetos={subjects}; bloques={args.split_blocks}; "
          f"CV={args.split_blocks // 2}; pares control={len(null_pairs)}")

    with np.load(results_dir / "hankel_matrices.npz", allow_pickle=True) as hankel:
        for i, s in enumerate(subjects):
            forward_i = forward_subjects.index(s)
            subject_cells = []
            for c in range(C):
                cell_started = time.time()
                key = f"H_ss{s}_c{c + 1}"
                if key not in hankel.files:
                    return _fail(f"Falta {key} en hankel_matrices.npz.")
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
                Y = np.concatenate([
                    projected["projections"]["common"],
                    projected["projections"]["specific"],
                ], axis=0).T
                Xh = recover_channels_from_level1_hankel(H, depth)
                n_samples = Y.shape[0]
                if n_samples > Xh.shape[1]:
                    return _fail(f"Serie latente más larga que canales en {key}.")
                if n_samples < 4 * args.split_blocks:
                    return _fail(f"Muestras insuficientes para {args.split_blocks} bloques en {key}.")
                offset = (Xh.shape[1] - n_samples) // 2
                X = Xh[:, offset:offset + n_samples].T
                fine_blocks, cv_blocks = temporal_moment_blocks(
                    X, Y, args.split_blocks // 2,
                )

                half_blocks = split_half_block_groups(fine_blocks)
                for h in range(2):
                    fit = fit_patterns_at_alpha(
                        half_blocks[h], float(saved_alpha[forward_i, c]),
                    )
                    half_patterns[i, c, h] = fit["patterns"][:, selected_columns]

                ablation = evaluate_ablations(
                    cv_blocks, selected_columns, comparison_columns, alphas,
                )
                full_cv_r2[i, c] = ablation["full"]["cv_r2"]
                full_alpha[i, c] = ablation["full"]["alpha"]
                delta_r2[i, c] = ablation["delta_r2"]
                delta_mse[i, c] = ablation["delta_mse"]
                reduced_cv_r2[i, c] = [r["cv_r2"] for r in ablation["reduced"]]
                reduced_alpha[i, c] = [r["alpha"] for r in ablation["reduced"]]
                null_delta_r2[i, c] = ablation["null_delta_r2"]
                both_percentile[i, c] = ablation["both_percentile"]
                reproducibility_error[i, c] = abs(
                    ablation["full"]["cv_r2"] - saved_cv_r2[forward_i, c]
                )
                subject_cells.append({
                    "condition": c, "elapsed_seconds": time.time() - cell_started,
                })
                del H, projected, Y, Xh, X, fine_blocks, cv_blocks, fit, ablation

            # Las cuatro comparaciones EC--MA requieren las dos condiciones completas.
            split = split_half_metrics(half_patterns[i])
            within[i] = split["within"]
            cross_by_half[i] = split["cross_by_half"]
            cross_mean[i] = split["cross_mean"]
            contrast[i] = split["contrast"]
            for cell in subject_cells:
                c = cell["condition"]
                cell_dir = out_dir / f"ss{s:02d}" / tasks[c]
                cell_dir.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(
                    cell_dir / "forward_validation.npz",
                    half_patterns_per_sd=half_patterns[i, c],
                    within=within[i, c], cross_by_half=cross_by_half[i],
                    cross_mean=cross_mean[i], contrast=contrast[i],
                    delta_r2=delta_r2[i, c], delta_mse=delta_mse[i, c],
                    reduced_cv_r2=reduced_cv_r2[i, c],
                    reduced_alpha=reduced_alpha[i, c],
                    full_cv_r2=full_cv_r2[i, c], full_alpha=full_alpha[i, c],
                    null_pairs=np.asarray(null_pairs, dtype=int).reshape(-1, 2),
                    null_delta_r2=null_delta_r2[i, c],
                    both_percentile=both_percentile[i, c],
                    subjects=np.asarray([s]), tasks=np.asarray(tasks),
                    ch_names=np.asarray(ch_names), latent_dim_labels=np.asarray(labels),
                    selected_canonical_indices=selected_idx,
                )
                records.append({
                    "subject": s, "task": tasks[c],
                    "within_condition_r": within[i, c].tolist(),
                    "cross_condition_mean_r": cross_mean[i].tolist(),
                    "within_minus_cross_r": contrast[i].tolist(),
                    "ablation_delta_r2": delta_r2[i, c].tolist(),
                    "both_pair_percentile": float(both_percentile[i, c]),
                    "recomputed_full_cv_r2": float(full_cv_r2[i, c]),
                    "saved_full_cv_r2": float(saved_cv_r2[forward_i, c]),
                    "elapsed_seconds": cell["elapsed_seconds"],
                })
                print(
                    f"  SS{s:02d} {tasks[c]}: within={within[i, c]}, "
                    f"cross={cross_mean[i]}, ΔR2(both)={delta_r2[i, c, 2]:.6g}, "
                    f"percentil={100 * both_percentile[i, c]:.1f}%",
                    flush=True,
                )

    np.savez_compressed(
        out_dir / "forward_split_half.npz",
        half_patterns_per_sd=half_patterns,
        within_condition_r=within,
        cross_condition_by_half_r=cross_by_half,
        cross_condition_mean_r=cross_mean,
        within_mean_r=np.nanmean(within, axis=1),
        within_minus_cross_r=contrast,
        subjects=np.asarray(subjects), tasks=np.asarray(tasks),
        ch_names=np.asarray(ch_names), latent_dim_labels=np.asarray(labels),
        selected_canonical_indices=selected_idx,
    )
    np.savez_compressed(
        out_dir / "forward_ablation.npz",
        delta_r2=delta_r2, delta_mse=delta_mse,
        reduced_cv_r2=reduced_cv_r2, reduced_alpha=reduced_alpha,
        full_cv_r2=full_cv_r2, full_alpha=full_alpha,
        saved_forward_cv_r2=saved_cv_r2[[forward_subjects.index(s) for s in subjects]],
        reproducibility_absolute_error=reproducibility_error,
        null_pairs=np.asarray(null_pairs, dtype=int).reshape(-1, 2),
        null_pair_delta_r2=null_delta_r2,
        both_pair_percentile=both_percentile,
        ablation_labels=np.asarray(ABLATION_LABELS),
        subjects=np.asarray(subjects), tasks=np.asarray(tasks),
        latent_dim_labels=np.asarray(labels),
        selected_canonical_indices=selected_idx,
    )

    if not args.no_plots:
        plot_split_half(within, cross_mean, subjects, tasks, labels,
                        out_dir / "split_half_reliability.png", args.dpi)
        plot_ablation(delta_r2, both_percentile, subjects, tasks, len(null_pairs),
                      out_dir / "ablation_delta_r2.png", args.dpi)

    split_summary = {}
    for j, label in enumerate(labels):
        split_summary[label] = {
            "within_eyesclosed": _stats(within[:, 0, j]),
            "within_mathematic": _stats(within[:, 1, j]),
            "cross_condition_mean": _stats(cross_mean[:, j]),
            "within_minus_cross": _stats(contrast[:, j]),
            "n_within_ec_at_least_0_7": int(np.sum(within[:, 0, j] >= 0.7)),
            "n_within_ma_at_least_0_7": int(np.sum(within[:, 1, j] >= 0.7)),
            "n_contrast_at_least_0_4": int(np.sum(contrast[:, j] >= 0.4)),
        }
    ablation_summary = {}
    for c, task in enumerate(tasks):
        ablation_summary[task] = {
            label: {
                **_stats(delta_r2[:, c, j]),
                "n_positive": int(np.sum(delta_r2[:, c, j] > 0.0)),
            }
            for j, label in enumerate(ABLATION_LABELS)
        }
        ablation_summary[task]["both_pair_percentile"] = _stats(both_percentile[:, c])
        ablation_summary[task]["null_pair_delta_r2_median"] = _stats(
            np.nanmedian(null_delta_r2[:, c], axis=1)
        )

    summary = {
        "analysis": "canonical_forward_split_half_and_ablation",
        "status": "complete",
        "input_results_dir": str(results_dir),
        "directions_npz": str(directions_path),
        "forward_npz": str(forward_path),
        "output_dir": str(out_dir),
        "parameters": {
            "subjects": subjects, "r0": r0, "k": k,
            "max_specific": max_specific, "split_blocks": args.split_blocks,
            "cv_blocks": args.split_blocks // 2, "alphas": alphas.tolist(),
            "chunk_cols": args.chunk_cols, "null_pair_count": len(null_pairs),
        },
        "tasks": tasks,
        "split_half": {
            "scheme": (
                "Two contiguous segments per original CV fold, with early/late "
                "assignment alternated across folds. Both halves cover the full "
                "recording and balance early versus late segments."
            ),
            "alpha": "Fixed per cell from the previous forward analysis.",
            "direction_scope": (
                "Latent directions remain fixed. This tests temporal reliability "
                "of forward coefficients, not independent replication of CSD selection."
            ),
            "results": split_summary,
        },
        "ablation": {
            "scheme": (
                "Full and reduced models refitted with identical CV folds; "
                "delta R2 = full CV R2 - reduced CV R2."
            ),
            "null_reference": (
                "All pairs from the other 14 canonical specific directions; "
                "percentile = fraction with delta R2 <= CSD1+CSD2 delta R2."
            ),
            "results": ablation_summary,
        },
        "max_full_cv_r2_reproducibility_error": float(np.nanmax(reproducibility_error)),
        "cells": records,
        "elapsed_seconds": time.time() - started,
        "interpretation_warning": (
            "Split-half assesses coefficient reliability, not task decoding. "
            "Ablation measures unique channel reconstruction contribution; "
            "small values do not by themselves negate condition information."
        ),
        "artifacts": {
            "split_half": "forward_split_half.npz",
            "ablation": "forward_ablation.npz",
            "split_half_plot": None if args.no_plots else "split_half_reliability.png",
            "ablation_plot": None if args.no_plots else "ablation_delta_r2.png",
        },
    }
    (out_dir / "forward_validation_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8",
    )
    (out_dir / "README.txt").write_text(
        f"""VALIDACIÓN DE PATRONES DIRECTOS — POST-HOC
=========================================

Entradas de solo lectura:
Hankel:      {results_dir}
Direcciones: {directions_path}
Patrones:    {forward_path}
Salida:      {out_dir}

Split-half: dos segmentos contiguos por pliegue, con asignación inicial/final
alternada entre pliegues para equilibrar deriva temporal ({args.split_blocks}
segmentos en total). Las direcciones latentes son fijas y alpha procede del
análisis directo previo.
Se comparan mitades dentro de cada condición y los cuatro cruces EC--MA.

Ablación: modelos reajustados sin CSD1, sin CSD2 y sin ambas, con
{args.split_blocks // 2} pliegues CV idénticos. Se incluyen los {len(null_pairs)}
pares de las otras 14 direcciones específicas como referencia.

No se repitió preprocesado, Hankel, A6, Step D ni validación de tarea.
Split-half mide fiabilidad temporal de coeficientes, no clasificación.
La ablación mide contribución única a reconstrucción; no es una prueba de
significancia de condición ni de localización de fuentes.

Archivos:
forward_validation_summary.json  Resumen numérico completo.
forward_split_half.npz           Patrones y correlaciones por sujeto.
forward_ablation.npz             Delta R2, modelos y pares de referencia.
split_half_reliability.png       Reproducibilidad dentro/entre condiciones.
ablation_delta_r2.png            Coste de ablación y percentiles.
ssNN/TAREA/forward_validation.npz  Resultados por grabación.
""",
        encoding="utf-8",
    )
    print("=" * 72)
    print(f"[OK] Validación completa en {(time.time() - started) / 60:.1f} min")
    print(f"[OK] Resumen: {out_dir / 'forward_validation_summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
