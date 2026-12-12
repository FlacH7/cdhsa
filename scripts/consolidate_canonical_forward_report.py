#!/usr/bin/env python3
"""Informe de cierre del análisis canónico forward CD-HSA.

Consolidación FINAL y exclusivamente post-hoc. No lee EEG ni Hankel, no ajusta
modelos y no repite preprocesado, A6, Step D, LOSO ni permutaciones. Reutiliza
los resultados y figuras de ``analyze_canonical_forward_patterns.py`` y
``validate_canonical_forward_patterns.py``.

Genera un informe en Markdown y PDF, un resumen JSON y copias independientes de
las tres figuras principales. Las entradas se tratan como solo lectura.

Uso desde la raíz del repo::

    python scripts/consolidate_canonical_forward_report.py

Salida predeterminada: ``results/test_retest_gedai_final_report``.
"""
from __future__ import annotations

import argparse
import html
import itertools
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

def validate_output_dir(input_dir: Path, out_dir: Path) -> None:
    """Impide colisiones entre una entrada de solo lectura y la salida."""
    if (
        out_dir == input_dir
        or input_dir in out_dir.parents
        or out_dir in input_dir.parents
    ):
        raise ValueError(
            "La carpeta de salida debe ser independiente de las entradas; "
            f"no se permite {out_dir} frente a {input_dir}."
        )


DEFAULT_FORWARD_DIR = "results/test_retest_gedai_forward_patterns"
DEFAULT_VALIDATION_DIR = "results/test_retest_gedai_forward_validation"
DEFAULT_OUT = "results/test_retest_gedai_final_report"
ABLATION_LABELS = ("without_CSD1", "without_CSD2", "without_CSD1_CSD2")
FIGURES = (
    ("group_average_forward_topoplots.png", "figura_1_patrones_forward.png"),
    ("split_half_reliability.png", "figura_2_split_half.png"),
    ("ablation_delta_r2.png", "figura_3_ablacion.png"),
)


def _fail(message: str) -> int:
    print(f"[ERROR] {message}", file=sys.stderr)
    return 1


def _stats(values) -> dict:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        raise ValueError("No hay valores finitos para resumir.")
    return {
        "n": int(len(values)),
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "min": float(np.min(values)),
        "max": float(np.max(values)),
    }


def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.std() <= np.finfo(float).eps or b.std() <= np.finfo(float).eps:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def within_condition_reproducibility(patterns: np.ndarray) -> dict:
    """Correlaciones pareadas entre sujetos, sin mezclar condiciones."""
    patterns = np.asarray(patterns, dtype=float)
    if patterns.ndim != 4 or patterns.shape[1] != 2:
        raise ValueError("Se esperan patrones (sujeto, condición, canal, CSD).")
    n_subjects, _, _, k = patterns.shape
    if n_subjects < 2:
        raise ValueError("Se requieren al menos dos sujetos.")
    result = {}
    for c in range(2):
        for j in range(k):
            values = [
                _safe_corr(patterns[a, c, :, j], patterns[b, c, :, j])
                for a, b in itertools.combinations(range(n_subjects), 2)
            ]
            result[f"condition_{c}_CSD{j + 1}"] = _stats(values)
    return result


def group_pattern_metrics(patterns: np.ndarray) -> dict:
    """Correlación EC--MA de mapas medios y estabilidad leave-one-out."""
    patterns = np.asarray(patterns, dtype=float)
    n_subjects, _, _, k = patterns.shape
    group_mean = np.mean(patterns, axis=0)
    group_cross = [
        _safe_corr(group_mean[0, :, j], group_mean[1, :, j])
        for j in range(k)
    ]
    loo_min = np.full((2, k), np.nan)
    for c in range(2):
        for j in range(k):
            values = []
            for excluded in range(n_subjects):
                keep = np.arange(n_subjects) != excluded
                reduced_mean = np.mean(patterns[keep, c, :, j], axis=0)
                values.append(_safe_corr(group_mean[c, :, j], reduced_mean))
            loo_min[c, j] = np.min(values)
    return {
        "group_mean_cross_condition_signed": group_cross,
        "leave_one_subject_out_group_min": loo_min.tolist(),
    }


def _metadata(values, dtype=str) -> list:
    return [dtype(x) for x in np.asarray(values).tolist()]


def build_closure_metrics(forward: dict, split: dict, ablation: dict) -> dict:
    """Valida los tres productos y deriva todas las cifras del cierre."""
    patterns = np.asarray(forward["selected_patterns_maxabs"], dtype=float)
    cv_r2 = np.asarray(forward["cv_r2"], dtype=float)
    within = np.asarray(split["within_condition_r"], dtype=float)
    cross = np.asarray(split["cross_condition_mean_r"], dtype=float)
    contrast = np.asarray(split["within_minus_cross_r"], dtype=float)
    delta = np.asarray(ablation["delta_r2"], dtype=float)
    percentile = np.asarray(ablation["both_pair_percentile"], dtype=float)
    reproducibility_error = np.asarray(
        ablation["reproducibility_absolute_error"], dtype=float,
    )

    subjects = _metadata(forward["subjects"], int)
    tasks = _metadata(forward["tasks"])
    labels = _metadata(forward["latent_dim_labels"])
    channels = _metadata(forward["ch_names"])
    n_subjects = len(subjects)
    if (
        tasks != ["eyesclosed", "mathematic"] or labels != ["CSD1", "CSD2"]
        or _metadata(split["subjects"], int) != subjects
        or _metadata(ablation["subjects"], int) != subjects
        or _metadata(split["tasks"]) != tasks
        or _metadata(ablation["tasks"]) != tasks
        or _metadata(split["latent_dim_labels"]) != labels
        or _metadata(ablation["latent_dim_labels"]) != labels
        or _metadata(ablation["ablation_labels"]) != list(ABLATION_LABELS)
    ):
        raise ValueError("Los metadatos de forward, split-half y ablación no coinciden.")
    expected = {
        "patterns": (n_subjects, 2, len(channels), 2),
        "cv_r2": (n_subjects, 2),
        "within": (n_subjects, 2, 2),
        "cross": (n_subjects, 2),
        "contrast": (n_subjects, 2),
        "delta": (n_subjects, 2, 3),
        "percentile": (n_subjects, 2),
        "reproducibility_error": (n_subjects, 2),
    }
    actual = {
        "patterns": patterns.shape, "cv_r2": cv_r2.shape,
        "within": within.shape, "cross": cross.shape,
        "contrast": contrast.shape, "delta": delta.shape,
        "percentile": percentile.shape,
        "reproducibility_error": reproducibility_error.shape,
    }
    if actual != expected:
        raise ValueError(f"Shapes incompatibles para el cierre: {actual}.")
    for name, array in actual.items():
        values = {
            "patterns": patterns, "cv_r2": cv_r2, "within": within,
            "cross": cross, "contrast": contrast, "delta": delta,
            "percentile": percentile,
            "reproducibility_error": reproducibility_error,
        }[name]
        if not np.all(np.isfinite(values)):
            raise ValueError(f"Hay valores no finitos en {name}; no se cierra el informe.")

    subject_cross = np.full((n_subjects, 2), np.nan)
    for s, j in itertools.product(range(n_subjects), range(2)):
        subject_cross[s, j] = _safe_corr(
            patterns[s, 0, :, j], patterns[s, 1, :, j],
        )
    if not np.all(np.isfinite(subject_cross)):
        raise ValueError("No se pudieron calcular las correlaciones EC--MA.")

    split_results = {}
    for j, label in enumerate(labels):
        split_results[label] = {
            "within_eyesclosed": _stats(within[:, 0, j]),
            "within_mathematic": _stats(within[:, 1, j]),
            "cross_condition_mean": _stats(cross[:, j]),
            "within_minus_cross": _stats(contrast[:, j]),
            "n_within_ec_at_least_0_7": int(np.sum(within[:, 0, j] >= 0.7)),
            "n_within_ma_at_least_0_7": int(np.sum(within[:, 1, j] >= 0.7)),
            "n_contrast_at_least_0_4": int(np.sum(contrast[:, j] >= 0.4)),
        }
    ablation_results = {}
    for c, task in enumerate(tasks):
        ablation_results[task] = {
            label: {
                **_stats(delta[:, c, j]),
                "n_positive": int(np.sum(delta[:, c, j] > 0.0)),
            }
            for j, label in enumerate(ABLATION_LABELS)
        }
        ablation_results[task]["both_pair_percentile"] = _stats(percentile[:, c])

    canonical_correlations = np.asarray(
        forward["canonical_correlations"], dtype=float,
    )
    selected_idx = np.asarray(forward["selected_canonical_indices"], dtype=int)
    if (
        selected_idx.shape != (2,) or np.any(selected_idx < 0)
        or np.any(selected_idx >= len(canonical_correlations))
    ):
        raise ValueError("Índices canónicos seleccionados inválidos.")

    criteria = {
        "all_within_ec_at_least_0_7": bool(np.all(within[:, 0, :] >= 0.7)),
        "all_within_ma_at_least_0_7": bool(np.all(within[:, 1, :] >= 0.7)),
        "all_contrasts_at_least_0_4": bool(np.all(contrast >= 0.4)),
        "all_joint_ablations_positive": bool(np.all(delta[:, :, 2] > 0.0)),
        "all_single_ablations_positive": bool(np.all(delta[:, :, :2] > 0.0)),
    }
    closure_supported = all(criteria[key] for key in (
        "all_within_ec_at_least_0_7", "all_within_ma_at_least_0_7",
        "all_contrasts_at_least_0_4", "all_joint_ablations_positive",
    ))

    metrics = {
        "n_subjects": n_subjects,
        "n_channels": len(channels),
        "subjects": subjects,
        "tasks": tasks,
        "labels": labels,
        "r0": int(forward["r0"]),
        "k": int(forward["k"]),
        "max_specific": int(forward["max_specific"]),
        "Q_selected": float(forward["Q_selected"]),
        "selected_canonical_indices_zero_based": selected_idx.tolist(),
        "selected_canonical_correlations": canonical_correlations[selected_idx].tolist(),
        "mean_cv_r2": np.mean(cv_r2, axis=0).tolist(),
        "forward": {
            "subject_cross_condition": {
                "mean_signed": np.mean(subject_cross, axis=0).tolist(),
                "mean_absolute": np.mean(np.abs(subject_cross), axis=0).tolist(),
                "median_absolute": np.median(np.abs(subject_cross), axis=0).tolist(),
                "n_absolute_gt_0_8": np.sum(np.abs(subject_cross) > 0.8, axis=0).tolist(),
            },
            "within_condition_pairwise": within_condition_reproducibility(patterns),
            **group_pattern_metrics(patterns),
        },
        "split_half": split_results,
        "ablation": ablation_results,
        "criteria": criteria,
        "closure_supported": closure_supported,
        "decision": "close_keep_cdhsa" if closure_supported else "favorable_closure_not_supported",
        "max_full_cv_r2_reproducibility_error": float(np.max(reproducibility_error)),
    }
    return metrics


def _fmt(value: float, digits: int = 4) -> str:
    return f"{float(value):.{digits}f}".replace(".", ",")


def _sci(value: float) -> str:
    return f"{float(value):.2e}".replace(".", ",")


def build_narrative(metrics: dict) -> dict:
    """Texto único de conclusiones, reutilizado por Markdown y PDF."""
    tasks, labels = metrics["tasks"], metrics["labels"]
    split, ablation = metrics["split_half"], metrics["ablation"]
    within_means = [
        split[label][key]["mean"]
        for label in labels for key in ("within_eyesclosed", "within_mathematic")
    ]
    joint_means = [ablation[task][ABLATION_LABELS[2]]["mean"] for task in tasks]
    percentile_medians = [
        100.0 * ablation[task]["both_pair_percentile"]["median"] for task in tasks
    ]
    n_recordings = metrics["n_subjects"] * len(tasks)
    criteria = metrics["criteria"]
    reliability_supported = all(criteria[key] for key in (
        "all_within_ec_at_least_0_7", "all_within_ma_at_least_0_7",
        "all_contrasts_at_least_0_4",
    ))
    modest_magnitude = all(0.0 <= value < 0.01 for value in joint_means)
    contribution_wording = (
        "aunque modesta" if modest_magnitude else "con la magnitud indicada en las tablas"
    )
    if metrics["closure_supported"]:
        decision = (
            "Conservar CD-HSA y la selección canónica actual; no modificar Step D "
            "ni repetir el pipeline. Adoptar los patrones forward multivariantes "
            "como representación espacial principal y cerrar esta línea post-hoc."
        )
        conclusion = (
            "CD-HSA identifica direcciones específicas cuyos patrones espaciales "
            "forward son altamente reproducibles dentro de cada condición y "
            "marcadamente diferentes entre condiciones. Estas direcciones realizan "
            f"una contribución única y consistente, {contribution_wording}, a la "
            "reconstrucción de la señal EEG."
        )
        closed_points = [
            "La diferencia EC–MA de los coeficientes forward no parece ruido de estimación temporal.",
            "CSD1 y CSD2 aportan información única a la reconstrucción en los datos analizados.",
            "El resultado principal es la especificidad espacial reproducible; la magnitud de la aportación se interpreta mediante Delta R2 y percentiles.",
            "No se justifica otra modificación de Step D ni otra corrida del pipeline a partir de estos resultados.",
        ]
        evidence_rows = [
            ["¿Las diferencias forward son ruido temporal?",
             "No para los coeficientes evaluados: se cumplen los criterios de fiabilidad dentro de condición y contraste EC–MA."],
            ["¿CSD1/CSD2 aportan información única?",
             "Sí, la ablación conjunta es positiva en todas las grabaciones; la tabla documenta también las ablaciones individuales."],
            ["¿Dominan la reconstrucción?",
             "La magnitud debe juzgarse por los Delta R2 y percentiles mostrados, no por la apariencia de los topoplots."],
            ["¿Prueban clasificación o selección CSD independiente?",
             "No. El alcance sigue siendo descriptivo y post-hoc."],
        ]
    else:
        decision = (
            "Los criterios numéricos no respaldan un cierre favorable automático. "
            "No usar este informe para afirmar fiabilidad o contribución única; "
            "revisar los resultados antes de tomar una decisión metodológica."
        )
        conclusion = (
            "Los resultados guardados no cumplen conjuntamente los criterios de "
            "fiabilidad temporal y ablación positiva definidos para este cierre."
        )
        closed_points = [
            "El informe registra los criterios incumplidos y no constituye un cierre favorable.",
            "Las tablas conservan los resultados para diagnóstico, sin convertirlos en validación.",
            "No se toma una decisión automática sobre Step D ni sobre una nueva corrida.",
        ]
        evidence_rows = [
            ["¿Se cumplen todos los criterios de fiabilidad?",
             "Sí." if reliability_supported else "No; revisar las correlaciones y contrastes por sujeto."],
            ["¿Todas las ablaciones conjuntas son positivas?",
             "Sí." if criteria["all_joint_ablations_positive"] else "No; no puede afirmarse contribución única consistente."],
            ["¿Procede un cierre favorable?", "No bajo los criterios definidos para este informe."],
            ["¿Prueban clasificación o selección CSD independiente?",
             "No, independientemente de los criterios anteriores."],
        ]
    split_text = (
        f"Las medias de reproducibilidad dentro de condición van de "
        f"{_fmt(min(within_means))} a {_fmt(max(within_means))}. Los cruces EC--MA "
        f"medios son {_fmt(split['CSD1']['cross_condition_mean']['mean'])} para CSD1 "
        f"y {_fmt(split['CSD2']['cross_condition_mean']['mean'])} para CSD2. "
        + (
            "La diferencia espacial no parece ruido del ajuste forward."
            if reliability_supported else
            "No se cumplen todos los criterios de fiabilidad; no se emite una conclusión favorable sobre la diferencia espacial."
        )
    )
    if criteria["all_single_ablations_positive"]:
        positivity = f"Las tres ablaciones son positivas en las {n_recordings} grabaciones."
    else:
        positivity = "No todas las ablaciones individuales son positivas; consultar la tabla."
    if criteria["all_joint_ablations_positive"]:
        magnitude = (
            "La contribución conjunta es positiva y de magnitud modesta."
            if modest_magnitude else
            "La contribución conjunta es positiva; su magnitud debe juzgarse por los valores anteriores."
        )
    else:
        magnitude = "No puede afirmarse una contribución única consistente en todas las grabaciones."
    ablation_text = (
        f"{positivity} Retirar CSD1+CSD2 produce un Delta R2 medio de "
        f"{_fmt(joint_means[0], 6)} en {tasks[0]} y {_fmt(joint_means[1], 6)} en "
        f"{tasks[1]} ({_fmt(100 * joint_means[0], 3)} y "
        f"{_fmt(100 * joint_means[1], 3)} puntos porcentuales). Los percentiles "
        f"medianos frente a otros pares son {_fmt(percentile_medians[0], 1)} % y "
        f"{_fmt(percentile_medians[1], 1)} %. {magnitude} La ablación mide "
        "reconstrucción, no significancia de condición."
    )
    limitations = [
        "Split-half mantiene fijas las direcciones latentes: valida la estabilidad temporal de los coeficientes, no una selección CSD independiente.",
        "Los patrones full-fit son descriptivos; este informe no demuestra clasificación EC/MA ni generalización held-out de toda la selección.",
        "La ablación cuantifica contribución única a reconstrucción y no prueba por sí sola información de condición.",
        "Los topoplots maxabs muestran forma espacial, no contribución energética, localización de fuentes ni redes anatómicas independientes.",
        "La inferencia LOSO/task-shuffle previa no se reevalúa; en particular, no se añade evidencia held-out equivalente para MA.",
    ]
    return {
        "decision": decision, "central_conclusion": conclusion,
        "split_interpretation": split_text, "ablation_interpretation": ablation_text,
        "closed_points": closed_points, "evidence_rows": evidence_rows,
        "limitations": limitations,
        "closure_note": (
            "Esta es la última consolidación descriptiva de esta línea. Una futura "
            "validación independiente sería un estudio nuevo, no otra iteración "
            "de este análisis post-hoc."
        ),
    }


def build_markdown(metrics: dict, narrative: dict) -> str:
    tasks, labels = metrics["tasks"], metrics["labels"]
    forward, split, ablation = metrics["forward"], metrics["split_half"], metrics["ablation"]
    lines = [
        "# Cierre del análisis canónico CD-HSA",
        "",
        "**Patrones forward, fiabilidad temporal y contribución única**",
        "",
        "## Decisión de cierre",
        "",
        narrative["decision"],
        "",
        f"Se consolidan {metrics['n_subjects']} sujetos, {metrics['n_channels']} canales, "
        f"{metrics['r0']} modos comunes y {metrics['max_specific']} modos específicos "
        f"canónicos; se presentan CSD1 y CSD2. No se ejecutó ningún ajuste nuevo.",
        "",
        "## 1. Patrones espaciales forward multivariantes",
        "",
        "![Patrones forward promedio](figura_1_patrones_forward.png)",
        "",
        "Figura 1. Promedio de patrones forward por condición. La normalización "
        "maxabs representa forma espacial, no energía ni varianza explicada.",
        "",
        "| Métrica | CSD1 | CSD2 |",
        "|---|---:|---:|",
        "| Correlación canónica seleccionada | "
        + " | ".join(_fmt(x) for x in metrics["selected_canonical_correlations"]) + " |",
        "| Correlación EC–MA del mapa promedio | "
        + " | ".join(_fmt(x) for x in forward["group_mean_cross_condition_signed"]) + " |",
        "| Media por sujeto de abs(r) EC–MA | "
        + " | ".join(_fmt(x) for x in forward["subject_cross_condition"]["mean_absolute"]) + " |",
        "| Sujetos con abs(r) EC–MA > 0,8 | "
        + " | ".join(str(x) for x in forward["subject_cross_condition"]["n_absolute_gt_0_8"]) + " |",
        "| Mínima correlación del promedio al excluir un sujeto, EC | "
        + " | ".join(_fmt(x) for x in forward["leave_one_subject_out_group_min"][0]) + " |",
        "| Mínima correlación del promedio al excluir un sujeto, MA | "
        + " | ".join(_fmt(x) for x in forward["leave_one_subject_out_group_min"][1]) + " |",
        "",
        f"Q del par seleccionado: {_fmt(metrics['Q_selected'])}. R2 CV forward medio: "
        f"{_fmt(metrics['mean_cv_r2'][0])} en {tasks[0]} y "
        f"{_fmt(metrics['mean_cv_r2'][1])} en {tasks[1]}.",
        "",
        "Reproducibilidad espacial media entre sujetos dentro de condición:",
        "",
        "| Condición | CSD1 | CSD2 |",
        "|---|---:|---:|",
    ]
    for c, task in enumerate(tasks):
        lines.append(
            f"| {task} | "
            + " | ".join(
                _fmt(forward["within_condition_pairwise"][f"condition_{c}_{label}"]["mean"])
                for label in labels
            ) + " |"
        )
    lines.extend([
        "",
        "## 2. Fiabilidad temporal split-half",
        "",
        "![Fiabilidad split-half](figura_2_split_half.png)",
        "",
        "Figura 2. Correlaciones entre mitades temporales dentro de condición y "
        "entre las cuatro combinaciones EC–MA.",
        "",
        "| Métrica media | CSD1 | CSD2 |",
        "|---|---:|---:|",
    ])
    for key, title in (
        ("within_eyesclosed", f"Dentro de {tasks[0]}"),
        ("within_mathematic", f"Dentro de {tasks[1]}"),
        ("cross_condition_mean", "Cruce EC–MA"),
        ("within_minus_cross", "Contraste dentro−entre"),
    ):
        lines.append(f"| {title} | " + " | ".join(
            _fmt(split[label][key]["mean"]) for label in labels
        ) + " |")
    lines.extend([
        "",
        "| Criterio | CSD1 | CSD2 |",
        "|---|---:|---:|",
        "| Mínimo dentro de ambas condiciones | " + " | ".join(
            _fmt(min(split[label]["within_eyesclosed"]["min"],
                     split[label]["within_mathematic"]["min"]))
            for label in labels
        ) + " |",
        "| Contraste mínimo | " + " | ".join(
            _fmt(split[label]["within_minus_cross"]["min"]) for label in labels
        ) + " |",
        "| Sujetos con r >= 0,7 (EC / MA) | " + " | ".join(
            f"{split[label]['n_within_ec_at_least_0_7']} EC / "
            f"{split[label]['n_within_ma_at_least_0_7']} MA"
            for label in labels
        ) + " |",
        "| Sujetos con contraste >= 0,4 | " + " | ".join(
            f"{split[label]['n_contrast_at_least_0_4']}/{metrics['n_subjects']}"
            for label in labels
        ) + " |",
        "",
        narrative["split_interpretation"],
        "",
        "## 3. Contribución única: ablación",
        "",
        "![Ablación](figura_3_ablacion.png)",
        "",
        "Figura 3. Pérdida de R2 CV al retirar CSD y percentil del par CSD1+CSD2 "
        "frente a los otros pares específicos.",
        "",
        "| Delta R2 medio | eyesclosed | mathematic |",
        "|---|---:|---:|",
    ])
    for ablation_label, title in zip(ABLATION_LABELS, ("Sin CSD1", "Sin CSD2", "Sin CSD1+CSD2")):
        lines.append(f"| {title} | " + " | ".join(
            _fmt(ablation[task][ablation_label]["mean"], 6) for task in tasks
        ) + " |")
    lines.extend([
        "| Percentil mediano de CSD1+CSD2 (%) | " + " | ".join(
            _fmt(100 * ablation[task]["both_pair_percentile"]["median"], 1)
            for task in tasks
        ) + " |",
        "",
        narrative["ablation_interpretation"],
        "",
        "## 4. Conclusión y alcance final",
        "",
        narrative["central_conclusion"],
        "",
        "### Lo que queda cerrado",
        "",
    ])
    lines.extend(f"- {item}" for item in narrative["closed_points"])
    lines.extend([
        "",
        "### Limitaciones que permanecen",
        "",
    ])
    lines.extend(f"- {item}" for item in narrative["limitations"])
    lines.extend([
        "",
        narrative["closure_note"],
        "",
        "## Trazabilidad",
        "",
        "Entradas: `canonical_forward_patterns.npz`, `forward_split_half.npz`, "
        "`forward_ablation.npz` y las tres figuras ya guardadas. Error máximo de "
        f"reproducibilidad del R2 CV al repetir el cálculo por momentos: "
        f"{_sci(metrics['max_full_cv_r2_reproducibility_error'])}.",
        "",
        "El informe no añade análisis exploratorios ni cambia los resultados de entrada.",
        "",
    ])
    return "\n".join(lines)


def _pdf_image(path: Path, max_width: float, max_height: float):
    from PIL import Image as PILImage
    from reportlab.platypus import Image

    with PILImage.open(path) as image:
        width, height = image.size
    scale = min(max_width / width, max_height / height)
    return Image(str(path), width=width * scale, height=height * scale)


def write_pdf(path: Path, figure_paths: dict[str, Path], metrics: dict, narrative: dict) -> None:
    """Maqueta el mismo contenido en cinco bloques, sin alterar las figuras."""
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_CENTER
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import cm
    from reportlab.platypus import (
        PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle,
    )

    styles = getSampleStyleSheet()
    body = ParagraphStyle(
        "CierreBody", parent=styles["BodyText"], fontName="Helvetica",
        fontSize=9.6, leading=13.2, textColor=colors.HexColor("#333333"),
        spaceAfter=6,
    )
    small = ParagraphStyle(
        "CierreSmall", parent=body, fontSize=8.4, leading=11.2, spaceAfter=4,
    )
    caption = ParagraphStyle(
        "CierreCaption", parent=small, textColor=colors.HexColor("#666666"),
        alignment=TA_CENTER, spaceBefore=3, spaceAfter=7,
    )
    heading = ParagraphStyle(
        "CierreHeading", parent=styles["Heading1"], fontName="Helvetica-Bold",
        fontSize=15, leading=18, textColor=colors.HexColor("#17365D"),
        spaceAfter=9, keepWithNext=True,
    )
    subheading = ParagraphStyle(
        "CierreSubheading", parent=styles["Heading2"], fontName="Helvetica-Bold",
        fontSize=11, leading=14, textColor=colors.HexColor("#17365D"),
        spaceBefore=5, spaceAfter=5, keepWithNext=True,
    )
    title = ParagraphStyle(
        "CierreTitle", parent=heading, fontSize=20, leading=24,
        alignment=TA_CENTER, spaceBefore=8, spaceAfter=7,
    )
    subtitle = ParagraphStyle(
        "CierreSubtitle", parent=body, fontSize=11, leading=15,
        alignment=TA_CENTER, textColor=colors.HexColor("#666666"), spaceAfter=14,
    )

    def paragraph(text: str, style=body):
        return Paragraph(html.escape(str(text)).replace("\n", "<br/>"), style)

    def table(headers, rows, widths=None, font_size=8.3):
        cell = ParagraphStyle(
            "CierreCell", parent=small, fontSize=font_size,
            leading=font_size + 2.3, spaceAfter=0,
        )
        data = [[paragraph(x, cell) for x in headers]]
        data.extend([[paragraph(x, cell) for x in row] for row in rows])
        result = Table(data, colWidths=widths, repeatRows=1, hAlign="CENTER")
        result.setStyle(TableStyle([
            ("LINEABOVE", (0, 0), (-1, 0), 1.1, colors.HexColor("#333333")),
            ("LINEBELOW", (0, 0), (-1, 0), 0.65, colors.HexColor("#333333")),
            ("LINEBELOW", (0, -1), (-1, -1), 1.1, colors.HexColor("#333333")),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ("LEFTPADDING", (0, 0), (-1, -1), 5),
            ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ]))
        return result

    def bullets(items, style=body):
        return [paragraph("- " + item, style) for item in items]

    tasks, labels = metrics["tasks"], metrics["labels"]
    forward, split, ablation = metrics["forward"], metrics["split_half"], metrics["ablation"]
    doc = SimpleDocTemplate(
        str(path), pagesize=A4, leftMargin=1.55 * cm, rightMargin=1.55 * cm,
        topMargin=1.55 * cm, bottomMargin=1.45 * cm,
        title="Cierre del análisis canónico CD-HSA",
        subject="Patrones forward, split-half y ablación",
    )
    story = []

    # 1. Decisión y alcance.
    story.extend([
        paragraph("Cierre del análisis canónico CD-HSA", title),
        paragraph("Patrones forward, fiabilidad temporal y contribución única", subtitle),
        paragraph("Decisión de cierre", heading),
        paragraph(narrative["decision"]),
        Spacer(1, 4),
        table(
            ["Elemento", "Valor"],
            [
                ["Sujetos y canales", f"{metrics['n_subjects']} sujetos; {metrics['n_channels']} canales"],
                ["Modelo latente", f"r0={metrics['r0']}; {metrics['max_specific']} específicos; CSD1+CSD2"],
                ["Condiciones", " / ".join(tasks)],
                ["Correlaciones canónicas", "CSD1=" + _fmt(metrics["selected_canonical_correlations"][0])
                 + "; CSD2=" + _fmt(metrics["selected_canonical_correlations"][1])],
                ["Q del par seleccionado", _fmt(metrics["Q_selected"])],
                ["Cómputo nuevo", "Ninguno: consolidación de productos guardados"],
            ], widths=[5.0 * cm, 12.0 * cm],
        ),
        Spacer(1, 9),
        paragraph("Alcance", subheading),
        paragraph(
            "Este documento cierra la cadena descriptiva iniciada con las influencias "
            "canal-modo y continuada con los patrones forward y sus controles. No "
            "modifica datos, direcciones latentes, hiperparámetros ni figuras. La "
            "representación espacial principal son los coeficientes del ajuste "
            "multivariante X = A Y + error; los topoplots maxabs muestran forma, no energía."
        ),
        paragraph("Criterios del cierre favorable", subheading),
    ])
    story.extend(bullets([
        "R >= 0,7 dentro de EC y MA para todos los sujetos y ambas CSD.",
        "Contraste dentro−entre >= 0,4 para todos los sujetos y ambas CSD.",
        "Delta R2 > 0 al retirar CSD1+CSD2 en todas las grabaciones.",
    ], small))
    story.extend([
        Spacer(1, 5),
        paragraph(
            "Estos criterios organizan la conclusión; no constituyen una prueba de "
            "significancia ni sustituyen una validación independiente.", small,
        ),
        PageBreak(),
    ])

    # 2. Figura forward principal.
    story.extend([
        paragraph("1. Patrones espaciales forward multivariantes", heading),
        _pdf_image(figure_paths["forward"], 17.8 * cm, 9.0 * cm),
        paragraph(
            "Figura 1. Promedio de patrones forward por condición. Figura copiada "
            "sin reescalar canales ni modificar colores.", caption,
        ),
        table(
            ["Métrica", "CSD1", "CSD2"],
            [
                ["Correlación EC–MA del mapa promedio"] + [
                    _fmt(x) for x in forward["group_mean_cross_condition_signed"]
                ],
                ["Media por sujeto de |r| EC–MA"] + [
                    _fmt(x) for x in forward["subject_cross_condition"]["mean_absolute"]
                ],
                ["Sujetos con |r| EC–MA > 0,8"] + [
                    str(x) for x in forward["subject_cross_condition"]["n_absolute_gt_0_8"]
                ],
                ["Reproducibilidad entre sujetos, EC"] + [
                    _fmt(forward["within_condition_pairwise"][f"condition_0_{label}"]["mean"])
                    for label in labels
                ],
                ["Reproducibilidad entre sujetos, MA"] + [
                    _fmt(forward["within_condition_pairwise"][f"condition_1_{label}"]["mean"])
                    for label in labels
                ],
                ["Mínimo leave-one-out del promedio, EC"] + [
                    _fmt(x) for x in forward["leave_one_subject_out_group_min"][0]
                ],
                ["Mínimo leave-one-out del promedio, MA"] + [
                    _fmt(x) for x in forward["leave_one_subject_out_group_min"][1]
                ],
            ], widths=[9.2 * cm, 3.8 * cm, 3.8 * cm],
        ),
        Spacer(1, 8),
        paragraph(
            f"R2 CV forward medio: {_fmt(metrics['mean_cv_r2'][0])} en {tasks[0]} "
            f"y {_fmt(metrics['mean_cv_r2'][1])} en {tasks[1]}. Los coeficientes "
            "están condicionados a los demás modos modelados; no constituyen "
            "localización de fuentes ni una prueba de clasificación."
        ),
        PageBreak(),
    ])

    # 3. Split-half.
    split_rows = []
    for key, label in (
        ("within_eyesclosed", f"Dentro de {tasks[0]}"),
        ("within_mathematic", f"Dentro de {tasks[1]}"),
        ("cross_condition_mean", "Cruce EC–MA"),
        ("within_minus_cross", "Contraste dentro−entre"),
    ):
        split_rows.append([label + " (media)"] + [
            _fmt(split[mode][key]["mean"]) for mode in labels
        ])
    split_rows.extend([
        ["Mínimo dentro de ambas condiciones"] + [
            _fmt(min(split[mode]["within_eyesclosed"]["min"],
                     split[mode]["within_mathematic"]["min"]))
            for mode in labels
        ],
        ["Contraste mínimo"] + [
            _fmt(split[mode]["within_minus_cross"]["min"]) for mode in labels
        ],
        ["Sujetos con contraste >= 0,4"] + [
            f"{split[mode]['n_contrast_at_least_0_4']}/{metrics['n_subjects']}"
            for mode in labels
        ],
    ])
    story.extend([
        paragraph("2. Fiabilidad temporal split-half", heading),
        _pdf_image(figure_paths["split"], 17.8 * cm, 8.6 * cm),
        paragraph(
            "Figura 2. Correlaciones entre mitades temporales dentro de condición "
            "y entre las cuatro combinaciones EC–MA.", caption,
        ),
        table(["Métrica", "CSD1", "CSD2"], split_rows,
              widths=[9.2 * cm, 3.8 * cm, 3.8 * cm]),
        Spacer(1, 8),
        paragraph(narrative["split_interpretation"]),
        paragraph(
            "Las direcciones latentes permanecen fijas y alpha procede del ajuste "
            "forward previo. Por tanto, este control evalúa fiabilidad temporal de "
            "los coeficientes, no una réplica independiente de la selección CSD.", small,
        ),
        PageBreak(),
    ])

    # 4. Ablación.
    ablation_rows = []
    for key, label in zip(ABLATION_LABELS, ("Sin CSD1", "Sin CSD2", "Sin CSD1+CSD2")):
        ablation_rows.append([label + ": Delta R2 medio"] + [
            _fmt(ablation[task][key]["mean"], 6) for task in tasks
        ])
        ablation_rows.append([label + ": positivas"] + [
            f"{ablation[task][key]['n_positive']}/{metrics['n_subjects']}" for task in tasks
        ])
    ablation_rows.append(["Percentil mediano de CSD1+CSD2 (%)"] + [
        _fmt(100 * ablation[task]["both_pair_percentile"]["median"], 1) for task in tasks
    ])
    story.extend([
        paragraph("3. Contribución única: ablación", heading),
        _pdf_image(figure_paths["ablation"], 16.4 * cm, 8.5 * cm),
        paragraph(
            "Figura 3. Pérdida de R2 CV al retirar CSD y percentil del par "
            "CSD1+CSD2 frente a los otros pares específicos.", caption,
        ),
        table(["Métrica", tasks[0], tasks[1]], ablation_rows,
              widths=[8.4 * cm, 4.2 * cm, 4.2 * cm], font_size=8.0),
        Spacer(1, 7),
        paragraph(narrative["ablation_interpretation"], small),
        PageBreak(),
    ])

    # 5. Conclusión final y límites.
    story.extend([
        paragraph("4. Conclusión y alcance final", heading),
        paragraph(narrative["central_conclusion"]),
        Spacer(1, 3),
        table(
            ["Pregunta", "Respuesta de cierre"], narrative["evidence_rows"],
            widths=[6.0 * cm, 11.0 * cm], font_size=8.0,
        ),
        Spacer(1, 7),
        paragraph("Limitaciones que permanecen", subheading),
    ])
    story.extend(bullets(narrative["limitations"], small))
    story.extend([
        Spacer(1, 5),
        paragraph(narrative["closure_note"]),
        paragraph("Trazabilidad", subheading),
        paragraph(
            "Fuentes: canonical_forward_patterns.npz, forward_split_half.npz, "
            "forward_ablation.npz y las figuras originales. Error máximo de "
            "reproducibilidad del R2 CV al repetir el cálculo por momentos: "
            f"{_sci(metrics['max_full_cv_r2_reproducibility_error'])}. "
            "No se añadieron análisis exploratorios.", small,
        ),
    ])

    def header_footer(canvas, document):
        canvas.saveState()
        width, height = A4
        canvas.setFont("Helvetica", 7.5)
        canvas.setFillColor(colors.HexColor("#777777"))
        canvas.drawString(1.55 * cm, height - 0.85 * cm, "CD-HSA — cierre post-hoc")
        canvas.drawRightString(width - 1.55 * cm, 0.75 * cm, f"Página {document.page}")
        canvas.restoreState()

    doc.build(story, onFirstPage=header_footer, onLaterPages=header_footer)


def _load_npz(path: Path) -> dict:
    with np.load(path, allow_pickle=True) as data:
        return {key: np.asarray(data[key]) for key in data.files}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--forward-dir", default=DEFAULT_FORWARD_DIR,
                        help="Resultados forward guardados; solo lectura.")
    parser.add_argument("--validation-dir", default=DEFAULT_VALIDATION_DIR,
                        help="Resultados split-half/ablación; solo lectura.")
    parser.add_argument("--out-dir", default=DEFAULT_OUT)
    parser.add_argument("--no-pdf", action="store_true",
                        help="Generar Markdown/JSON/figuras, sin PDF.")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    started = time.time()

    forward_dir = Path(args.forward_dir).expanduser().resolve()
    validation_dir = Path(args.validation_dir).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve()
    required = {
        "forward": forward_dir / "canonical_forward_patterns.npz",
        "split": validation_dir / "forward_split_half.npz",
        "ablation": validation_dir / "forward_ablation.npz",
        "forward_summary": forward_dir / "canonical_forward_summary.json",
        "validation_summary": validation_dir / "forward_validation_summary.json",
        "forward_figure": forward_dir / FIGURES[0][0],
        "split_figure": validation_dir / FIGURES[1][0],
        "ablation_figure": validation_dir / FIGURES[2][0],
    }
    missing = [str(path) for path in required.values() if not path.is_file()]
    if missing:
        return _fail("Faltan entradas: " + ", ".join(missing))
    try:
        validate_output_dir(forward_dir, out_dir)
        validate_output_dir(validation_dir, out_dir)
    except ValueError as exc:
        return _fail(str(exc))
    if out_dir.exists() and any(out_dir.iterdir()) and not args.overwrite:
        return _fail(f"La salida {out_dir} no está vacía. Usa otra carpeta o --overwrite.")
    if not args.no_pdf:
        try:
            import reportlab  # noqa: F401
            from PIL import Image  # noqa: F401
        except ImportError:
            return _fail(
                "Faltan dependencias para el PDF. Instala ReportLab con "
                "`python -m pip install reportlab==4.4.3` o usa --no-pdf."
            )

    try:
        forward = _load_npz(required["forward"])
        split = _load_npz(required["split"])
        ablation = _load_npz(required["ablation"])
        metrics = build_closure_metrics(forward, split, ablation)
        narrative = build_narrative(metrics)
        forward_summary = json.loads(required["forward_summary"].read_text(encoding="utf-8"))
        validation_summary = json.loads(required["validation_summary"].read_text(encoding="utf-8"))
        if forward_summary.get("status") != "complete" or validation_summary.get("status") != "complete":
            raise ValueError("Los análisis de entrada no están marcados como completos.")
        saved_error = float(validation_summary["max_full_cv_r2_reproducibility_error"])
        if not np.isclose(
            saved_error, metrics["max_full_cv_r2_reproducibility_error"],
            rtol=1e-8, atol=1e-12,
        ):
            raise ValueError("El resumen de validación no coincide con forward_ablation.npz.")
    except (KeyError, ValueError, TypeError, json.JSONDecodeError) as exc:
        return _fail(f"Entradas inválidas o incompatibles: {exc}")

    figure_paths = {
        "forward": out_dir / FIGURES[0][1],
        "split": out_dir / FIGURES[1][1],
        "ablation": out_dir / FIGURES[2][1],
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    for key, (_, target), source_key in zip(
        ("forward", "split", "ablation"), FIGURES,
        ("forward_figure", "split_figure", "ablation_figure"),
    ):
        shutil.copyfile(required[source_key], out_dir / target)

    markdown = build_markdown(metrics, narrative)
    (out_dir / "informe_final_cdhsa.md").write_text(markdown, encoding="utf-8")
    summary = {
        "analysis": "canonical_forward_final_closure",
        "status": "complete",
        "scope": "Final descriptive consolidation; no model fitting or EEG/Hankel reading.",
        "input_forward_dir": str(forward_dir),
        "input_validation_dir": str(validation_dir),
        "output_dir": str(out_dir),
        "metrics": metrics,
        "narrative": narrative,
        "artifacts": {
            "report_markdown": "informe_final_cdhsa.md",
            "report_pdf": None if args.no_pdf else "informe_final_cdhsa.pdf",
            "figures": [target for _, target in FIGURES],
        },
        "elapsed_seconds": time.time() - started,
    }
    if not args.no_pdf:
        write_pdf(out_dir / "informe_final_cdhsa.pdf", figure_paths, metrics, narrative)
    (out_dir / "resumen_cierre.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8",
    )
    (out_dir / "README.txt").write_text(
        f"""CIERRE FINAL DEL ANÁLISIS CANÓNICO CD-HSA
========================================

Entradas de solo lectura:
Forward:   {forward_dir}
Validación: {validation_dir}
Salida:    {out_dir}

Este producto consolida los resultados guardados. No lee EEG/Hankel, no ajusta
modelos y no repite preprocesado, A6, Step D, LOSO ni permutaciones.

Decisión: {metrics['decision']}.
El cierre favorable exige los criterios registrados en resumen_cierre.json.

Archivos:
informe_final_cdhsa.pdf  Informe final para lectura y presentación.
informe_final_cdhsa.md   Versión editable con las mismas cifras y figuras.
resumen_cierre.json      Métricas, criterios, conclusión y trazabilidad.
figura_1_patrones_forward.png  Figura principal forward, copia sin cambios.
figura_2_split_half.png        Control de fiabilidad temporal.
figura_3_ablacion.png          Control de contribución única.

Esta es la última consolidación descriptiva de esta línea. No añade evidencia
held-out ni sustituye una futura validación independiente.
""",
        encoding="utf-8",
    )
    print("=" * 72)
    print("CIERRE FINAL CD-HSA — CONSOLIDACIÓN DE RESULTADOS")
    print("=" * 72)
    print(f"Decisión: {metrics['decision']}")
    print(f"Salida:   {out_dir}")
    if not args.no_pdf:
        print(f"Informe:  {out_dir / 'informe_final_cdhsa.pdf'}")
    print(f"Resumen:  {out_dir / 'resumen_cierre.json'}")
    print(f"[OK] Completado en {time.time() - started:.1f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
