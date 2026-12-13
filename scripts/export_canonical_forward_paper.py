#!/usr/bin/env python3
"""Exporta resultados CD-HSA para el paper sin repetir cómputo científico.

Reutiliza ``canonical_forward_patterns.npz`` y ``resumen_cierre.json`` para:
1. escribir un insumo LaTeX con los resultados y sus límites de interpretación;
2. dibujar la rejilla sujetos x condiciones de patrones forward canónicos;
3. guardar los valores y métricas descriptivos de la figura.

Por defecto selecciona las cuatro direcciones canónicas MENOS compartidas,
ordenadas de menor a mayor correlación canónica (CSD1--CSD4). No selecciona
modos por su apariencia, no alinea signos para mejorar la figura y no repite
EEG, Hankel, ajustes forward, split-half ni ablaciones.

Las pruebas split-half y de ablación del cierre solamente se atribuyen a los
modos efectivamente validados en ``resumen_cierre.json``. Los modos adicionales
se etiquetan como extensión descriptiva, nunca como validación adicional.

Uso desde la raíz del repo::

    python scripts/export_canonical_forward_paper.py

Salida predeterminada: ``results/test_retest_gedai_paper_assets``.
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

from scripts.regen_specific_influence_topo import build_positions  # noqa: E402

DEFAULT_FORWARD_DIR = "results/test_retest_gedai_forward_patterns"
DEFAULT_CLOSURE_DIR = "results/test_retest_gedai_final_report"
DEFAULT_OUT = "results/test_retest_gedai_paper_assets"


def _fail(message: str) -> int:
    print(f"[ERROR] {message}", file=sys.stderr)
    return 1


def _stats(values) -> dict:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        raise ValueError("No hay valores finitos para resumir.")
    return {
        "n": int(len(values)), "mean": float(np.mean(values)),
        "median": float(np.median(values)), "min": float(np.min(values)),
        "max": float(np.max(values)),
    }


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.std() <= np.finfo(float).eps or b.std() <= np.finfo(float).eps:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def normalize_columns(values: np.ndarray) -> np.ndarray:
    """Normaliza cada mapa por su máximo absoluto, sin cambiar su signo."""
    values = np.asarray(values, dtype=float)
    scale = np.max(np.abs(values), axis=-2, keepdims=True)
    if np.any(scale <= np.finfo(float).eps):
        raise ValueError("Hay un patrón constante o nulo; no se normaliza.")
    return values / scale


def select_least_shared_patterns(forward: dict, n_modes: int) -> dict:
    """Extrae modos por correlación canónica, nunca por apariencia visual."""
    patterns = np.asarray(forward["all_activation_patterns_per_sd"], dtype=float)
    subjects = np.asarray(forward["subjects"], dtype=int)
    tasks = [str(x) for x in np.asarray(forward["tasks"]).tolist()]
    channels = [str(x) for x in np.asarray(forward["ch_names"]).tolist()]
    correlations = np.asarray(forward["canonical_correlations"], dtype=float)
    r0, max_specific = int(forward["r0"]), int(forward["max_specific"])
    if len(tasks) != 2 or patterns.shape != (
        len(subjects), 2, len(channels), r0 + max_specific
    ):
        raise ValueError("Shapes incompatibles en los patrones forward guardados.")
    if (
        correlations.shape != (max_specific,)
        or not np.all(np.isfinite(correlations))
        or not np.all(np.isfinite(patterns))
    ):
        raise ValueError("Correlaciones canónicas o patrones inválidos.")
    if not 1 <= n_modes <= max_specific:
        raise ValueError(f"n_modes debe estar entre 1 y {max_specific}.")
    selected = np.argsort(correlations, kind="stable")[:n_modes]
    weights = normalize_columns(patterns[:, :, :, r0 + selected])
    return {
        "patterns_per_sd": patterns[:, :, :, r0 + selected],
        "patterns_maxabs": weights,
        "selected_indices": selected,
        "canonical_correlations": correlations[selected],
        "subjects": subjects, "tasks": tasks, "ch_names": channels,
        "mode_labels": [f"CSD{j + 1}" for j in range(n_modes)],
        "r0": r0, "max_specific": max_specific,
    }


def descriptive_metrics(selected: dict, validated_indices: np.ndarray) -> dict:
    """Cuantifica semejanza sin mezclar sujetos ni condiciones."""
    patterns = selected["patterns_maxabs"]
    subjects, tasks = selected["subjects"], selected["tasks"]
    n_subjects = len(subjects)
    if n_subjects < 2:
        raise ValueError("Se requieren al menos dos sujetos para las métricas descriptivas.")
    group_mean = np.mean(patterns, axis=0)
    result = []
    for j, label in enumerate(selected["mode_labels"]):
        cross = np.asarray([
            _corr(patterns[s, 0, :, j], patterns[s, 1, :, j])
            for s in range(n_subjects)
        ])
        if not np.all(np.isfinite(cross)):
            raise ValueError(f"{label}: correlaciones EC--MA no finitas.")
        within = {}
        for c, task in enumerate(tasks):
            pairwise = np.asarray([
                _corr(patterns[a, c, :, j], patterns[b, c, :, j])
                for a, b in itertools.combinations(range(n_subjects), 2)
            ])
            if not np.all(np.isfinite(pairwise)):
                raise ValueError(f"{label}/{task}: correlaciones entre sujetos no finitas.")
            within[task] = _stats(pairwise)
        loo = np.empty((2, n_subjects))
        for c in range(2):
            for excluded in range(n_subjects):
                keep = np.arange(n_subjects) != excluded
                reduced = np.mean(patterns[keep, c, :, j], axis=0)
                loo[c, excluded] = _corr(group_mean[c, :, j], reduced)
        if not np.all(np.isfinite(loo)):
            raise ValueError(f"{label}: correlaciones leave-one-out no finitas.")
        group_cross = _corr(group_mean[0, :, j], group_mean[1, :, j])
        if not np.isfinite(group_cross):
            raise ValueError(f"{label}: correlación EC--MA del promedio no finita.")
        result.append({
            "label": label,
            "canonical_index_zero_based": int(selected["selected_indices"][j]),
            "canonical_correlation": float(selected["canonical_correlations"][j]),
            "validated_by_split_half_and_ablation": bool(
                selected["selected_indices"][j] in validated_indices
            ),
            "group_mean_cross_condition_signed": group_cross,
            "subject_cross_condition": {
                "mean_signed": float(np.mean(cross)),
                "mean_absolute": float(np.mean(np.abs(cross))),
                "median_absolute": float(np.median(np.abs(cross))),
                "n_absolute_gt_0_8": int(np.sum(np.abs(cross) > 0.8)),
            },
            "within_condition_pairwise": within,
            "leave_one_subject_out_group_min": np.min(loo, axis=1).tolist(),
        })
    return {
        "n_subjects": n_subjects, "tasks": tasks,
        "selection_rule": "lowest canonical correlations; no visual selection",
        "normalization": "maxabs independently per subject, condition and mode",
        "sign_policy": "canonical signs preserved; no sign optimization",
        "modes": result,
    }


def _fmt(value: float, digits: int = 4) -> str:
    return f"{float(value):.{digits}f}".replace(".", ",")


def _tex(text: str) -> str:
    replacements = {
        "\\": r"\textbackslash{}", "&": r"\&", "%": r"\%",
        "_": r"\_", "#": r"\#", "{": r"\{", "}": r"\}",
        "$": r"\$", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
    }
    return "".join(replacements.get(char, char) for char in str(text))


def _validated_closure_metrics(closure: dict) -> dict:
    """Impide que un cierre corrupto se convierta en afirmaciones del paper."""
    metrics = closure["metrics"]
    tasks, labels = metrics["tasks"], metrics["labels"]
    n = int(metrics["n_subjects"])
    if not metrics["closure_supported"]:
        raise ValueError("El cierre no es favorable; no se redacta un informe favorable.")
    if tasks != ["eyesclosed", "mathematic"] or labels != ["CSD1", "CSD2"]:
        raise ValueError("El cierre debe contener EC/MA y CSD1/CSD2 en el orden canónico.")
    for label in labels:
        split = metrics["split_half"][label]
        for key in ("within_eyesclosed", "within_mathematic"):
            if float(split[key]["min"]) < 0.7:
                raise ValueError(f"{label}/{key}: no todos los sujetos alcanzan r>=0.7.")
        if float(split["within_minus_cross"]["min"]) < 0.4:
            raise ValueError(f"{label}: no todos los sujetos alcanzan contraste>=0.4.")
        for key in (
            "n_within_ec_at_least_0_7", "n_within_ma_at_least_0_7",
            "n_contrast_at_least_0_4",
        ):
            if key in split and int(split[key]) != n:
                raise ValueError(f"{label}/{key}: el criterio no se cumple en todos los sujetos.")
    for task in tasks:
        for key in ("without_CSD1", "without_CSD2", "without_CSD1_CSD2"):
            item = metrics["ablation"][task][key]
            if int(item["n_positive"]) != n or float(item["mean"]) <= 0.0:
                raise ValueError(f"{task}/{key}: la ablación no es positiva en todas las grabaciones.")
    return metrics


def build_report(closure: dict, figure_metrics: dict, session_label: str) -> str:
    """Fragmento LaTeX factual para otra IA; no añade inferencia nueva."""
    metrics = _validated_closure_metrics(closure)
    forward = metrics["forward"]
    split, ablation = metrics["split_half"], metrics["ablation"]
    tasks, labels = metrics["tasks"], metrics["labels"]
    lines = [
        "% Insumo factual para redactar la sección de Resultados.",
        "% No convertir estos resultados descriptivos en clasificación o localización de fuentes.",
        "% Requiere booktabs; las cifras proceden de resumen_cierre.json.",
        "",
        r"\subsection*{Diseño del análisis y representación forward}",
        "",
        f"Se analizaron {metrics['n_subjects']} sujetos de {_tex(session_label)}, "
        f"con {metrics['n_channels']} canales y las condiciones {_tex(tasks[0])} (EC) y "
        f"{_tex(tasks[1])} (MA). El modelo incluyó {metrics['r0']} modos comunes y "
        f"{metrics['max_specific']} direcciones específicas canónicas. Los resultados "
        "principales se refieren a CSD1 y CSD2, las dos direcciones menos compartidas, "
        f"con correlaciones canónicas {_fmt(metrics['selected_canonical_correlations'][0])} y "
        f"{_fmt(metrics['selected_canonical_correlations'][1])}, respectivamente. "
        f"El valor de $Q$ del par fue {_fmt(metrics['Q_selected'])}.",
        "",
        "Los patrones espaciales se estimaron mediante el ajuste multivariante "
        r"$X(t)=AY(t)+\varepsilon(t)$, con regularización ridge seleccionada por "
        "validación cruzada con bloques temporales. Los coeficientes representan "
        "unidades de canal por una desviación estándar del modo. Para las figuras "
        "se aplicó normalización max-abs; por tanto, los colores describen forma "
        "espacial y no energía ni varianza explicada.",
        "",
        r"\subsection*{Patrones forward multivariantes}",
        "",
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Resultados espaciales de los patrones forward.}",
        r"\begin{tabular}{lcc}",
        r"\toprule",
        r"Métrica & CSD1 & CSD2 \\",
        r"\midrule",
        "Correlación EC--MA del mapa promedio & "
        + " & ".join(_fmt(x) for x in forward["group_mean_cross_condition_signed"]) + r" \\",
        "Media por sujeto de $|r|$ EC--MA & "
        + " & ".join(_fmt(x) for x in forward["subject_cross_condition"]["mean_absolute"]) + r" \\",
        "Sujetos con $|r|>0{,}8$ & "
        + " & ".join(str(x) for x in forward["subject_cross_condition"]["n_absolute_gt_0_8"]) + r" \\",
        "Reproducibilidad entre sujetos, EC & "
        + " & ".join(_fmt(forward["within_condition_pairwise"][f"condition_0_{x}"]["mean"]) for x in labels) + r" \\",
        "Reproducibilidad entre sujetos, MA & "
        + " & ".join(_fmt(forward["within_condition_pairwise"][f"condition_1_{x}"]["mean"]) for x in labels) + r" \\",
        "Mínimo leave-one-out del promedio, EC & "
        + " & ".join(_fmt(x) for x in forward["leave_one_subject_out_group_min"][0]) + r" \\",
        "Mínimo leave-one-out del promedio, MA & "
        + " & ".join(_fmt(x) for x in forward["leave_one_subject_out_group_min"][1]) + r" \\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        "",
        f"El $R^2$ forward medio de validación cruzada fue "
        f"{_fmt(metrics['mean_cv_r2'][0])} en EC y {_fmt(metrics['mean_cv_r2'][1])} en MA. "
        "Estos valores caracterizan la reconstrucción del modelo y no constituyen "
        "una medida de clasificación entre condiciones.",
        "",
        r"\subsection*{Fiabilidad temporal split-half}",
        "",
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Reproducibilidad split-half de CSD1 y CSD2.}",
        r"\begin{tabular}{lcc}",
        r"\toprule",
        r"Métrica media & CSD1 & CSD2 \\",
        r"\midrule",
    ]
    for key, title in (
        ("within_eyesclosed", "Dentro de EC"),
        ("within_mathematic", "Dentro de MA"),
        ("cross_condition_mean", "Cruce EC--MA"),
        ("within_minus_cross", "Contraste dentro--entre"),
    ):
        lines.append(title + " & " + " & ".join(
            _fmt(split[label][key]["mean"]) for label in labels
        ) + r" \\")
    lines.extend([
        r"\midrule",
        "Mínimo dentro de ambas condiciones & " + " & ".join(
            _fmt(min(split[x]["within_eyesclosed"]["min"], split[x]["within_mathematic"]["min"]))
            for x in labels
        ) + r" \\",
        "Contraste mínimo & " + " & ".join(
            _fmt(split[x]["within_minus_cross"]["min"]) for x in labels
        ) + r" \\",
        r"Sujetos con contraste $\geq 0{,}4$ & " + " & ".join(
            f"{split[x]['n_contrast_at_least_0_4']}/{metrics['n_subjects']}" for x in labels
        ) + r" \\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        "",
        rf"Los {metrics['n_subjects']} sujetos alcanzaron $r\geq0{{,}}7$ dentro de EC y dentro de MA para "
        "ambas direcciones. Split-half mantuvo fijas las direcciones latentes: "
        "valida la estabilidad temporal de los coeficientes forward, no una "
        "selección canónica independiente.",
        "",
        r"\subsection*{Contribución única evaluada mediante ablación}",
        "",
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Pérdida media de $R^2$ de validación cruzada al retirar modos.}",
        r"\begin{tabular}{lcc}",
        r"\toprule",
        r"Modelo retirado & EC & MA \\",
        r"\midrule",
    ])
    for key, title in (
        ("without_CSD1", "Sin CSD1"),
        ("without_CSD2", "Sin CSD2"),
        ("without_CSD1_CSD2", "Sin CSD1+CSD2"),
    ):
        lines.append(title + " & " + " & ".join(
            _fmt(ablation[task][key]["mean"], 6) for task in tasks
        ) + r" \\")
    lines.extend([
        r"\midrule",
        "Percentil mediano de CSD1+CSD2 (\\%) & " + " & ".join(
            _fmt(100 * ablation[task]["both_pair_percentile"]["median"], 1)
            for task in tasks
        ) + r" \\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        "",
        f"Las ablaciones individuales y conjunta fueron positivas en las "
        f"{metrics['n_subjects'] * len(tasks)} grabaciones. Al retirar CSD1+CSD2, "
        "la pérdida conjunta equivalió a "
        f"{_fmt(100 * ablation[tasks[0]]['without_CSD1_CSD2']['mean'], 3)} y "
        f"{_fmt(100 * ablation[tasks[1]]['without_CSD1_CSD2']['mean'], 3)} puntos "
        "porcentuales de $R^2$ en EC y MA. La contribución fue consistente pero "
        "modesta; la ablación mide reconstrucción, no significancia de condición.",
        "",
        r"\subsection*{Extensión descriptiva a cuatro modos y leyenda de figura}",
        "",
        "La rejilla sujeto por sujeto selecciona las cuatro correlaciones "
        "canónicas más bajas, sin inspección visual ni optimización de signos. "
        "Las medias de reproducibilidad entre sujetos y la separación EC--MA se "
        "resumen a continuación. Solamente CSD1 y CSD2 cuentan con los controles "
        "split-half y de ablación anteriores; CSD3 y CSD4 son una extensión "
        "descriptiva y no deben presentarse como validados por esos controles.",
        "",
        r"\begin{table}[htbp]",
        r"\centering",
        r"\small",
        r"\caption{Métricas descriptivas de los cuatro modos de la figura.}",
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r"Modo & $r$ EC--MA promedio & Dentro EC & Dentro MA & Control completo \\",
        r"\midrule",
    ])
    for mode in figure_metrics["modes"]:
        lines.append(
            f"{mode['label']} & {_fmt(mode['group_mean_cross_condition_signed'])} & "
            f"{_fmt(mode['within_condition_pairwise'][tasks[0]]['mean'])} & "
            f"{_fmt(mode['within_condition_pairwise'][tasks[1]]['mean'])} & "
            + ("Sí" if mode["validated_by_split_half_and_ablation"] else "No")
            + r" \\"
        )
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        "",
        r"\textbf{Leyenda propuesta.} Patrones forward multivariantes de las "
        "cuatro direcciones específicas canónicas menos compartidas. Cada fila "
        "corresponde a un sujeto y cada bloque a una condición. Los mapas se "
        "normalizaron independientemente por sujeto, condición y modo mediante "
        "max-abs y conservan los signos de la parametrización canónica. La escala "
        "representa forma espacial relativa, no amplitud absoluta, energía ni "
        "localización de fuentes. La selección se realizó exclusivamente por "
        "correlación canónica, sin escoger modos por apariencia.",
        "",
        r"\subsection*{Límites obligatorios para la redacción}",
        "",
        r"\begin{itemize}",
        r"\item Los resultados son descriptivos y post-hoc; no demuestran clasificación EC/MA.",
        r"\item No prueban redes anatómicas independientes ni localización de fuentes.",
        r"\item No añaden evidencia held-out equivalente para MA.",
        r"\item CSD3 y CSD4 no recibieron split-half ni ablación en este análisis.",
        r"\item Estos resultados pertenecen a la sesión indicada y no deben extrapolarse a otra sesión sin replicación.",
        r"\end{itemize}",
        "",
    ])
    return "\n".join(lines)


def plot_subject_condition_grid(
    selected: dict, png_path: Path, pdf_path: Path,
    montage: str, dpi: int, session_label: str, topo_res: int = 256,
) -> list[str]:
    """Figura S x 2 con interpolación cúbica y escala común [-1, 1].

    ``topo_res`` controla solamente la malla de renderizado de MNE; no altera
    los patrones. Una malla fina evita el aspecto pixelado al ampliar los mapas.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import mne
    from matplotlib import cm, colors

    patterns = selected["patterns_maxabs"]
    subjects, tasks = selected["subjects"], selected["tasks"]
    labels = selected["mode_labels"]
    n_subjects, _, _, n_modes = patterns.shape
    pos, kept, dropped = build_positions(selected["ch_names"], montage)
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
                f"S{subjects[s]:02d} | {task}", ha="center", va="top",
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
        f"Patrones forward canónicos — {session_label}",
        fontsize=16, fontweight="bold", y=0.998,
    )
    scalar = cm.ScalarMappable(norm=colors.Normalize(-1.0, 1.0), cmap="RdBu_r")
    # Un eje dedicado evita que colorbar reajuste las celdas y desplace sus etiquetas.
    colorbar_axis = fig.add_axes([0.20, 0.015, 0.60, 0.005])
    colorbar = fig.colorbar(scalar, cax=colorbar_axis, orientation="horizontal")
    colorbar.set_label("Patrón forward normalizado (max-abs)", fontsize=10)
    fig.savefig(png_path, dpi=dpi, facecolor="white")
    fig.savefig(pdf_path, facecolor="white")
    plt.close(fig)
    return dropped


def _load_npz(path: Path) -> dict:
    # Los artefactos contienen arrays numéricos y Unicode; no requieren pickle.
    with np.load(path, allow_pickle=False) as data:
        return {key: np.asarray(data[key]) for key in data.files}


def _validate_output(out_dir: Path, inputs: list[Path]) -> None:
    for input_dir in inputs:
        if (
            out_dir == input_dir or input_dir in out_dir.parents
            or out_dir in input_dir.parents
        ):
            raise ValueError(
                f"La salida debe ser independiente de las entradas: {out_dir}."
            )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--forward-dir", default=DEFAULT_FORWARD_DIR)
    parser.add_argument("--closure-dir", default=DEFAULT_CLOSURE_DIR)
    parser.add_argument("--out-dir", default=DEFAULT_OUT)
    parser.add_argument("--n-modes", type=int, default=4)
    parser.add_argument("--session-label", default="session2")
    parser.add_argument("--montage", default="standard_1020")
    parser.add_argument("--dpi", type=int, default=220)
    parser.add_argument(
        "--topo-res", type=int, default=256,
        help="Resolución de cada malla topográfica; solo afecta al dibujo.",
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    if args.topo_res < 64:
        return _fail("--topo-res debe ser al menos 64.")
    started = time.time()

    forward_dir = Path(args.forward_dir).expanduser().resolve()
    closure_dir = Path(args.closure_dir).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve()
    forward_path = forward_dir / "canonical_forward_patterns.npz"
    closure_path = closure_dir / "resumen_cierre.json"
    if not forward_path.is_file() or not closure_path.is_file():
        return _fail(f"Faltan entradas: {forward_path} o {closure_path}.")
    try:
        _validate_output(out_dir, [forward_dir, closure_dir])
    except ValueError as exc:
        return _fail(str(exc))
    if out_dir.exists() and any(out_dir.iterdir()) and not args.overwrite:
        return _fail(f"La salida {out_dir} no está vacía; usa otra o --overwrite.")

    try:
        forward = _load_npz(forward_path)
        closure = json.loads(closure_path.read_text(encoding="utf-8"))
        if closure.get("status") != "complete":
            raise ValueError("El cierre no está marcado como completo.")
        if not closure["metrics"]["closure_supported"]:
            raise ValueError("Este exportador requiere un cierre favorable verificado.")
        selected = select_least_shared_patterns(forward, args.n_modes)
        validated = np.asarray(forward["selected_canonical_indices"], dtype=int)
        if selected["subjects"].tolist() != [
            int(x) for x in closure["metrics"]["subjects"]
        ] or selected["tasks"] != closure["metrics"]["tasks"]:
            raise ValueError("Los metadatos del cierre y forward no coinciden.")
        figure_metrics = descriptive_metrics(selected, validated)
        report = build_report(closure, figure_metrics, args.session_label)
    except (KeyError, ValueError, TypeError, json.JSONDecodeError) as exc:
        return _fail(f"Entradas inválidas: {exc}")

    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_dir / "patrones_forward_20x2.npz",
        selected_patterns_maxabs=selected["patterns_maxabs"],
        selected_patterns_per_sd=selected["patterns_per_sd"],
        selected_canonical_indices=selected["selected_indices"],
        canonical_correlations=selected["canonical_correlations"],
        subjects=selected["subjects"], tasks=np.asarray(selected["tasks"]),
        ch_names=np.asarray(selected["ch_names"]),
        mode_labels=np.asarray(selected["mode_labels"]),
        r0=selected["r0"], max_specific=selected["max_specific"],
        validated_canonical_indices=validated,
    )
    (out_dir / "metricas_figura_20x2.json").write_text(
        json.dumps(figure_metrics, indent=2, ensure_ascii=False), encoding="utf-8",
    )
    (out_dir / "resultados_para_paper.tex").write_text(report, encoding="utf-8")
    try:
        dropped = plot_subject_condition_grid(
            selected, out_dir / "patrones_forward_20x2.png",
            out_dir / "patrones_forward_20x2.pdf",
            args.montage, args.dpi, args.session_label, topo_res=args.topo_res,
        )
    except (ImportError, RuntimeError, ValueError) as exc:
        return _fail(f"No se pudo generar la figura: {exc}")
    manifest = {
        "analysis": "canonical_forward_paper_assets", "status": "complete",
        "session_label": args.session_label,
        "input_forward": str(forward_path), "input_closure": str(closure_path),
        "output_dir": str(out_dir), "n_modes": args.n_modes,
        "topomap_rendering": {
            "image_interp": "cubic", "extrapolate": "head", "res": args.topo_res,
        },
        "dropped_channels_without_montage_position": dropped,
        "artifacts": [
            "resultados_para_paper.tex", "patrones_forward_20x2.png",
            "patrones_forward_20x2.pdf", "patrones_forward_20x2.npz",
            "metricas_figura_20x2.json",
        ],
        "elapsed_seconds": time.time() - started,
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8",
    )
    print("=" * 72)
    print("RECURSOS CD-HSA PARA EL PAPER")
    print(f"Sesión: {args.session_label}; modos: {args.n_modes}")
    print(f"Informe: {out_dir / 'resultados_para_paper.tex'}")
    print(f"Figura:  {out_dir / 'patrones_forward_20x2.png'}")
    print(f"[OK] Completado en {time.time() - started:.1f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
