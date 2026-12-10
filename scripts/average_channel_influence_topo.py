#!/usr/bin/env python3
"""Promedia la influencia de canales para UNA condicion y ambas familias.

Lee los resultados numericos ya guardados; no vuelve a ejecutar el pipeline
ni promedia imagenes. Con una sola invocacion genera, por separado:

* modos especificos: ``channel_influence_data.npz`` (Step D);
* modos comunes: ``common_channel_influence_data.npz`` (Step A6/W0).

La condicion es obligatoria y se compara exactamente con la extraida de la
carpeta de cada resultado. Nunca se mezclan condiciones. Todos los archivos
de una media deben tener los mismos canales, modos y metadatos de modelo,
y pertenecer a la misma sesion/configuracion cuando esa informacion forma
parte del layout de resultados.

Salida por defecto: ``<root>/channel_influence_mean_<condition>/`` con una
figura y un NPZ por familia, mas ``summary.json``. Los archivos individuales
no se modifican. La escala de color se fija a [-1, 1] para no exagerar las
influencias cuando la media reduce el maximo absoluto.

Ejemplos
--------
    python scripts/average_channel_influence_topo.py \
        results/test_retest_gedai_super_subject \
        --condition eyesclosed --mode-map params/mode_map.json

    python scripts/average_channel_influence_topo.py \
        results/.../channel_influence_taskshuf20261022 \
        --condition eyesclosed --dry-run

Nota de validez: los NPZ antiguos del pipeline real no guardan el path del
modelo. Por tanto, la raiz debe corresponder a UN solo mode_map/cdhsa_arrays.
No mezcle modelos distintos: el indice y el signo de un modo no son
intercambiables entre modelos sin una alineacion previa.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from regen_specific_influence_topo import (  # noqa: E402
    _fmt_lambda,
    condition_from_dirname,
    lambdas_from_mode_map,
    plot_specific_topoplots,
)

FILENAMES = {
    "specific": "channel_influence_data.npz",
    "common": "common_channel_influence_data.npz",
}
FAMILY_TITLES = {
    "specific": "condition-specific modes (D)",
    "common": "common modes (A6/W0)",
}


@dataclass
class InfluenceData:
    path: Path
    weights: np.ndarray
    ch_names: list[str]
    labels: list[str]
    mode_indices: np.ndarray | None
    eigenvalues: np.ndarray | None
    energy: np.ndarray | None = None
    energy_frac: np.ndarray | None = None
    order_by_energy: np.ndarray | None = None


def _array(data, key, dtype=float):
    if key not in data.files:
        return None
    return np.asarray(data[key], dtype=dtype).copy()


def _strings(data, key):
    if key not in data.files:
        return None
    return [str(v) for v in data[key].tolist()]


def load_influence(path: Path, family: str) -> InfluenceData:
    """Carga y valida la estructura canonica de una familia de modos."""
    with np.load(path, allow_pickle=True) as data:
        if "influence_weights" not in data.files or "ch_names" not in data.files:
            raise ValueError(f"{path}: faltan influence_weights o ch_names.")
        weights = np.asarray(data["influence_weights"], dtype=float)
        ch_names = [str(v) for v in data["ch_names"].tolist()]

        if weights.ndim != 2 or weights.shape[0] != len(ch_names):
            raise ValueError(
                f"{path}: weights {weights.shape} incompatible con "
                f"{len(ch_names)} canales."
            )
        if weights.shape[1] < 1 or not np.all(np.isfinite(weights)):
            raise ValueError(f"{path}: weights vacios o con valores no finitos.")

        n_modes = weights.shape[1]
        if family == "specific":
            mode_indices = _array(data, "mode_indices_in_W", int)
            labels = _strings(data, "latent_dim_labels")
            if labels is None:
                if mode_indices is not None:
                    labels = [f"SM{int(j)}" for j in mode_indices]
                else:
                    labels = [f"LD{j + 1}" for j in range(n_modes)]
            eigenvalues = _array(data, "eigenvalues", float)
            energy = None
            energy_frac = None
            order_by_energy = None
        elif family == "common":
            mode_indices = np.arange(n_modes, dtype=int)
            labels = _strings(data, "common_mode_labels")
            if labels is None:
                labels = [f"CM{j}" for j in range(n_modes)]
            eigenvalues = _array(data, "lambda0", float)
            energy = _array(data, "energy", float)
            energy_frac = _array(data, "energy_frac", float)
            order_by_energy = _array(data, "order_by_energy", int)
        else:
            raise ValueError(f"Familia desconocida: {family}")

    if mode_indices is not None:
        mode_indices = np.ravel(mode_indices).astype(int)
        if len(mode_indices) != n_modes:
            raise ValueError(f"{path}: mode_indices no coincide con los modos.")
    if eigenvalues is not None:
        eigenvalues = np.ravel(eigenvalues).astype(float)
        if len(eigenvalues) != n_modes:
            raise ValueError(f"{path}: eigenvalues/lambda0 no coincide con los modos.")
    if len(labels) != n_modes:
        raise ValueError(f"{path}: {len(labels)} etiquetas para {n_modes} modos.")

    return InfluenceData(
        path=path,
        weights=weights,
        ch_names=ch_names,
        labels=labels,
        mode_indices=mode_indices,
        eigenvalues=eigenvalues,
        energy=energy,
        energy_frac=energy_frac,
        order_by_energy=order_by_energy,
    )


def discover_condition(root: Path, condition: str, family: str) -> list[Path]:
    """Descubre solo archivos de la condicion exacta y familia solicitada."""
    matches = []
    available = set()
    for path in sorted(root.rglob(FILENAMES[family])):
        condition_here = condition_from_dirname(str(path.parent))
        if condition_here:
            available.add(condition_here)
        if condition_here == condition:
            matches.append(path)
    if not matches:
        options = ", ".join(sorted(available)) or "ninguna detectada"
        raise ValueError(
            f"No hay {FILENAMES[family]} para la condicion '{condition}' "
            f"debajo de {root}. Condiciones disponibles: {options}."
        )
    return matches


def _validate_analysis_scope(items: list[InfluenceData]) -> None:
    """Evita mezclar sesiones o configuraciones del layout de runs reales."""
    scopes = set()
    for item in items:
        job_dir = item.path.parent
        if re.match(r"^from[\d.]+s_to[\d.]+s_.+$", job_dir.name):
            spec_dir = job_dir.parent.name
            session = job_dir.parent.parent.name
            scopes.add((session, spec_dir))
    if len(scopes) > 1:
        detail = ", ".join(f"{s}/{c}" for s, c in sorted(scopes))
        raise ValueError(
            "La condicion aparece en varias sesiones/configuraciones: "
            f"{detail}. Use una raiz mas especifica para cada promedio."
        )


def _validate_compatible(items: list[InfluenceData]) -> None:
    ref = items[0]
    for item in items[1:]:
        if item.ch_names != ref.ch_names:
            raise ValueError(
                f"Canales u orden distintos entre {ref.path} y {item.path}."
            )
        if item.weights.shape != ref.weights.shape:
            raise ValueError(
                f"Shapes distintos entre {ref.path} y {item.path}: "
                f"{ref.weights.shape} vs {item.weights.shape}."
            )
        if item.labels != ref.labels:
            raise ValueError(
                f"Etiquetas de modos distintas entre {ref.path} y {item.path}."
            )
        if (item.mode_indices is None) != (ref.mode_indices is None):
            raise ValueError("Metadatos de indices de modo inconsistentes.")
        if (item.mode_indices is not None
                and not np.array_equal(item.mode_indices, ref.mode_indices)):
            raise ValueError(
                f"Indices de modos distintos entre {ref.path} y {item.path}."
            )

    reference_eigenvalues = next(
        (item.eigenvalues for item in items if item.eigenvalues is not None),
        None,
    )
    if reference_eigenvalues is not None:
        for item in items:
            if item.eigenvalues is None:
                continue
            if not np.allclose(
                item.eigenvalues, reference_eigenvalues,
                rtol=1e-8, atol=1e-10, equal_nan=True,
            ):
                raise ValueError(
                    "Los autovalores no coinciden; los archivos podrian "
                    "proceder de modelos distintos."
                )


def _valid_order(order: np.ndarray | None, n_modes: int) -> bool:
    return (
        order is not None
        and np.array_equal(np.sort(np.ravel(order)), np.arange(n_modes))
    )


def _common_order(items: list[InfluenceData]) -> tuple[np.ndarray, str]:
    """Orden comun por energia media o rango medio, nunca por mezcla de columnas."""
    n_modes = items[0].weights.shape[1]
    if all(item.energy_frac is not None and len(item.energy_frac) == n_modes
           for item in items):
        mean_energy_frac = np.mean(
            np.stack([np.ravel(item.energy_frac) for item in items]), axis=0,
        )
        return np.argsort(-mean_energy_frac, kind="stable"), "mean_energy_frac"

    if all(item.energy is not None and len(item.energy) == n_modes
           for item in items):
        mean_energy = np.mean(
            np.stack([np.ravel(item.energy) for item in items]), axis=0,
        )
        return np.argsort(-mean_energy, kind="stable"), "mean_energy"

    if all(_valid_order(item.order_by_energy, n_modes) for item in items):
        ranks = []
        for item in items:
            rank = np.empty(n_modes, dtype=float)
            rank[np.ravel(item.order_by_energy)] = np.arange(n_modes)
            ranks.append(rank)
        mean_rank = np.mean(np.stack(ranks), axis=0)
        return np.argsort(mean_rank, kind="stable"), "mean_energy_rank"

    ref_order = items[0].order_by_energy
    if _valid_order(ref_order, n_modes):
        return np.ravel(ref_order).astype(int), "reference_energy_order"
    return np.arange(n_modes, dtype=int), "model_order"


def average_family(
    items: list[InfluenceData], family: str, top_k: int = 0,
) -> dict:
    """Media aritmetica de pesos normalizados, con igual peso por archivo."""
    if not items:
        raise ValueError("No hay archivos para promediar.")
    _validate_analysis_scope(items)
    _validate_compatible(items)

    stacked = np.stack([item.weights for item in items])
    mean_all = stacked.mean(axis=0)
    std_all = stacked.std(axis=0, ddof=1) if len(items) > 1 else np.zeros_like(mean_all)
    n_modes = mean_all.shape[1]

    if family == "common":
        order, selection_method = _common_order(items)
    else:
        order = np.arange(n_modes, dtype=int)
        selection_method = "model_order"
    if top_k > 0:
        order = order[:min(top_k, n_modes)]

    ref = items[0]
    eigenvalues = next(
        (item.eigenvalues for item in items if item.eigenvalues is not None),
        None,
    )
    return {
        "family": family,
        "items": items,
        "mean": mean_all[:, order],
        "std": std_all[:, order],
        "selected_indices": np.asarray(order, dtype=int),
        "labels": [ref.labels[int(j)] for j in order],
        "mode_indices": (
            ref.mode_indices[order] if ref.mode_indices is not None else None
        ),
        "eigenvalues": (
            eigenvalues[order] if eigenvalues is not None else None
        ),
        "selection_method": selection_method,
    }


def _labels_with_eigenvalues(result: dict) -> list[str]:
    labels = list(result["labels"])
    eigenvalues = result["eigenvalues"]
    if eigenvalues is None:
        return labels
    symbol = "λ0" if result["family"] == "common" else "λ"
    return [
        (
            f"{label} ({symbol}={_fmt_lambda(float(eigenvalues[j]))})"
            if np.isfinite(eigenvalues[j]) else label
        )
        for j, label in enumerate(labels)
    ]


def _save_result(result: dict, out_dir: Path, condition: str,
                 montage: str, dpi: int) -> dict:
    family = result["family"]
    items = result["items"]
    labels = _labels_with_eigenvalues(result)
    n_inputs = len(items)

    figure_path = out_dir / f"{family}_channel_influence_topo_mean.png"
    data_path = out_dir / f"{family}_channel_influence_mean_data.npz"

    plot_specific_topoplots(
        result["mean"],
        items[0].ch_names,
        figure_path,
        montage_name=montage,
        title=(
            f"Mean channel influence - {FAMILY_TITLES[family]} - "
            f"{condition} (n={n_inputs})"
        ),
        dpi=dpi,
        labels=labels,
        vmax=1.0,
    )

    payload = {
        # ``influence_weights`` mantiene compatibilidad con los plotters;
        # la clave explicita deja claro que se trata de una media.
        "influence_weights": result["mean"],
        "influence_weights_mean": result["mean"],
        "influence_weights_std": result["std"],
        "ch_names": np.asarray(items[0].ch_names),
        "mode_indices_in_model": result["selected_indices"],
        "n_inputs": np.asarray(n_inputs, dtype=int),
        "condition": np.asarray(condition),
        "mode_family": np.asarray(family),
        "selection_method": np.asarray(result["selection_method"]),
        "source_files": np.asarray([str(item.path) for item in items]),
        "method": np.asarray(
            "arithmetic_mean_of_signed_maxabs_normalized_influence"
        ),
    }
    if family == "specific":
        payload["latent_dim_labels"] = np.asarray(result["labels"])
        if result["mode_indices"] is not None:
            payload["mode_indices_in_W"] = result["mode_indices"]
        if result["eigenvalues"] is not None:
            payload["eigenvalues"] = result["eigenvalues"]
    else:
        payload["common_mode_labels"] = np.asarray(result["labels"])
        if result["eigenvalues"] is not None:
            payload["lambda0"] = result["eigenvalues"]

    np.savez_compressed(data_path, **payload)
    return {
        "n_inputs": n_inputs,
        "source_files": [str(item.path) for item in items],
        "selected_modes": result["labels"],
        "mode_indices_in_model": result["selected_indices"].tolist(),
        "selection_method": result["selection_method"],
        "figure": str(figure_path),
        "data": str(data_path),
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Promedia modos especificos y comunes por separado para una "
            "condicion, usando los NPZ ya guardados."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("root", help="Raiz de resultados a buscar recursivamente.")
    parser.add_argument(
        "--condition", required=True,
        help="Condicion exacta a promediar (por ejemplo, eyesclosed).",
    )
    parser.add_argument(
        "--mode-map", default=None,
        help="Mode map opcional para anadir lambdas a modos especificos "
             "cuando el NPZ no los guarda.",
    )
    parser.add_argument(
        "--out-dir", default=None,
        help="Directorio de salida. Por defecto: "
             "<root>/channel_influence_mean_<condition>.",
    )
    parser.add_argument(
        "--specific-top-k", type=int, default=0,
        help="Primeros K modos especificos a representar; 0 = todos.",
    )
    parser.add_argument(
        "--common-top-k", type=int, default=8,
        help="Modos comunes a representar tras ordenarlos por energia "
             "media/rango medio; 0 = todos.",
    )
    parser.add_argument("--montage", default="standard_1020")
    parser.add_argument("--dpi", type=int, default=150)
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Valida y muestra los promedios sin escribir archivos.",
    )
    return parser


def main(argv=None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.specific_top_k < 0 or args.common_top_k < 0:
        parser.error("Los valores de --specific-top-k/--common-top-k deben ser >= 0.")

    root = Path(args.root).expanduser().resolve()
    if not root.is_dir():
        print(f"[ERROR] No existe el directorio: {root}", file=sys.stderr)
        return 2
    out_dir = (
        Path(args.out_dir).expanduser().resolve() if args.out_dir
        else root / f"channel_influence_mean_{args.condition}"
    )

    try:
        results = {}
        for family, top_k in (
            ("specific", args.specific_top_k),
            ("common", args.common_top_k),
        ):
            paths = discover_condition(root, args.condition, family)
            items = [load_influence(path, family) for path in paths]
            result = average_family(items, family, top_k=top_k)

            if (family == "specific" and result["eigenvalues"] is None
                    and args.mode_map):
                lambdas = lambdas_from_mode_map(args.mode_map, args.condition)
                if lambdas is not None:
                    lambdas = np.asarray(lambdas, dtype=float)
                    if len(lambdas) != items[0].weights.shape[1]:
                        raise ValueError(
                            f"El mode_map tiene {len(lambdas)} lambdas y el NPZ "
                            f"{items[0].weights.shape[1]} modos especificos."
                        )
                    result["eigenvalues"] = lambdas[result["selected_indices"]]
            results[family] = result

        print(f"ROOT: {root}")
        print(f"CONDICION: {args.condition} (sin mezclar otras condiciones)")
        for family, result in results.items():
            print(
                f"  {family}: n={len(result['items'])}, "
                f"modos={result['labels']}, "
                f"seleccion={result['selection_method']}"
            )
        if args.dry_run:
            print(f"[DRY-RUN] Salida prevista: {out_dir}")
            return 0

        out_dir.mkdir(parents=True, exist_ok=True)
        summary = {
            "root": str(root),
            "condition": args.condition,
            "note": (
                "Media descriptiva de influencias normalizadas por archivo; "
                "no es una correlacion recalculada sobre datos concatenados."
            ),
            "families": {},
        }
        for family, result in results.items():
            summary["families"][family] = _save_result(
                result, out_dir, args.condition, args.montage, args.dpi,
            )
        summary_path = out_dir / "summary.json"
        summary_path.write_text(
            json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8",
        )
        print(f"[OK] Promedios guardados en: {out_dir}")
        print(f"[OK] Resumen: {summary_path}")
        return 0
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
