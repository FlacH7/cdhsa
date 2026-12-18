#!/usr/bin/env python3
"""Promedio grupal de los N modos menos compartidos, sin recalcular nada.

Reutiliza ``canonical_forward_patterns.npz`` (que ya guarda los patrones de
todos los modos específicos en ``all_activation_patterns_per_sd``) y las
mismas funciones del repo: selección por correlación canónica del exportador
y dibujo ``plot_paired_topoplots`` del análisis forward.

Colocar este archivo dentro de ``scripts/`` del repo y ejecutar desde la
raíz::

    python scripts/plot_group_average_n_modes.py \
        --forward-npz results/test_retest_gedai_session1_forward_patterns/canonical_forward_patterns.npz \
        --out-png results/test_retest_gedai_session1_paper_assets_8modes/group_average_forward_topoplots_8modes.png \
        --n-modes 8

La selección de modos es idéntica a la de ``export_canonical_forward_paper.py``
con el mismo ``--n-modes``, así que las direcciones mostradas coinciden con las
de la rejilla 20x2.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.analyze_canonical_forward_patterns import plot_paired_topoplots  # noqa: E402
from scripts.export_canonical_forward_paper import (  # noqa: E402
    _load_npz,
    select_least_shared_patterns,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--forward-npz", required=True,
                        help="canonical_forward_patterns.npz del análisis forward.")
    parser.add_argument("--out-png", required=True)
    parser.add_argument("--n-modes", type=int, default=8,
                        help="Modos menos compartidos a promediar (default: 8).")
    parser.add_argument("--montage", default="standard_1020")
    parser.add_argument("--dpi", type=int, default=150)
    args = parser.parse_args(argv)

    forward_path = Path(args.forward_npz).expanduser().resolve()
    if not forward_path.is_file():
        print(f"[ERROR] No existe: {forward_path}", file=sys.stderr)
        return 1
    forward = _load_npz(forward_path)
    try:
        selected = select_least_shared_patterns(forward, args.n_modes)
    except ValueError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1

    # Media entre sujetos de los patrones maxabs: (C, canales, n_modes).
    group_mean = np.nanmean(selected["patterns_maxabs"], axis=0)
    n_subjects = len(selected["subjects"])

    out_png = Path(args.out_png).expanduser().resolve()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plot_paired_topoplots(
        group_mean, selected["ch_names"], selected["tasks"],
        selected["mode_labels"], out_png,
        f"Promedio de {n_subjects} sujetos — "
        f"{args.n_modes} direcciones menos compartidas",
        montage=args.montage, dpi=args.dpi,
    )
    print(f"[OK] {out_png}")
    print("Modos (índices canónicos 0-based): "
          + ", ".join(str(int(i)) for i in selected["selected_indices"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
