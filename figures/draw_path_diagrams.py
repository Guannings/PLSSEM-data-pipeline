"""
Draw the TPB structural path diagram from the PLS-SEM results.

Renders the 4-construct baseline model (AT, SN, PBC, BI) with its 5 structural
paths, reading the coefficients from the paths table written by
analysis/run_plssem.R. Each path is labelled with its coefficient and
significance stars; supported paths (hypothesised sign and a 95% bootstrap
interval that excludes zero) are drawn solid, the others dashed.

Usage (from the repo root, after running the R analysis):
    python figures/draw_path_diagrams.py
    python figures/draw_path_diagrams.py --survey survey_b --group female
    python figures/draw_path_diagrams.py --paths results/demographics_paths.csv \
        --out results/path_diagram.png
"""

import argparse
import math
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

# --- layout -----------------------------------------------------------
NODES = {"AT": (1.0, 4.5), "SN": (1.0, 0.5), "PBC": (4.5, 2.5), "BI": (8.0, 2.5)}
NODE_W, NODE_H = 1.2, 0.8
PATHS_GEOM = {                       # path -> (start, end, curve_rad)
    "AT->PBC": ("AT", "PBC", 0.0),
    "SN->PBC": ("SN", "PBC", 0.0),
    "AT->BI":  ("AT", "BI", -0.18),
    "SN->BI":  ("SN", "BI",  0.18),
    "PBC->BI": ("PBC", "BI", 0.0),
}


def load_paths(csv_path, survey, group, model="baseline"):
    """Read one model's paths: {"AT->PBC": (coefficient, stars, supported)}."""
    if not os.path.exists(csv_path):
        raise FileNotFoundError(
            f"{csv_path} not found. Run `Rscript analysis/run_plssem.R` first, "
            f"or point --paths at a paths table.")
    table = pd.read_csv(csv_path)
    rows = table[(table["Survey"] == survey) & (table["Group"] == group)
                 & (table["Model"] == model)]
    if rows.empty:
        raise ValueError(f"no rows for survey={survey}, group={group}, model={model} "
                         f"in {csv_path}")
    paths = {f"{r.From}->{r.To}": (float(r.Beta), str(r.Sig), r.Supported == "yes")
             for r in rows.itertuples()}
    missing = set(PATHS_GEOM) - set(paths)
    if missing:
        raise ValueError(f"paths missing from {csv_path}: {sorted(missing)}")
    return paths, int(rows["N"].iloc[0])


def label_text(coef, sig):
    """What is printed on an arrow: the coefficient, then its stars if any."""
    return f"{coef:.2f}{'' if sig == 'ns' else sig}"


def edge_point(start, end, w=NODE_W, h=NODE_H):
    """Where the line from `start` to `end` exits the `start` rectangle."""
    sx, sy = start
    ex, ey = end
    dx, dy = ex - sx, ey - sy
    dx = dx if abs(dx) > 1e-9 else 1e-9
    dy = dy if abs(dy) > 1e-9 else 1e-9
    t = min((w / 2) / abs(dx), (h / 2) / abs(dy))
    return sx + t * dx, sy + t * dy


def draw_node(ax, name, x, y):
    ax.add_patch(FancyBboxPatch(
        (x - NODE_W / 2, y - NODE_H / 2), NODE_W, NODE_H,
        boxstyle="round,pad=0.05,rounding_size=0.15",
        edgecolor="#1F4E78", facecolor="#DCEEFB", linewidth=2.0, zorder=3))
    ax.text(x, y, name, ha="center", va="center",
            fontsize=18, fontweight="bold", color="#1F4E78", zorder=4)


def draw_path(ax, start, end, coef, sig, supported, curve):
    sx, sy = edge_point(NODES[start], NODES[end])
    ex, ey = edge_point(NODES[end], NODES[start])
    color = "#1F4E78" if supported else "#999999"
    style = "-" if supported else (0, (4, 3))
    lw = 2.6 if supported else 1.4
    ax.add_patch(FancyArrowPatch(
        (sx, sy), (ex, ey), arrowstyle="-|>", mutation_scale=22,
        connectionstyle=f"arc3,rad={curve}",
        linewidth=lw, linestyle=style, color=color, zorder=2))

    mx, my = (sx + ex) / 2, (sy + ey) / 2
    dx, dy = ex - sx, ey - sy
    if curve:
        # a curved arrow bends towards (dy, -dx); its mid-point sits half that
        # offset away from the straight line, and the label goes on it
        lx, ly = mx + 0.5 * curve * dy, my - 0.5 * curve * dx
    else:
        # a straight arrow gets its label just beside the mid-point
        dist = math.hypot(dx, dy) or 1.0
        lx, ly = mx - dy / dist * 0.32, my + dx / dist * 0.32
    ax.text(lx, ly, label_text(coef, sig),
            ha="center", va="center", fontsize=13,
            color=color, fontweight="bold" if supported else "normal",
            bbox=dict(boxstyle="round,pad=0.2", facecolor="white",
                      edgecolor="none", alpha=0.95), zorder=5)


def draw_diagram(title, paths, out_path):
    fig, ax = plt.subplots(figsize=(10.5, 5.5))
    ax.set_xlim(0, 9.5)
    ax.set_ylim(-0.6, 5.5)
    ax.set_aspect("equal")
    ax.axis("off")

    for key, (start, end, curve) in PATHS_GEOM.items():
        coef, sig, supported = paths[key]
        draw_path(ax, start, end, coef, sig, supported, curve)
    for name, (x, y) in NODES.items():
        draw_node(ax, name, x, y)

    ax.set_title(title, fontsize=15, fontweight="bold", pad=10)
    n_sup = sum(1 for key in PATHS_GEOM if paths[key][2])
    ax.text(4.75, -0.4,
            f"Solid = supported (positive, 95% bootstrap interval excludes zero): "
            f"{n_sup}/5     Dashed = not supported: {5 - n_sup}/5",
            ha="center", va="center", fontsize=10, color="#404040")

    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"saved: {out_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--paths", default="r_results/demographics_paths.csv",
                        help="paths table written by analysis/run_plssem.R")
    parser.add_argument("--survey", default="survey_a")
    parser.add_argument("--group", default="full")
    parser.add_argument("--out", default=None,
                        help="output image (default: figures_output/path_diagram_<survey>_<group>.png)")
    parser.add_argument("--note", default="synthetic data",
                        help="shown in the title; say what the data is")
    args = parser.parse_args()

    try:
        paths, n = load_paths(args.paths, args.survey, args.group)
    except (FileNotFoundError, ValueError) as err:
        print(f"ERROR: {err}")
        return 1
    out_path = args.out or os.path.join(
        "figures_output", f"path_diagram_{args.survey}_{args.group}.png")
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    draw_diagram(f"TPB baseline model: {args.survey}, {args.group} sample, "
                 f"N = {n} ({args.note})", paths, out_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
