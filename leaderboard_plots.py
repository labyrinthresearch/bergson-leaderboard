"""Render leaderboard dot plots from data.json (see update_data.py).

Writes figures/lds_leaderboard.png and figures/qld_leaderboard.png in the style
of the announcement-thread plot.
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
MUTED = "#898781"
GRID = "#e1e0d9"

FAMILIES = {
    "magic": ("#2a78d6", "Metadifferentiation"),
    "influence": ("#eb6834", "Influence function"),
    "projected": ("#1baf7a", "Projected influence function"),
    "rawgrad": ("#eda100", "Gradient"),
    "nongrad": ("#4a3aa7", "Gradient-free baseline"),
}

# (label, family, LDS (lo, hi), QLD (lo, hi), per-token QLD (lo, hi) or None)
ROWS = [
    (m["label"], m["family"], m["lds"], m.get("qld"), m.get("token"))
    for m in json.loads((Path(__file__).resolve().parent / "data.json").read_text())["methods"]
    if "lds" in m
]

plt.rcParams.update({
    "font.family": "sans-serif",
    "text.color": INK,
    "axes.edgecolor": GRID,
    "xtick.color": MUTED,
    "ytick.color": INK,
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
})


def family_legend(ax):
    handles = [Patch(facecolor=c, edgecolor="none") for c, _ in FAMILIES.values()]
    labels = [name for _, name in FAMILIES.values()]
    return ax.legend(
        handles, labels,
        loc="lower left", bbox_to_anchor=(-0.52, 1.01), ncol=5,
        frameon=False, fontsize=11.5, handlelength=1.0, handleheight=1.0,
        columnspacing=1.3, handletextpad=0.5, borderaxespad=0,
    )


def style_axes(ax, n_rows):
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=GRID, linewidth=1)
    ax.tick_params(axis="both", length=0)
    ax.set_ylim(n_rows - 0.5, -0.5)
    ax.set_yticks(range(n_rows))


def draw_point(ax, x, lo, hi, y, color, label_at=None, open_marker=False):
    ax.errorbar(
        x, y, xerr=[[x - lo], [hi - x]], fmt="none",
        ecolor=color, elinewidth=1.6, capsize=3, capthick=1.6, zorder=3,
    )
    face = SURFACE if open_marker else color
    ax.plot(
        x, y, "o", markersize=7.5, markerfacecolor=face,
        markeredgecolor=color, markeredgewidth=1.6, zorder=4,
    )
    if label_at is not None:
        ax.annotate(
            f"{x:.3f}", (label_at, y), xytext=(6, 0),
            textcoords="offset points", va="center", ha="left",
            fontsize=11.5, color=INK, zorder=5,
        )


def lds_plot(out: Path):
    rows = sorted(ROWS, key=lambda r: r[2][0], reverse=True)
    fig, ax = plt.subplots(figsize=(12, 0.45 * len(rows)))
    style_axes(ax, len(rows))
    for y, (label, family, (lds, lo, hi), _, _) in enumerate(rows):
        draw_point(ax, lds, lo, hi, y, FAMILIES[family][0], label_at=hi)
    ax.set_yticklabels([r[0] for r in rows], fontsize=12.5)
    ax.set_xlim(0, 1.05)
    ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.tick_params(axis="x", labelsize=12)
    ax.set_xlabel("LDS (95% CI)", fontsize=13, color=INK, labelpad=8)
    family_legend(ax)
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)


def qld_plot(out: Path):
    rows = sorted((r for r in ROWS if r[3]), key=lambda r: r[3][0], reverse=True)
    fig, ax = plt.subplots(figsize=(12, 0.48 * len(rows)))
    style_axes(ax, len(rows))
    for y, (label, family, _, (qld, lo, hi), token) in enumerate(rows):
        color = FAMILIES[family][0]
        y_seq = y - 0.18 if token else y
        draw_point(ax, qld, lo, hi, y_seq, color, label_at=hi)
        if token:
            tok, tlo, thi = token
            draw_point(ax, tok, tlo, thi, y + 0.18, color, label_at=thi,
                       open_marker=True)
    ax.set_yticklabels([r[0] for r in rows], fontsize=12.5)
    ax.set_xscale("log")
    ax.set_xlim(0.004, 2.6)
    ticks = [0.01, 0.03, 0.1, 0.3, 1.0]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t:g}" for t in ticks], fontsize=12)
    ax.minorticks_off()
    ax.set_xlabel("Proponent QLD (95% CI, log scale)", fontsize=13,
                  color=INK, labelpad=8)
    series_handles = [
        Line2D([], [], marker="o", linestyle="none", markersize=7.5,
               markerfacecolor=MUTED, markeredgecolor=MUTED),
        Line2D([], [], marker="o", linestyle="none", markersize=7.5,
               markerfacecolor=SURFACE, markeredgecolor=MUTED,
               markeredgewidth=1.6),
    ]
    families = family_legend(ax)
    ax.legend(
        series_handles, ["Per-sequence QLD", "Per-token QLD"],
        loc="lower right", bbox_to_anchor=(0.99, 0.02), frameon=False,
        fontsize=11.5, handletextpad=0.5, borderaxespad=0, labelcolor=INK,
    )
    ax.add_artist(families)
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight", pad_inches=0.25,
                bbox_extra_artists=(families,))
    plt.close(fig)


if __name__ == "__main__":
    figures = Path(__file__).resolve().parent / "figures"
    figures.mkdir(exist_ok=True)
    lds_plot(figures / "lds_leaderboard.png")
    qld_plot(figures / "qld_leaderboard.png")
    print(f"Wrote {figures}/lds_leaderboard.png and {figures}/qld_leaderboard.png")
