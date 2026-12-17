# -*- coding: utf-8 -*-
"""EA figure style (Emirhan Aydin) - one recognisable look for every paper figure.

Usage:
    import sys; sys.path.insert(0, r"<skill>/scripts")
    import eastyle as ea
    ea.apply(lang="tr")            # or "en"; sets rcParams + decimal separator
    fig, ax = ea.figure("double", 0.42)
    ...
    ea.panel(ax, "a", "Başlık")    # signature panel tag
    ea.save(fig, "out/fig02")      # writes fig02.png (600 dpi) + fig02.pdf

Signature rules (see SKILL.md): dark palette (navy, burgundy, petrol, purple, anthracite, olive),
copper is reserved for "best / highlight", hollow markers, train = solid / validation = dashed,
y-only dotted grid, panel tags as white letters on an anthracite rounded square, frameless legend on top.
"""
from __future__ import annotations

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Patch
from matplotlib.ticker import FuncFormatter

# ------------------------------------------------------------------ palette
NAVY = "#1B2A49"       # lacivert   - first series, loss, primary
BURGUNDY = "#7B1E3A"   # bordo      - second series, accuracy
PETROL = "#1F5C5B"     # petrol     - third series
PURPLE = "#4A2C6F"     # mor        - fourth series
ANTHRACITE = "#3B3F45" # antrasit   - text, axes, fifth series
OLIVE = "#5A6328"      # zeytin     - sixth series
SLATE = "#5B7089"      # arduvaz    - seventh series (lighter navy)
GREY = "#8A8F98"       # gri        - reference lines, individual runs
LIGHT = "#D9DBDF"      # açık gri   - grid
COPPER = "#B4632A"     # bakır      - ACCENT ONLY: best epoch, best point, medians, emphasis

SERIES = [NAVY, BURGUNDY, PETROL, PURPLE, ANTHRACITE, OLIVE, SLATE, GREY]
MARKERS = ["o", "s", "D", "^", "v", "P", "X", "h"]
DASHES = {"train": "-", "val": (0, (4.5, 2.0)), "test": (0, (1.2, 1.6)), "ref": (0, (6, 2, 1.2, 2))}
HATCHES = ["", "////", "\\\\\\\\", "xxx", "...", "---"]

# sequential map for heat maps / confusion matrices: paper white -> navy -> near-black purple
INK = LinearSegmentedColormap.from_list("ea_ink", ["#F7F7F9", "#C9CFDB", "#6E7FA0", NAVY, "#1A1530"])
# diverging map (negative burgundy, positive navy)
DIVERGE = LinearSegmentedColormap.from_list("ea_div", [BURGUNDY, "#C98A9B", "#F7F7F9", "#8396B8", NAVY])

LANG = "en"

# ------------------------------------------------------------------ text helpers
_GLOSSARY = {
    "epoch": ("Epoch", "Epok"),
    "loss": ("Loss", "Kayıp"),
    "accuracy": ("Accuracy", "Doğruluk"),
    "train loss": ("Train loss", "Eğitim kaybı"),
    "val loss": ("Validation loss", "Doğrulama kaybı"),
    "train acc": ("Train accuracy", "Eğitim doğruluğu"),
    "val acc": ("Validation accuracy", "Doğrulama doğruluğu"),
    "best epoch": ("Best epoch", "En iyi epok"),
    "true": ("True class", "Gerçek sınıf"),
    "pred": ("Predicted class", "Tahmin edilen sınıf"),
    "top1": ("Top-1 acc.", "Top-1 doğ."),
    "macro f1": ("Macro-F1", "Makro-F1"),
    "mean": ("Mean", "Ortalama"),
    "median": ("Median", "Medyan"),
    "iteration": ("Iteration", "İterasyon"),
}


def t(key: str, lang: str | None = None) -> str:
    """Translate a common label; unknown keys are returned unchanged."""
    lang = lang or LANG
    en, tr = _GLOSSARY.get(key.lower(), (key, key))
    return tr if lang == "tr" else en


def num(x: float, nd: int = 2, lang: str | None = None, pct: bool = False) -> str:
    """Number -> string with the language's decimal separator (TR: comma). pct=True prints x*100 with %."""
    lang = lang or LANG
    if pct:
        s = f"{x * 100:.{nd}f}"
        s = s.replace(".", ",") if lang == "tr" else s
        return ("%" + s) if lang == "tr" else (s + "%")
    s = f"{x:.{nd}f}"
    return s.replace(".", ",") if lang == "tr" else s


def _tick_fmt(x, pos):
    s = f"{x:g}"
    if "e" in s:
        s = f"{x:.6f}".rstrip("0").rstrip(".")
    return s.replace(".", ",") if LANG == "tr" else s


def decimal_axes(ax, which="both"):
    """Apply the language decimal separator to linear tick labels (call after setting limits)."""
    f = FuncFormatter(_tick_fmt)
    if which in ("both", "y") and ax.get_yscale() == "linear":
        ax.yaxis.set_major_formatter(f)
    if which in ("both", "x") and ax.get_xscale() == "linear":
        ax.xaxis.set_major_formatter(f)


# ------------------------------------------------------------------ global style
WIDTH = {"single": 3.5, "onehalf": 5.5, "double": 7.2}


def apply(lang: str = "en", font: str = "serif"):
    """Set rcParams for the EA style. lang: 'en' or 'tr'."""
    global LANG
    LANG = lang
    mpl.use("Agg") if mpl.get_backend().lower() not in ("agg", "pdf", "svg") else None
    serif = ["Times New Roman", "STIXGeneral", "DejaVu Serif"]
    plt.rcParams.update({
        "font.family": "serif" if font == "serif" else "sans-serif",
        "font.serif": serif,
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "mathtext.fontset": "stix",
        "font.size": 8.5, "axes.labelsize": 9, "axes.titlesize": 9,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
        "text.color": ANTHRACITE, "axes.labelcolor": ANTHRACITE,
        "axes.edgecolor": ANTHRACITE, "axes.linewidth": 0.8,
        "xtick.color": ANTHRACITE, "ytick.color": ANTHRACITE,
        "xtick.direction": "out", "ytick.direction": "out",
        "xtick.major.size": 3, "ytick.major.size": 3, "xtick.major.width": 0.8, "ytick.major.width": 0.8,
        "xtick.minor.size": 1.6, "ytick.minor.size": 1.6,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": LIGHT, "grid.linestyle": (0, (1, 2.2)),
        "grid.linewidth": 0.8, "axes.axisbelow": True,
        "axes.prop_cycle": mpl.cycler(color=SERIES),
        "lines.linewidth": 1.6, "lines.markersize": 5, "lines.markeredgewidth": 1.2,
        "patch.linewidth": 0.8,
        "legend.frameon": False, "legend.handlelength": 2.4, "legend.columnspacing": 1.4,
        "legend.borderaxespad": 0.2,
        "boxplot.medianprops.color": COPPER, "boxplot.medianprops.linewidth": 1.6,
        "figure.dpi": 110, "savefig.dpi": 600, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "axes.unicode_minus": True,
    })


def figure(width="double", aspect=0.42, nrows=1, ncols=1, **kw):
    """Create a figure with journal width ('single'|'onehalf'|'double' or inches) and height = width*aspect."""
    w = WIDTH.get(width, width) if isinstance(width, str) else width
    kw.setdefault("constrained_layout", True)
    return plt.subplots(nrows, ncols, figsize=(w, w * aspect), **kw)


def save(fig, path_no_ext: str, formats=("png", "pdf")):
    for ext in formats:
        fig.savefig(f"{path_no_ext}.{ext}")
    plt.close(fig)


# ------------------------------------------------------------------ signature elements
def panel(ax, letter: str, title: str = "", x: float = 0.0, y: float = 1.035):
    """Panel tag: white bold letter on an anthracite rounded square, then the title (left aligned, above axes)."""
    tag = ax.text(x, y, letter, transform=ax.transAxes, ha="left", va="bottom", fontsize=8.5, fontweight="bold",
                  color="white", family="sans-serif",
                  bbox=dict(boxstyle="round,pad=0.28,rounding_size=0.22", fc=ANTHRACITE, ec="none"), zorder=10)
    if title:
        ax.annotate(title, xy=(1, 0), xycoords=tag, xytext=(5, 0), textcoords="offset points",
                    ha="left", va="bottom", fontsize=8.8, color=ANTHRACITE, annotation_clip=False)
    return tag


def legend_top(target, handles=None, labels=None, ncol=None, y=1.0, **kw):
    """Frameless legend centred above an axes or a figure."""
    if handles is None:
        handles, labels = target.get_legend_handles_labels()
    ncol = ncol or len(handles)
    if isinstance(target, plt.Figure):
        return target.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, y), ncol=ncol, **kw)
    return target.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, y + 0.1), ncol=ncol, **kw)


def mk(color, marker="o", size=5.5, hollow=True):
    """Marker kwargs for plot(): hollow (white face, coloured edge) is the EA default."""
    return dict(marker=marker, markersize=size, markerfacecolor="white" if hollow else color,
                markeredgecolor=color, markeredgewidth=1.2)


def scatter_kw(color, marker="o", s=30, hollow=True):
    """kwargs for ax.scatter()."""
    return dict(marker=marker, s=s, facecolors="white" if hollow else color, edgecolors=color, linewidths=1.1, zorder=3)


def darker(c, f=0.65):
    r, g, b = to_rgb(c)
    return (r * f, g * f, b * f)


def lighter(c, f=0.55):
    r, g, b = to_rgb(c)
    return (r + (1 - r) * f, g + (1 - g) * f, b + (1 - b) * f)


def band(ax, x, lo, hi, color, alpha=0.14):
    return ax.fill_between(x, lo, hi, color=color, alpha=alpha, linewidth=0)


def highlight_point(ax, x, y, label=None, size=60):
    """Copper star used for 'best' points."""
    ax.scatter([x], [y], marker="*", s=size * 1.8, color=COPPER, edgecolors="white", linewidths=0.6, zorder=6)
    if label:
        ax.annotate(label, (x, y), xytext=(6, 6), textcoords="offset points", fontsize=7.5, color=COPPER)


def note_box(ax, text, loc="upper right", fontsize=7.4, edge=COPPER):
    """Small rounded info box (e.g. 'Top-1 / Macro-F1', 'best epoch'). loc in {'upper right','upper left','lower right','lower left'}."""
    if isinstance(loc, tuple):  # (x, y, ha, va) in axes fraction
        x, y, ha, va = loc
    else:
        xs = {"right": (0.98, "right"), "left": (0.02, "left")}
        ys = {"upper": (0.97, "top"), "lower": (0.03, "bottom"), "center": (0.5, "center")}
        v, h = loc.split()
        x, ha = xs[h]; y, va = ys[v]
    return ax.text(x, y, text, transform=ax.transAxes, ha=ha, va=va, fontsize=fontsize,
                   color=ANTHRACITE, zorder=8,
                   bbox=dict(boxstyle="round,pad=0.35,rounding_size=0.25", fc="white", ec=edge, lw=0.8, alpha=0.95))


# ------------------------------------------------------------------ bars / boxes
def bars(ax, x, heights, color, width=0.7, secondary=False, err=None, label=None, **kw):
    """EA bar: tinted fill with darker same-hue edge; secondary=True -> white face, coloured hatch."""
    if secondary:
        b = ax.bar(x, heights, width, color="white", edgecolor=color, hatch="////", linewidth=0.9, label=label, **kw)
    else:
        b = ax.bar(x, heights, width, color=color, edgecolor=darker(color), linewidth=0.8, label=label, **kw)
    if err is not None:
        ax.errorbar(x, heights, yerr=err, fmt="none", ecolor=ANTHRACITE, elinewidth=0.9, capsize=2.5, capthick=0.9, zorder=4)
    return b


def boxes(ax, data, positions=None, colors=None, widths=0.6, showfliers=True):
    """EA box plot: white body, coloured outline, copper median, small hollow grey outliers."""
    n = len(data)
    colors = colors or [NAVY] * n
    positions = positions if positions is not None else np.arange(n)
    bp = ax.boxplot(data, positions=positions, widths=widths, patch_artist=True, showfliers=showfliers,
                    flierprops=dict(marker="o", markersize=2.2, markerfacecolor="none", markeredgecolor=GREY,
                                    markeredgewidth=0.5, alpha=0.7),
                    medianprops=dict(color=COPPER, linewidth=1.6), whiskerprops=dict(color=ANTHRACITE, lw=0.8),
                    capprops=dict(color=ANTHRACITE, lw=0.8))
    for p, c in zip(bp["boxes"], colors):
        p.set_facecolor(lighter(c, 0.82)); p.set_edgecolor(c); p.set_linewidth(1.2)
    return bp


def mean_sd(ax, x, values, color=ANTHRACITE, capw=0.12):
    """Mean +/- 1 SD marker: horizontal mean tick with SD whisker (used beside individual-seed dots)."""
    v = np.asarray(values, float)
    mu, sd = v.mean(), v.std(ddof=1) if len(v) > 1 else 0.0
    ax.errorbar([x], [mu], yerr=[sd], fmt="none", ecolor=color, elinewidth=1.0, capsize=3, capthick=1.0, zorder=4)
    ax.plot([x - capw, x + capw], [mu, mu], color=color, lw=2.0, solid_capstyle="butt", zorder=4)
    return mu, sd


# ------------------------------------------------------------------ training curves (loss + acc on ONE axes)
def train_curves(ax, epochs, train_loss, val_loss, train_acc, val_acc, best_by="val_acc", best_epoch=None,
                 lang=None, loss_color=NAVY, acc_color=BURGUNDY, show_box=True, box_loc=(0.97, 0.13, "right", "bottom")):
    """Loss (left axis, navy) and accuracy (right axis, burgundy) on the same panel.
    Train = solid, validation = dashed. The best epoch gets a copper vertical line, copper dots on both
    validation curves and a note box. Returns (ax, ax_acc, best_epoch)."""
    lang = lang or LANG
    ep = np.asarray(epochs)
    vl, va = np.asarray(val_loss, float), np.asarray(val_acc, float)
    if best_epoch is None:
        i = int(np.nanargmax(va)) if best_by == "val_acc" else int(np.nanargmin(vl))
        best_epoch = ep[i]
    i = int(np.where(ep == best_epoch)[0][0])
    ax.plot(ep, train_loss, color=loss_color, ls=DASHES["train"], lw=1.4)
    ax.plot(ep, vl, color=loss_color, ls=DASHES["val"], lw=1.4)
    ax2 = ax.twinx()
    ax2.plot(ep, train_acc, color=acc_color, ls=DASHES["train"], lw=1.4)
    ax2.plot(ep, va, color=acc_color, ls=DASHES["val"], lw=1.4)
    ax2.spines["right"].set_visible(True); ax2.spines["right"].set_color(acc_color)
    ax.spines["left"].set_color(loss_color)
    ax.tick_params(axis="y", colors=loss_color); ax2.tick_params(axis="y", colors=acc_color)
    ax.set_ylabel(t("loss", lang), color=loss_color); ax2.set_ylabel(t("accuracy", lang), color=acc_color)
    ax.set_xlabel(t("epoch", lang)); ax2.grid(False)
    ax.axvline(best_epoch, color=COPPER, lw=0.9, ls=(0, (3, 2)), zorder=1)
    ax.scatter([best_epoch], [vl[i]], s=34, color=COPPER, edgecolors="white", linewidths=0.8, zorder=7)
    ax2.scatter([best_epoch], [va[i]], s=34, color=COPPER, edgecolors="white", linewidths=0.8, zorder=7)
    if show_box:
        txt = (f"{t('best epoch', lang)}: {best_epoch}\n"
               f"{'Doğr. doğruluğu' if lang == 'tr' else 'Val. acc.'} = {num(va[i], 3, lang)}\n"
               f"{'Doğr. kaybı' if lang == 'tr' else 'Val. loss'} = {num(vl[i], 3, lang)}")
        note_box(ax, txt, loc=box_loc)
    ax.set_xlim(ep.min() - 0.5, ep.max() + 0.5)
    decimal_axes(ax); decimal_axes(ax2, "y")
    return ax, ax2, best_epoch


def train_curves_legend(fig_or_ax, lang=None, y=1.0, loss_color=NAVY, acc_color=BURGUNDY):
    lang = lang or LANG
    h = [Line2D([], [], color=loss_color, ls=DASHES["train"], lw=1.4),
         Line2D([], [], color=loss_color, ls=DASHES["val"], lw=1.4),
         Line2D([], [], color=acc_color, ls=DASHES["train"], lw=1.4),
         Line2D([], [], color=acc_color, ls=DASHES["val"], lw=1.4),
         Line2D([], [], color=COPPER, ls=(0, (3, 2)), lw=0.9, marker="o", markersize=4.5,
                markerfacecolor=COPPER, markeredgecolor="white")]
    lab = [t("train loss", lang), t("val loss", lang), t("train acc", lang), t("val acc", lang), t("best epoch", lang)]
    return legend_top(fig_or_ax, h, lab, ncol=5, y=y)


# ------------------------------------------------------------------ confusion matrix
def confusion(ax, cm, labels, lang=None, show_cbar=False, fig=None, rotate=45, count_size=None, pct_size=None,
              metrics_box=True):
    """Classic count confusion matrix; colours are ROW-normalised (recall) so the dominant cell is visible
    under class imbalance. Each cell: count (bold, large) + row percentage (small). Corner box: Top-1 acc + Macro-F1."""
    lang = lang or LANG
    cm = np.asarray(cm, float)
    k = cm.shape[0]
    rown = cm / np.clip(cm.sum(1, keepdims=True), 1, None)
    im = ax.imshow(rown, cmap=INK, vmin=0, vmax=1, aspect="equal")
    count_size = count_size or (7.2 if k <= 6 else 6.0 if k <= 10 else 4.5)
    pct_size = pct_size or count_size * 0.62
    for i in range(k):
        for j in range(k):
            c = "white" if rown[i, j] > 0.45 else ANTHRACITE
            ax.text(j, i - 0.12, f"{int(cm[i, j])}", ha="center", va="center", fontsize=count_size,
                    fontweight="bold", color=c)
            ax.text(j, i + 0.27, num(rown[i, j], 1, lang, pct=True), ha="center", va="center",
                    fontsize=pct_size, color=c, alpha=0.9)
    ax.set_xticks(range(k)); ax.set_yticks(range(k))
    ax.set_xticklabels(labels, rotation=rotate, ha="right" if rotate else "center", rotation_mode="anchor")
    ax.set_yticklabels(labels)
    ax.set_xlabel(t("pred", lang)); ax.set_ylabel(t("true", lang))
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(True); s.set_color(ANTHRACITE); s.set_linewidth(0.8)
    ax.tick_params(length=0)
    ax.set_xticks(np.arange(-.5, k, 1), minor=True); ax.set_yticks(np.arange(-.5, k, 1), minor=True)
    ax.grid(which="minor", color="white", linestyle="-", linewidth=0.6); ax.tick_params(which="minor", length=0)
    acc = np.trace(cm) / cm.sum()
    prec = np.diag(cm) / np.clip(cm.sum(0), 1, None)
    rec = np.diag(cm) / np.clip(cm.sum(1), 1, None)
    f1 = np.where(prec + rec > 0, 2 * prec * rec / np.clip(prec + rec, 1e-12, None), 0).mean()
    if metrics_box:
        txt = f"{t('top1', lang)} {num(acc, 2, lang, pct=True)}  ·  {t('macro f1', lang)} {num(f1, 3, lang)}"
        box = dict(boxstyle="round,pad=0.3,rounding_size=0.25", fc="white", ec=COPPER, lw=0.8)
        if metrics_box == "below":   # anchored under the x-axis label, never overlaps it
            ax.annotate(txt, xy=(0.5, 0), xycoords=ax.xaxis.label, xytext=(0, -5), textcoords="offset points",
                        ha="center", va="top", fontsize=7.4, color=ANTHRACITE, bbox=box, annotation_clip=False)
        else:                        # top-right corner, above the matrix
            ax.text(1.0, 1.035, txt, transform=ax.transAxes, ha="right", va="bottom", fontsize=7.4, color=ANTHRACITE, bbox=box)
    if show_cbar:
        cb = (fig or ax.figure).colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        cb.outline.set_visible(False); cb.ax.tick_params(length=2, labelsize=7)
        cb.set_label("Satır oranı" if lang == "tr" else "Row share", fontsize=7.5)
        cb.ax.yaxis.set_major_formatter(FuncFormatter(lambda v, p: num(v, 1, lang)))
    return im, acc, f1


# ------------------------------------------------------------------ gantt
def gantt(ax, tasks, today=None, lang=None):
    """tasks: list of dict(name, start, end, group=0, milestone=False). start/end numeric (weeks, months or matplotlib dates)."""
    lang = lang or LANG
    for i, tk in enumerate(tasks):
        c = SERIES[tk.get("group", 0) % len(SERIES)]
        if tk.get("milestone"):
            ax.scatter([tk["start"]], [i], marker="D", s=40, color=COPPER, edgecolors="white", zorder=4)
        else:
            ax.add_patch(FancyBboxPatch((tk["start"], i - 0.32), tk["end"] - tk["start"], 0.64,
                                        boxstyle="round,pad=0,rounding_size=0.18", fc=c, ec=darker(c), lw=0.8,
                                        mutation_aspect=0.3))
    ax.set_yticks(range(len(tasks))); ax.set_yticklabels([tk["name"] for tk in tasks]); ax.invert_yaxis()
    ax.set_ylim(len(tasks) - 0.4, -0.6)
    ax.grid(True, axis="x"); ax.grid(False, axis="y"); ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
    lo = min(tk["start"] for tk in tasks); hi = max(tk.get("end", tk["start"]) for tk in tasks)
    ax.set_xlim(lo - 0.02 * (hi - lo), hi + 0.02 * (hi - lo))
    if today is not None:
        ax.axvline(today, color=COPPER, lw=1.0, ls=(0, (3, 2)))
    return ax


def series_legend(ax_or_fig, names, colors, markers=None, linestyles=None, ncol=None, y=1.0, hollow=True):
    """Build a legend from explicit name/color/marker lists (used for algorithm keys)."""
    h = []
    for i, (n, c) in enumerate(zip(names, colors)):
        m = markers[i] if markers else None
        ls = linestyles[i] if linestyles else "-"
        h.append(Line2D([], [], color=c, ls=ls, lw=1.6, **(mk(c, m, hollow=hollow) if m else {})))
    return legend_top(ax_or_fig, h, list(names), ncol=ncol or len(names), y=y)
