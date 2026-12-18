"""
Figures for the sample-by-sample convergence experiment
(leaf_heuristic_experiment.py, v5): four curves per query -- worlds and
programs, each uniform and mass-guided -- grouped by the leaves of the trees.

Writes PDF and PNG to --output_dir:
    conv_mass_vs_samples    mass visited after k distinct samples, uniform vs
                            guided; A worlds, B programs; all queries
    conv_gap_vs_time        distance to the exact interval over time, four
                            curves; A queries the tree sends to worlds,
                            B queries it sends to programs
    conv_exact_vs_time      fraction of queries at the exact interval over
                            time, same split
    conv_leaf_exact_<tree>  fraction at the exact interval within the cap,
                            per leaf of the tree
    conv_leaf_gap_<tree>    distance to the exact interval over time, per leaf
    conv_leaf_mass_<tree>   mass visited after k samples, per leaf
    conv_example_intervals  top, l and u sample by sample for one query per
                            recommendation (A worlds, B programs); bottom (C,
                            D), the bounds of every query of the same
                            configuration, normalised so that each exact
                            interval sits on one band
    conv_funnel_<config>    the normalised bounds of both algorithms against
                            time, one figure per configuration (appendix)
and conv_curves.csv with every plotted mean and standard error, and
conv_funnel_configs.csv with the counts behind each conv_funnel figure, and
conv_example_intervals_{C,D}_{queries,summary,traces}.csv with the data of panels C
and D (see export_funnel).

Compare the order within a method against k, and the methods against time:
a program groups every world that induces it, so per sample it always holds
more mass. Curves still missing from the results (a failed run) are skipped.

The split by recommendation and the leaves come from --trees (by default the
trees fitted on the guided ground truth), applied to the attributes in
--features_csv; --trees "" keeps the leaves stored in results.csv, i.e. the
trees the queries were selected with.

    python sampling/generate_leaf_heuristic_figures.py \\
        --input_dir results_tte/leaf_heuristics_v5 --output_dir results_tte/figures
"""

from __future__ import annotations

import argparse
import glob
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))
from sampling.leaf_heuristic_experiment import (  # noqa: E402
    CURVES, KEY, apply_plain, combine, load_trees)
GUIDED_TREES = ("results_tte/analysis_guided/d3/final_tree.json,"
                "results_tte/analysis_guided/d5/final_tree.json")

COLOR = {"worlds": "#0072B2", "programs": "#D55E00"}      # Okabe-Ito
STYLE = {"random": "--", "guided": "-"}
# The paper's terms: SamplEM samples scenarios, SamplAM samples subprograms.
LABEL = {("worlds", "random"): "Scenarios, uniform",
         ("worlds", "guided"): "Scenarios, ancestral",
         ("programs", "random"): "Subprograms, uniform",
         ("programs", "guided"): "Subprograms, marginal order"}
REC = {"worlds": "scenarios", "programs": "subprograms"}
EPS = 1e-6                    # the stopping tolerance: gaps below it count as 0
K_MAX = 1000                  # every sample up to here is in the traces
K_GRID = np.unique(np.round(np.logspace(0, 3, 40)).astype(int))
ROWS = []                     # everything plotted, for conv_curves.csv


def setup():
    plt.style.use("seaborn-v0_8-paper")
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "axes.labelsize": 13, "xtick.labelsize": 12, "ytick.labelsize": 12,
        "legend.fontsize": 11, "axes.grid": False,
        "xtick.direction": "in", "ytick.direction": "in",
        "xtick.top": True, "ytick.right": True,
        "xtick.minor.visible": True, "ytick.minor.visible": True,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def save(fig, out, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"), bbox_inches="tight",
                    dpi=300 if ext == "png" else None)
    plt.close(fig)
    print("wrote", name)


def letter(ax, s, size=14):
    ax.text(-0.13, 1.02, s, transform=ax.transAxes, fontsize=size,
            fontweight="bold", va="bottom")


def stats(p):
    """Mean and standard error per column of a (query x grid) frame."""
    n = p.count()
    return p.mean(), p.std(ddof=1) / np.sqrt(n.clip(lower=1)), n


def record(fig, group, m, f, xname, x, mean, se, n):
    ROWS.extend(dict(figure=fig, group=group, method=m, family=f, x_name=xname,
                     x=a, mean=b, sem=c, n=d)
                for a, b, c, d in zip(x, mean, se, n))


def line(ax, x, mean, se, m, f, label=True):
    ax.plot(x, mean, STYLE[f], color=COLOR[m], lw=2,
            label=LABEL[(m, f)] if label else None)
    ax.fill_between(x, mean - se, mean + se, color=COLOR[m], alpha=0.15, lw=0)


# ── Data ─────────────────────────────────────────────────────────────────────
def load(d):
    res = combine(pd.read_csv(os.path.join(d, "results.csv"), sep=";"))
    tr = pd.concat([pd.read_csv(f, sep=";")
                    for f in sorted(glob.glob(os.path.join(d, "traces", "*.csv")))])
    tr = tr.drop_duplicates(KEY + ["method", "family", "k"], keep="last")
    present = [(m, f) for m, f, _ in CURVES if res[f"{m}_{f}_k"].notna().any()]
    missing = [f"{m}_{f}" for m, f, _ in CURVES if (m, f) not in present]
    if missing:
        print("[warn] curves with no results yet, left out:", missing)
    # Every curve averages over the same queries: those that have all of them.
    res = res[res[[f"{m}_{f}_k" for m, f in present]].notna().all(axis=1)]
    tr = tr.merge(res[KEY], on=KEY)
    print(f"queries with every curve: {len(res)}")
    return res, tr, present


def route(res, spec, features_csv):
    """Recommendation and leaf of every query under the trees in spec."""
    q = ["config", "model", "literal"]
    feats = pd.read_csv(features_csv, sep=";").drop_duplicates(q)
    rows = res[q].merge(feats, on=q, how="left").to_dict("records")
    res = res.drop(columns=[c for c in res.columns if c.startswith(("rec_", "leaf_", "path_"))])
    for tag, tree in load_trees(spec).items():
        p = [apply_plain(tree, r) for r in rows]
        res = res.assign(**{f"rec_{tag}": [x[0] for x in p], f"leaf_{tag}": [x[1] for x in p]})
    return res


def mass_at_k(res, tr, m, f):
    """(query x k) mass visited. Every sample up to K_MAX is recorded, so a
    missing k lies after the run's end: carried forward if it ended at the
    exact interval or exhausted the space, censored (NaN) if the cap cut it."""
    c = f"{m}_{f}"
    t = tr[(tr.method == m) & (tr.family == f) & (tr.k <= K_MAX)]
    p = t.pivot_table(index=KEY, columns="k", values="mass", aggfunc="last")
    p = p.reindex(columns=range(1, K_MAX + 1)).ffill(axis=1)
    info = res.set_index(KEY)[[f"{c}_k", f"{c}_end"]].reindex(p.index)
    cut = ((info[f"{c}_end"] == "cap").values[:, None]
           & (np.arange(1, K_MAX + 1)[None, :] > info[f"{c}_k"].values[:, None]))
    return p.mask(cut)[K_GRID]


def gap_at_t(res, tr, m, f, grid):
    """(query x t) distance to the exact interval, (exact_l - l) + (u - exact_u),
    from the last record at or before each t; floored at EPS."""
    c = f"{m}_{f}"
    keys = res.loc[res[f"{c}_k"].notna(), KEY + ["exact_l", "exact_u"]]
    g = keys.merge(pd.DataFrame({"t": grid}), how="cross").sort_values("t")
    t = tr.loc[(tr.method == m) & (tr.family == f), KEY + ["t", "l", "u"]].sort_values("t")
    s = pd.merge_asof(g, t, on="t", by=KEY, direction="backward")
    s["l"], s["u"] = s.l.fillna(0.0), s.u.fillna(1.0)
    s["gap"] = ((s.exact_l - s.l) + (s.u - s.exact_u)).clip(lower=EPS)
    return s.pivot_table(index=KEY, columns="t", values="gap")


def exact_at_t(res, m, f, grid):
    """(query x t) 1 once the curve has reached the exact interval."""
    c = f"{m}_{f}"
    r = res[res[f"{c}_k"].notna()]
    tte = r[f"{c}_tte"].fillna(np.inf).values
    return pd.DataFrame((tte[:, None] <= grid[None, :]).astype(float),
                        index=pd.MultiIndex.from_frame(r[KEY]), columns=grid)


def subset(p, res, mask):
    idx = pd.MultiIndex.from_frame(res.loc[mask, KEY])
    return p.reindex(idx.intersection(p.index))


# ── Figures ──────────────────────────────────────────────────────────────────
def fig_mass(res, tr, present, out):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, m, s in zip(axes, ("worlds", "programs"), "AB"):
        for f in ("random", "guided"):
            if (m, f) not in present:
                continue
            mean, se, n = stats(mass_at_k(res, tr, m, f))
            line(ax, K_GRID, mean, se, m, f)
            record("conv_mass_vs_samples", "all", m, f, "k", K_GRID, mean, se, n)
            for k in (1, 10, 100):
                ax.plot(k, mean[k], "o", color=COLOR[m], ms=6)
                below = f == "random" and mean[k] > 0.1   # near 0 it would hit the axis
                ax.annotate(f"{mean[k]:.2f}", (k, mean[k]), textcoords="offset points",
                            xytext=(6, -14 if below else 6), fontsize=10)
        ax.set_xscale("log")
        ax.set_xlim(1, K_MAX)
        ax.set_ylim(0, 1.02)
        ax.set_xlabel("Distinct samples visited, k")
        letter(ax, s)
    axes[0].set_ylabel("Probability mass visited")
    fig_legend(fig, present, ncol=len(present), y=1.08)
    save(fig, out, "conv_mass_vs_samples")


def fig_legend(fig, present, ncol, y):
    handles = [plt.Line2D([], [], color=COLOR[m], ls=STYLE[f], lw=2) for m, f in present]
    fig.legend(handles, [LABEL[c] for c in present], loc="upper center",
               ncol=ncol, frameon=False, bbox_to_anchor=(0.5, y))


def _by_recommendation(res, tr, present, out, name, ylabel, value, logy):
    cap = float(res.time_limit.iloc[0])
    grid = np.logspace(-1, np.log10(cap), 60)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, rec, s in zip(axes, ("worlds", "programs"), "AB"):
        mask = res.rec_split == rec
        for m, f in present:
            mean, se, n = stats(subset(value(res, tr, m, f, grid), res, mask))
            line(ax, grid, mean.values, se.values, m, f)
            record(name, f"recommends {rec}", m, f, "t", grid, mean.values, se.values, n.values)
        ax.set_xscale("log")
        if logy:
            ax.set_yscale("log")
        ax.set_xlim(grid[0], cap)
        ax.set_xlabel("Time (s)")
        ax.text(0.98, 0.04 if not logy else 0.96, f"n = {int(mask.sum())}",
                transform=ax.transAxes, ha="right", va="bottom" if not logy else "top",
                fontsize=11)
        letter(ax, s)
    axes[0].set_ylabel(ylabel)
    axes[1].legend(loc="lower left" if logy else "upper left", frameon=False)
    save(fig, out, name)


def fig_gap(res, tr, present, out):
    _by_recommendation(res, tr, present, out, "conv_gap_vs_time",
                       "Distance to the exact interval", gap_at_t, logy=True)


def fig_exact(res, tr, present, out):
    _by_recommendation(res, tr, present, out, "conv_exact_vs_time",
                       "Queries at the exact interval (fraction)",
                       lambda r, t, m, f, g: exact_at_t(r, m, f, g), logy=False)


def leaves_of(res, tag):
    lv = sorted(res[f"leaf_{tag}"].unique(), key=lambda s: int(s[1:]))
    return [(l, res.loc[res[f"leaf_{tag}"] == l, f"rec_{tag}"].iloc[0],
             int((res[f"leaf_{tag}"] == l).sum())) for l in lv]


def fig_leaf_exact(res, present, out, tag):
    lv = leaves_of(res, tag)
    w = 0.8 / len(present)
    fig, ax = plt.subplots(figsize=(max(6, 1.25 * len(lv)), 4.2))
    for i, (m, f) in enumerate(present):
        c = f"{m}_{f}"
        x = np.arange(len(lv)) + (i - (len(present) - 1) / 2) * w
        p = np.array([res.loc[res[f"leaf_{tag}"] == l, f"{c}_tte"].notna().mean() for l, _, _ in lv])
        n = np.array([k for _, _, k in lv])
        se = np.sqrt(p * (1 - p) / n)
        ax.bar(x, p, w * 0.92, yerr=se, capsize=2, color=COLOR[m],
               alpha=1.0 if f == "guided" else 0.45, edgecolor=COLOR[m],
               hatch=None if f == "guided" else "///", label=LABEL[(m, f)])
        record(f"conv_leaf_exact_{tag}", "leaf", m, f, "leaf", [l for l, _, _ in lv], p, se, n)
        if len(lv) <= 8:
            for xi, pi, si in zip(x, p, se):
                ax.text(xi, pi + si + 0.02, f"{pi:.2f}", ha="center", va="bottom",
                        fontsize=8, rotation=90)
    ax.set_xticks(np.arange(len(lv)))
    ax.set_xticklabels([f"{l}\n{REC[r]}\nn={k}" for l, r, k in lv], fontsize=10)
    ax.tick_params(axis="x", which="minor", bottom=False, top=False)
    ax.set_ylim(0, 1.25 if len(lv) <= 8 else 1.05)
    ax.set_ylabel("Queries at the exact interval\nwithin the cap (fraction)")
    ax.set_xlabel(f"Leaf of the depth-{tag[1:]} tree and its recommendation")
    ax.legend(loc="upper center", ncol=len(present), frameon=False, fontsize=10,
              bbox_to_anchor=(0.5, 1.13))
    save(fig, out, f"conv_leaf_exact_{tag}")


def fig_leaf_grid(res, tr, present, out, tag, kind):
    lv = leaves_of(res, tag)
    ncol = 4
    nrow = int(np.ceil(len(lv) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.4 * ncol, 2.9 * nrow),
                             sharex=True, sharey=True, squeeze=False)
    cap = float(res.time_limit.iloc[0])
    grid = np.logspace(-1, np.log10(cap), 50)
    cache = {(m, f): (gap_at_t(res, tr, m, f, grid) if kind == "gap"
                      else mass_at_k(res, tr, m, f)) for m, f in present}
    for ax, (l, r, k) in zip(axes.flat, lv):
        mask = res[f"leaf_{tag}"] == l
        for m, f in present:
            mean, se, n = stats(subset(cache[(m, f)], res, mask))
            x = grid if kind == "gap" else K_GRID
            line(ax, x, mean.values, se.values, m, f, label=False)
            record(f"conv_leaf_{kind}_{tag}", l, m, f, "t" if kind == "gap" else "k",
                   x, mean.values, se.values, n.values)
        ax.set_xscale("log")
        if kind == "gap":
            ax.set_yscale("log")
        ax.text(0.04, 0.05 if kind == "gap" else 0.95, f"{l} · {REC[r]} · n={k}",
                transform=ax.transAxes, fontsize=10,
                va="bottom" if kind == "gap" else "top")
    for ax in axes.flat[len(lv):]:
        ax.axis("off")
    # The lowest panel of each column carries the x labels, also when the
    # bottom row is incomplete.
    for i, ax in enumerate(axes.flat[:len(lv)]):
        if i + ncol >= len(lv):
            ax.xaxis.set_tick_params(labelbottom=True)
            ax.set_xlabel("Time (s)" if kind == "gap" else "Distinct samples, k")
    for ax in axes[:, 0]:
        ax.set_ylabel("Distance to exact" if kind == "gap" else "Mass visited")
    fig.tight_layout()
    fig_legend(fig, present, ncol=len(present), y=1.04)
    save(fig, out, f"conv_leaf_{kind}_{tag}")


# ── Normalised bounds: every query's exact interval on one band ─────────────
BAND = (0.4, 0.6)
CONFIG_ORDER = ["sss", "sms", "scs", "mss", "mms", "mcs", "cms", "ccs", "css",
                "ssm", "smm", "scm", "cmm", "ssc", "smc"]


def bounds_on(sub, groups, m, f, x, col):
    """l and u of every query of sub at the points x of trace column col (k
    or t): [0, 1] before the first sample, the final state after the last."""
    L, U = [], []
    for q in sub[KEY].itertuples(index=False):
        t = groups[tuple(q) + (m, f)]
        i = np.searchsorted(t[col].values, x, side="right") - 1
        L.append(np.where(i >= 0, t.l.values[np.clip(i, 0, None)], 0.0))
        U.append(np.where(i >= 0, t.u.values[np.clip(i, 0, None)], 1.0))
    return np.array(L), np.array(U)


def normalise(L, U, sub):
    """Each query's exact interval onto BAND: the lower bound as the fraction
    of alpha^l it has reached, the upper as the fraction of 1 - alpha^u still
    left. Queries need alpha^u < 1; a lower bound with alpha^l = 0 is exact
    from the start and sits on the band."""
    el, eu = sub.exact_l.values[:, None], sub.exact_u.values[:, None]
    yl = np.where(el > 0, BAND[0] * np.clip(L / np.where(el > 0, el, 1), 0, 1), BAND[0])
    yu = BAND[1] + (1 - BAND[1]) * np.clip((U - eu) / (1 - eu), 0, 1)
    return yl, yu


def funnel(ax, x, sub, groups, curves, col, faint):
    """Median of the normalised bounds over the queries of sub, with the
    interquartile range of the guided curves (and of all, plus every query
    as a faint line, when faint). Returns the medians per curve and, per
    curve, the bounds and their normalised positions (query x point)."""
    ax.axhspan(*BAND, color="0.85", lw=0)
    med, raw = {}, {}
    for m, f in curves:
        L, U = bounds_on(sub, groups, m, f, x, col)
        yl, yu = normalise(L, U, sub)
        med[(m, f)] = (np.median(yl, 0), np.median(yu, 0))
        raw[(m, f)] = (L, U, yl, yu)
        for y in (yl, yu):
            if faint:
                for r in y:
                    ax.plot(x, r, STYLE[f], color=COLOR[m], lw=0.4, alpha=0.07)
            if faint or f == "guided":
                ax.fill_between(x, np.quantile(y, .25, 0), np.quantile(y, .75, 0),
                                color=COLOR[m], alpha=0.18 if f == "guided" else 0.10, lw=0)
            ax.plot(x, np.median(y, 0), STYLE[f], color=COLOR[m], lw=2.2)
    ax.set_xscale("log")
    ax.set_ylim(-0.02, 1.02)
    ax.set_yticks([0, BAND[0], BAND[1], 1])
    ax.set_yticklabels(["0", r"$\alpha^\ell$", r"$\alpha^u$", "1"])
    ax.tick_params(axis="y", which="minor", left=False, right=False)
    return med, raw


def export_funnel(out, name, x, xname, sub, raw):
    """The data behind a funnel panel, in two CSVs. <name>_queries.csv: every
    query, curve and point, with l and u, the exact interval, the fraction of
    alpha^l reached by l (lower_progress, 1 when alpha^l = 0), the fraction of
    1 - alpha^u still above alpha^u (upper_remaining), and the plotted
    positions y_lower = BAND0 * lower_progress, y_upper = BAND1 + (1 - BAND1)
    * upper_remaining. <name>_summary.csv: the medians and quartiles of y that
    the panel draws."""
    el, eu = sub.exact_l.values[:, None], sub.exact_u.values[:, None]
    keys = list(sub[KEY].itertuples(index=False))
    rows, summ = [], []
    for (m, f), (L, U, yl, yu) in raw.items():
        prog = np.where(el > 0, np.clip(L / np.where(el > 0, el, 1), 0, 1), 1.0)
        rem = np.clip((U - eu) / (1 - eu), 0, 1)
        for i, q in enumerate(keys):
            rows += [(*q, LABEL[(m, f)], xv, L[i, j], U[i, j], el[i, 0], eu[i, 0],
                      prog[i, j], rem[i, j], yl[i, j], yu[i, j]) for j, xv in enumerate(x)]
        for bound, y in (("lower", yl), ("upper", yu)):
            summ += [(LABEL[(m, f)], bound, xv, np.median(y[:, j]), np.quantile(y[:, j], .25),
                      np.quantile(y[:, j], .75), len(y)) for j, xv in enumerate(x)]
    pd.DataFrame(rows, columns=KEY + ["curve", xname, "l", "u", "exact_l", "exact_u",
                                      "lower_progress", "upper_remaining", "y_lower",
                                      "y_upper"]).to_csv(
        os.path.join(out, f"{name}_queries.csv"), index=False)
    pd.DataFrame(summ, columns=["curve", "bound", xname, "median", "q25", "q75", "n"]).to_csv(
        os.path.join(out, f"{name}_summary.csv"), index=False)
    print(f"wrote {name}_queries.csv, {name}_summary.csv")


def reached(x, med, tol=0.01):
    """First x at which both median bounds are within tol of their exact value."""
    yl, yu = med
    ok = (yl >= BAND[0] * (1 - tol)) & (yu <= BAND[1] + (1 - BAND[1]) * tol)
    return x[np.argmax(ok)] if ok.any() else None


def legend(fig, curves, y, ncol):
    handles = [plt.Rectangle((0, 0), 1, 1, color="0.85")] + \
        [plt.Line2D([], [], color=COLOR[m], ls=STYLE[f], lw=2) for m, f in curves]
    fig.legend(handles, ["Exact interval"] + [LABEL[c] for c in curves], loc="upper center",
               ncol=ncol, frameon=False, bbox_to_anchor=(0.5, y), fontsize=10)


def fig_example(res, tr, present, out, groups):
    """Top: l and u sample by sample for one query per algorithm. Bottom: the
    normalised bounds of every query of the same configuration for which the
    tree recommends that algorithm (and alpha^u < 1)."""
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.8), sharex="col")
    for c, m in enumerate(("worlds", "programs")):
        ax, axb = axes[0, c], axes[1, c]
        q = res[(res.rec_split == m) & res[f"{m}_random_tte"].notna()
                & res[f"{m}_guided_tte"].notna() & (res[f"{m}_random_tte"] >= 10)]
        if not {(m, "random"), (m, "guided")} <= set(present) or q.empty:
            ax.axis("off"); axb.axis("off")
            continue
        # The query of median speed-up, so the example is typical, not the best.
        q = q.assign(r=np.log(q[f"{m}_guided_tte"] / q[f"{m}_random_tte"])).sort_values("r")
        row = q.iloc[len(q) // 2]
        key = tuple(row[KEY])
        ax.axhspan(row.exact_l, row.exact_u, color="0.85", lw=0)
        if row.exact_u - row.exact_l < 0.01:
            ax.axhline(row.exact_l, color="0.5", lw=1)
        for f in ("random", "guided"):
            t = groups[key + (m, f)]
            for col in ("l", "u"):
                ax.step(t.k, t[col], STYLE[f], where="post", color=COLOR[m], lw=2)
        ax.set_xscale("log")
        ax.set_ylim(-0.02, 1.02)
        letter(ax, "AB"[c])
        print(f"example {m}: {key}  tte uniform {row[f'{m}_random_tte']:.1f} s, "
              f"guided {row[f'{m}_guided_tte']:.1f} s")

        sub = res[(res.config == key[0]) & (res.rec_split == m) & (res.exact_u < 1 - EPS)]
        kmax = max(int(groups[tuple(k) + (m, f)].k.max())
                   for k in sub[KEY].itertuples(index=False) for f in ("random", "guided"))
        x = np.unique(np.round(np.logspace(0, np.log10(kmax), 80)).astype(int))
        med, raw = funnel(axb, x, sub, groups, [(m, "random"), (m, "guided")], "k", faint=True)
        name = f"conv_example_intervals_{'CD'[c]}"
        export_funnel(out, name, x, "k", sub, raw)
        # The same queries as recorded: l and u after each kept sample, not
        # normalised and not resampled onto the plotting grid.
        pd.concat([groups[tuple(k) + (m, f)].assign(curve=LABEL[(m, f)])
                   for k in sub[KEY].itertuples(index=False) for f in ("random", "guided")]) \
            .merge(sub[KEY + ["exact_l", "exact_u"]], on=KEY) \
            [KEY + ["curve", "k", "t", "calls", "l", "u", "mass", "exact_l", "exact_u"]] \
            .to_csv(os.path.join(out, f"{name}_traces.csv"), index=False)
        print(f"wrote {name}_traces.csv")
        axb.text(0.97, 0.5, f"{key[0].upper()}, n = {len(sub)}", transform=axb.transAxes,
                 ha="right", va="center", fontsize=11)
        axb.set_xlabel("Distinct samples visited, k")
        letter(axb, "CD"[c])
        print(f"  {key[0]} all queries for {m}: n={len(sub)}; median bounds within 1% of "
              + ", ".join(f"{f} at k={reached(x, med[(m, f)])}" for f in ("random", "guided")))
    axes[0, 0].set_ylabel("Probability")
    axes[1, 0].set_ylabel("Bounds, normalised per query")
    fig.tight_layout()
    legend(fig, present, 0.0, 3)
    save(fig, out, "conv_example_intervals")


def fig_config_funnels(res, present, out, groups):
    """Appendix: per configuration, the normalised bounds of both algorithms
    against time, on the queries with alpha^u < 1."""
    cap = float(res.time_limit.iloc[0])
    x = np.logspace(-1, np.log10(cap), 90)
    rows = []
    cfgs = [c for c in CONFIG_ORDER if c in set(res.config)] + \
        sorted(set(res.config) - set(CONFIG_ORDER))
    for cfg in cfgs:
        sub = res[(res.config == cfg) & (res.exact_u < 1 - EPS)]
        if sub.empty:
            continue
        fig, ax = plt.subplots(figsize=(8, 5))
        med, _ = funnel(ax, x, sub, groups, present, "t", faint=False)
        ax.set_xlim(x[0], cap)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Bounds, normalised per query")
        ax.text(0.98, 0.5, f"{cfg.upper()}, n = {len(sub)}", transform=ax.transAxes,
                ha="right", va="center", fontsize=11)
        legend(fig, present, 0.0, 3)
        save(fig, out, f"conv_funnel_{cfg}")
        row = dict(config=cfg, n=len(sub), n_lower_exact_at_0=int((sub.exact_l <= 0).sum()),
                   rec_worlds=int((sub.rec_split == "worlds").sum()),
                   rec_programs=int((sub.rec_split == "programs").sum()))
        for m, f in present:
            row[f"{m}_{f}_exact"] = int(sub[f"{m}_{f}_tte"].notna().sum())
            row[f"{m}_{f}_median_within_1pct_s"] = reached(x, med[(m, f)])
        rows.append(row)
    pd.DataFrame(rows).to_csv(os.path.join(out, "conv_funnel_configs.csv"), index=False)
    print("wrote conv_funnel_configs.csv")


# ── One row per configuration: one query, both algorithms, then all queries ──
ROW_CONFIGS = ("ssc", "css", "smm")     # subprograms, scenarios, and a mixed case
SHADE = {("worlds", "lower"): "#0072B2", ("worlds", "upper"): "#56B4E9",
         ("programs", "lower"): "#D55E00", ("programs", "upper"): "#E69F00"}


def remaining(L, U, sub):
    """Remaining distance of each bound to its exact value, as a fraction of
    its whole way: (alpha^l - l) / alpha^l (0 when alpha^l = 0, exact from the
    start) and (u - alpha^u) / (1 - alpha^u). Both go from 1 to 0."""
    el, eu = sub.exact_l.values[:, None], sub.exact_u.values[:, None]
    rl = np.where(el > 0, np.clip((el - L) / np.where(el > 0, el, 1), 0, 1), 0.0)
    ru = np.clip((U - eu) / (1 - eu), 0, 1)
    return rl, ru


def pick_query(sub, m):
    """The query of median speed-up of method m (guided over uniform) among
    those where both orders reach the exact interval and uniform needs >= 10 s;
    failing that, the one of median guided time."""
    q = sub[sub[f"{m}_random_tte"].notna() & sub[f"{m}_guided_tte"].notna()
            & (sub[f"{m}_random_tte"] >= 10)]
    if not q.empty:
        q = q.assign(r=np.log(q[f"{m}_guided_tte"] / q[f"{m}_random_tte"])).sort_values("r")
    else:
        q = sub[sub[f"{m}_guided_tte"].notna()].sort_values(f"{m}_guided_tte")
        q = q if not q.empty else sub
    return q.iloc[len(q) // 2]


# Type for a figure printed at the full text width (about 6 in from 11 in).
ROW_FS = {"label": 16, "tick": 14, "legend": 14, "letter": 18, "row": 18, "note": 14}


def fig_config_rows(*args, **kw):
    with plt.rc_context({"axes.labelsize": ROW_FS["label"],
                         "xtick.labelsize": ROW_FS["tick"],
                         "ytick.labelsize": ROW_FS["tick"]}):
        _config_rows(*args, **kw)


def _config_rows(res, present, out, groups, cfgs=ROW_CONFIGS, xcol="t"):
    """Per configuration (row): one query with SamplEM and with SamplAM, l and
    u sample by sample (uniform dashed, guided solid); then, over every query
    of the configuration with alpha^u < 1, the median remaining distance of
    each bound for both algorithms (dark: lower, light: upper), with the
    interquartile range of the guided runs. The third panel is against time
    (xcol "t") or against distinct samples (xcol "k", written with suffix _k:
    a subprogram groups several scenarios, so k does not compare the two
    algorithms on equal terms). After a run ends, its final state is kept."""
    cap = float(res.time_limit.iloc[0])
    suffix = "" if xcol == "t" else f"_{xcol}"
    fig, axes = plt.subplots(len(cfgs), 3, figsize=(11, 3.2 * len(cfgs)))
    rows, picks = [], []
    for r, cfg in enumerate(cfgs):
        sub = res[(res.config == cfg) & (res.exact_u < 1 - EPS)]
        rec = sub.rec_split.value_counts().idxmax()
        q = pick_query(sub[sub.rec_split == rec], rec)
        key = tuple(q[KEY])
        picks.append(dict(config=cfg, n=len(sub), recommended=REC[rec], model=key[1],
                          literal=key[2], exact_l=q.exact_l, exact_u=q.exact_u,
                          **{f"{m}_{f}_tte": q[f"{m}_{f}_tte"] for m, f in present}))
        for c, m in enumerate(("worlds", "programs")):
            ax = axes[r, c]
            ax.axhspan(q.exact_l, q.exact_u, color="0.85", lw=0)
            if q.exact_u - q.exact_l < 0.01:
                ax.axhline(q.exact_l, color="0.5", lw=1)
            for f in ("random", "guided"):
                t = groups[key + (m, f)]
                for col in ("l", "u"):
                    ax.step(t.k, t[col], STYLE[f], where="post", color=COLOR[m], lw=1.8)
            ax.set_xscale("log")
            ax.set_ylim(-0.02, 1.02)
            letter(ax, "ABCDEFGHI"[3 * r + c], ROW_FS["letter"])
        ax = axes[r, 2]
        if xcol == "t":
            xs = np.logspace(-1, np.log10(cap), 90)
        else:
            kmax = max(int(groups[tuple(k) + (m, f)].k.max())
                       for k in sub[KEY].itertuples(index=False) for m, f in present)
            xs = np.unique(np.round(np.logspace(0, np.log10(kmax), 90)).astype(int))
        for m in ("worlds", "programs"):
            for f in ("random", "guided"):
                rl, ru = remaining(*bounds_on(sub, groups, m, f, xs, xcol), sub)
                for b, y in (("lower", rl), ("upper", ru)):
                    q1, med, q3 = (np.quantile(y, p, 0) for p in (.25, .5, .75))
                    if f == "guided":
                        ax.fill_between(xs, q1, q3, color=SHADE[(m, b)], alpha=0.15, lw=0)
                    ax.plot(xs, med, STYLE[f], color=SHADE[(m, b)], lw=1.8)
                    rows += [{"config": cfg, "curve": LABEL[(m, f)], "bound": b, xcol: x,
                              "median": a, "q25": lo, "q75": hi, "n": len(y)}
                             for x, a, lo, hi in zip(xs, med, q1, q3)]
        ax.set_xscale("log")
        ax.set_xlim(xs[0], xs[-1])
        ax.set_ylim(-0.02, 1.02)
        # outside the axes: the row label already names the configuration
        ax.text(1.0, 1.02, f"n = {len(sub)}", transform=ax.transAxes,
                ha="right", va="bottom", fontsize=ROW_FS["note"])
        letter(ax, "ABCDEFGHI"[3 * r + 2], ROW_FS["letter"])
        axes[r, 0].set_ylabel("Probability")
        axes[r, 2].set_ylabel("Remaining distance\nto the exact bound")
        fig.text(0.005, 1 - (r + 0.5) / len(cfgs), cfg.upper(), rotation=90,
                 ha="left", va="center", fontsize=ROW_FS["row"], fontweight="bold")
        print(f"row {cfg}: n={len(sub)}, recommended {REC[rec]}, query {key[1]} {key[2]}")
    axes[-1, 0].set_xlabel("Distinct scenarios visited, k")
    axes[-1, 1].set_xlabel("Distinct subprograms visited, k")
    axes[-1, 2].set_xlabel("Time (s)" if xcol == "t" else "Distinct samples visited, k")
    fig.tight_layout(rect=(0.035, 0, 1, 1))
    # Line styles hold in every panel; the shades only in the third column.
    first = fig.legend([plt.Rectangle((0, 0), 1, 1, color="0.85")]
                       + [plt.Line2D([], [], color=COLOR[m], ls=STYLE[f], lw=2)
                          for m, f in present],
                       ["Exact interval"] + [LABEL[c] for c in present],
                       loc="upper center", ncol=3, frameon=False, fontsize=ROW_FS["legend"],
                       bbox_to_anchor=(0.5, 0.0))
    fig.add_artist(first)
    fig.legend([plt.Line2D([], [], color=SHADE[(m, b)], lw=3)
                for m in ("worlds", "programs") for b in ("lower", "upper")],
               [f"{REC[m].capitalize()}, {b} bound" for m in ("worlds", "programs")
                for b in ("lower", "upper")],
               title="C, F, I", title_fontsize=ROW_FS["legend"], loc="upper center", ncol=2,
               frameon=False, fontsize=ROW_FS["legend"], bbox_to_anchor=(0.5, -0.075))
    save(fig, out, f"conv_config_rows{suffix}")
    pd.DataFrame(rows).to_csv(os.path.join(out, f"conv_config_rows{suffix}.csv"), index=False)
    pd.DataFrame(picks).to_csv(os.path.join(out, "conv_config_rows_queries.csv"), index=False)
    print(f"wrote conv_config_rows{suffix}.csv, conv_config_rows_queries.csv")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input_dir", default="results_tte/leaf_heuristics_v5")
    p.add_argument("--output_dir", default="results_tte/figures")
    p.add_argument("--trees", default=GUIDED_TREES,
                   help="comma-separated final_tree.json paths that split the "
                        "figures; empty keeps the leaves stored in results.csv")
    p.add_argument("--features_csv", default="results_tte/all_results_guided.csv")
    p.add_argument("--split", default="d5",
                   help="tree tag whose recommendation splits conv_gap_vs_time, "
                        "conv_exact_vs_time and conv_example_intervals")
    args = p.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    setup()
    res, tr, present = load(args.input_dir)
    if args.trees:
        res = route(res, args.trees, args.features_csv)
    res["rec_split"] = res[f"rec_{args.split}"]
    tags = [c[5:] for c in res.columns if c.startswith("leaf_")]
    groups = dict(tuple(tr.sort_values(KEY + ["method", "family", "k"])
                          .groupby(KEY + ["method", "family"])))
    fig_mass(res, tr, present, args.output_dir)
    fig_gap(res, tr, present, args.output_dir)
    fig_exact(res, tr, present, args.output_dir)
    fig_example(res, tr, present, args.output_dir, groups)
    fig_config_funnels(res, present, args.output_dir, groups)
    fig_config_rows(res, present, args.output_dir, groups)
    for tag in tags:
        fig_leaf_exact(res, present, args.output_dir, tag)
        fig_leaf_grid(res, tr, present, args.output_dir, tag, "gap")
        fig_leaf_grid(res, tr, present, args.output_dir, tag, "mass")
    pd.DataFrame(ROWS).to_csv(os.path.join(args.output_dir, "conv_curves.csv"), index=False)
    print("wrote conv_curves.csv")


if __name__ == "__main__":
    main()
