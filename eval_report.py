"""
eval_report.py -- training curves + full evaluation report for ViAR.

Pure numpy / matplotlib (no torch), so it can also be used on its own:

    python eval_report.py --out-dir runs/viar100        # curves only (reads log.jsonl)

Outputs (in <out-dir>/report/):
    sl_curves.png, rl_curves.png, timeline.png          training curves
    eval_overview.png, routes.png                       evaluation plots
    report.html  (self-contained, images embedded)      the full report
    report.json                                         all numbers, machine readable
"""

import argparse
import base64
import html
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402

plt.rcParams.update({
    "figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 11, "axes.labelsize": 9, "legend.fontsize": 8,
})
C_TRAIN, C_VAL, C_EXPERT, C_GREEDY = "#2563eb", "#ea580c", "#16a34a", "#7c3aed"
MODEL_COLORS = ["#2563eb", "#ea580c", "#16a34a", "#7c3aed", "#db2777"]


# ======================================================================
# Log handling
# ======================================================================
def load_log(path):
    """Read log.jsonl. Re-runs / resumes append duplicates: keep the last record
    per (stage, epoch)."""
    path = Path(path)
    if not path.exists():
        return [], {}
    by_key, final = {}, {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if r.get("stage") == "final":
            final = r
        elif "epoch" in r:
            by_key[(r["stage"], r["epoch"])] = r
    recs = sorted(by_key.values(), key=lambda r: (r["stage"] != "sl", r["epoch"]))
    return recs, final


def _series(recs, key):
    xs = [r["epoch"] for r in recs if key in r and r[key] is not None]
    ys = [r[key] for r in recs if key in r and r[key] is not None]
    return np.asarray(xs), np.asarray(ys, dtype=float)


def _smooth(y, w):
    if w <= 1 or len(y) < w:
        return y
    k = np.ones(w) / w
    pad = np.pad(y, (w // 2, w - 1 - w // 2), mode="edge")
    return np.convolve(pad, k, mode="valid")


def _plot(ax, recs, key, label, color, smooth=False, **kw):
    x, y = _series(recs, key)
    if len(x) == 0:
        return False
    if smooth and len(y) >= 10:
        ax.plot(x, y, color=color, alpha=0.25, lw=1)
        ax.plot(x, _smooth(y, max(3, len(y) // 15)), color=color, lw=1.8, label=label, **kw)
    else:
        ax.plot(x, y, color=color, lw=1.8, label=label, marker="o" if len(x) < 25 else None,
                ms=3, **kw)
    return True


def _mark_min(ax, recs, key, color):
    x, y = _series(recs, key)
    if len(y):
        i = int(np.argmin(y))
        ax.scatter([x[i]], [y[i]], s=70, marker="*", color=color, zorder=5,
                   label=f"best {y[i]:.4g} @ {int(x[i])}")


def _finish(ax, title, ylabel, xlabel="epoch"):
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.set_xlabel(xlabel)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(loc="best")


def _empty(ax, title):
    ax.set_title(title)
    ax.text(0.5, 0.5, "no data", ha="center", va="center", transform=ax.transAxes, color="gray")
    ax.set_xticks([])
    ax.set_yticks([])


# ======================================================================
# Training curves
# ======================================================================
def plot_sl_curves(recs, path):
    recs = [r for r in recs if r["stage"] == "sl"]
    if not recs:
        return None
    fig, ax = plt.subplots(2, 3, figsize=(15, 8))
    ax = ax.ravel()

    _plot(ax[0], recs, "train_loss", "train", C_TRAIN)
    _plot(ax[0], recs, "val_loss", "val", C_VAL)
    _finish(ax[0], "Imitation loss (cross-entropy, Eq. 4)", "loss")

    _plot(ax[1], recs, "val_cost", "greedy (model)", C_VAL)
    if _plot(ax[1], recs, "val_expert_cost", "expert (HGS)", C_EXPERT, ls="--"):
        pass
    _mark_min(ax[1], recs, "val_cost", C_VAL)
    _finish(ax[1], "Validation routing cost", "mean route length")

    if _plot(ax[2], recs, "val_gap_pct", "gap to expert", C_VAL):
        ax[2].axhline(0, color="k", lw=0.8)
        _mark_min(ax[2], recs, "val_gap_pct", C_VAL)
    _finish(ax[2], "Optimality gap vs. expert", "gap (%)") if ax[2].lines else _empty(ax[2], "Optimality gap")

    if _plot(ax[3], recs, "val_feasible", "feasible", C_TRAIN):
        ax[3].set_ylim(-0.02, 1.02)
    _finish(ax[3], "Feasibility of greedy solutions", "fraction")

    _plot(ax[4], recs, "epoch_sec", "sec / epoch", C_GREEDY)
    _finish(ax[4], "Epoch time", "seconds")

    x, y = _series(recs, "skipped_batches")
    if len(x):
        ax[5].bar(x, y, color="#dc2626")
        ax[5].set_ylim(0, max(1, y.max() * 1.1))
        _finish(ax[5], "Skipped batches (non-finite loss)", "count")
    else:
        _empty(ax[5], "Skipped batches")

    fig.suptitle("Stage 1 - supervised learning", fontsize=13, y=1.0)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_rl_curves(recs, path):
    recs = [r for r in recs if r["stage"] == "rl"]
    if not recs:
        return None
    fig, ax = plt.subplots(2, 3, figsize=(15, 8))
    ax = ax.ravel()

    _plot(ax[0], recs, "train_sampled_cost", "sampled rollout", C_TRAIN)
    _plot(ax[0], recs, "train_greedy_cost", "greedy baseline", C_GREEDY)
    _finish(ax[0], "Training cost (fresh instances)", "mean route length")

    _plot(ax[1], recs, "val_cost", "greedy (model)", C_VAL)
    _plot(ax[1], recs, "val_expert_cost", "expert (HGS)", C_EXPERT, ls="--")
    _mark_min(ax[1], recs, "val_cost", C_VAL)
    _finish(ax[1], "Validation routing cost", "mean route length")

    if _plot(ax[2], recs, "val_gap_pct", "gap to expert", C_VAL):
        ax[2].axhline(0, color="k", lw=0.8)
        _mark_min(ax[2], recs, "val_gap_pct", C_VAL)
    _finish(ax[2], "Optimality gap vs. expert", "gap (%)") if ax[2].lines else _empty(ax[2], "Optimality gap")

    _plot(ax[3], recs, "rl_loss", "SCST loss", C_TRAIN, smooth=True)
    ax[3].axhline(0, color="k", lw=0.8)
    _finish(ax[3], "SCST loss (Eq. 5)", "loss")

    # how far the sampled policy is from its own greedy baseline (advantage proxy)
    x1, s = _series(recs, "train_sampled_cost")
    x2, g = _series(recs, "train_greedy_cost")
    if len(s) and len(s) == len(g):
        ax[4].plot(x1, 100 * (s / g - 1), color=C_VAL, lw=1.8)
        ax[4].axhline(0, color="k", lw=0.8)
        _finish(ax[4], "Sampled vs greedy (train)", "sampled - greedy (%)")
    else:
        _empty(ax[4], "Sampled vs greedy")

    if _plot(ax[5], recs, "val_feasible", "feasible", C_TRAIN):
        ax[5].set_ylim(-0.02, 1.02)
    _finish(ax[5], "Feasibility of greedy solutions", "fraction")

    fig.suptitle("Stage 2 - self-critical sequence training", fontsize=13, y=1.0)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_timeline(recs, path):
    """Both stages on one x-axis (cumulative epoch)."""
    if not recs:
        return None
    sl = [r for r in recs if r["stage"] == "sl"]
    rl = [r for r in recs if r["stage"] == "rl"]
    off = max([r["epoch"] for r in sl], default=0)
    xs = [r["epoch"] if r["stage"] == "sl" else off + r["epoch"] for r in recs]

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    panels = [("val_cost", "Validation cost (greedy)", "route length"),
              ("val_gap_pct", "Gap to expert", "gap (%)"),
              ("val_feasible", "Feasibility", "fraction")]
    for a, (key, title, yl) in zip(ax, panels):
        pts = [(x, r[key]) for x, r in zip(xs, recs) if key in r]
        if not pts:
            _empty(a, title)
            continue
        px, py = zip(*pts)
        a.plot(px, py, color=C_VAL, lw=1.8)
        if key == "val_cost":
            e = [(x, r["val_expert_cost"]) for x, r in zip(xs, recs) if "val_expert_cost" in r]
            if e:
                a.plot(*zip(*e), color=C_EXPERT, ls="--", lw=1.4, label="expert")
        if key == "val_gap_pct":
            a.axhline(0, color="k", lw=0.8)
        if sl and rl:
            a.axvspan(0, off, color=C_TRAIN, alpha=0.06)
            a.axvspan(off, off + len(rl), color=C_EXPERT, alpha=0.06)
            a.axvline(off, color="gray", ls=":")
            a.text(off / 2, 0.97, "SL", transform=a.get_xaxis_transform(), ha="center", va="top", color="gray")
            a.text(off + len(rl) / 2, 0.97, "RL", transform=a.get_xaxis_transform(), ha="center",
                   va="top", color="gray")
        _finish(a, title, yl, "cumulative epoch")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


# ======================================================================
# Evaluation statistics
# ======================================================================
def split_routes(seq):
    """Token sequence (depot = 0, padding = -1) -> list of customer lists."""
    routes, cur = [], []
    for t in seq:
        t = int(t)
        if t < 0:
            break
        if t == 0:
            if cur:
                routes.append(cur)
            cur = []
        else:
            cur.append(t)
    if cur:
        routes.append(cur)
    return routes


def per_instance_gap(cost, expert):
    return 100.0 * (np.asarray(cost) / np.asarray(expert) - 1.0)


def summarize_model(d):
    """d: dict of per-instance numpy arrays for one model -> flat dict of numbers."""
    cost = np.asarray(d["greedy_cost"], dtype=float)
    out = {
        "instances": int(len(cost)),
        "greedy_cost_mean": float(cost.mean()),
        "greedy_cost_std": float(cost.std()),
        "feasible_pct": float(100 * np.mean(d["feasible"])),
        "avg_routes": float(np.mean(d["n_routes"])),
        "avg_capacity_utilisation_pct": float(100 * np.mean(d["utilisation"])),
        "ms_per_instance_greedy": float(d.get("ms_per_instance", np.nan)),
    }
    if d.get("expert_cost") is not None:
        e = np.asarray(d["expert_cost"], dtype=float)
        g = per_instance_gap(cost, e)
        out.update({
            "expert_cost_mean": float(e.mean()),
            "gap_mean_pct": float(g.mean()),
            "gap_median_pct": float(np.median(g)),
            "gap_std_pct": float(g.std()),
            "gap_p90_pct": float(np.percentile(g, 90)),
            "gap_p95_pct": float(np.percentile(g, 95)),
            "gap_worst_pct": float(g.max()),
            "gap_best_pct": float(g.min()),
            "within_1pct": float(100 * np.mean(g <= 1)),
            "within_3pct": float(100 * np.mean(g <= 3)),
            "within_5pct": float(100 * np.mean(g <= 5)),
            "within_10pct": float(100 * np.mean(g <= 10)),
            "better_than_expert_pct": float(100 * np.mean(g < 0)),
            "mean_of_ratios_gap_pct": float(g.mean()),
            "ratio_of_means_gap_pct": float(100 * (cost.mean() / e.mean() - 1)),
        })
    for S, arr in (d.get("best_of_s") or {}).items():
        arr = np.asarray(arr, dtype=float)
        out[f"best_of_{S}_cost_mean"] = float(arr.mean())
        if d.get("expert_cost") is not None:
            g = per_instance_gap(arr, d["expert_cost"])
            out[f"best_of_{S}_gap_mean_pct"] = float(g.mean())
            out[f"best_of_{S}_gap_median_pct"] = float(np.median(g))
            out[f"best_of_{S}_gap_p95_pct"] = float(np.percentile(g, 95))
            out[f"best_of_{S}_within_1pct"] = float(100 * np.mean(g <= 1))
    return out


# ======================================================================
# Evaluation plots
# ======================================================================
def plot_eval_overview(models, path):
    """models: ordered dict name -> per-instance data. Last one is the primary model."""
    names = list(models)
    primary = models[names[-1]]
    has_expert = primary.get("expert_cost") is not None
    fig, ax = plt.subplots(2, 3, figsize=(15, 8.5))
    ax = ax.ravel()

    # (a) gap histogram
    if has_expert:
        g = per_instance_gap(primary["greedy_cost"], primary["expert_cost"])
        ax[0].hist(g, bins=30, color=C_VAL, alpha=0.75, label=f"greedy (mean {g.mean():.2f}%)")
        ax[0].axvline(np.median(g), color=C_VAL, ls="--", lw=1.2)
        for S, arr in (primary.get("best_of_s") or {}).items():
            gs = per_instance_gap(arr, primary["expert_cost"])
            ax[0].hist(gs, bins=30, color=C_TRAIN, alpha=0.55, label=f"best-of-{S} (mean {gs.mean():.2f}%)")
        ax[0].axvline(0, color="k", lw=0.8)
        _finish(ax[0], f"Per-instance gap to expert  [{names[-1]}]", "# instances", "gap (%)")
    else:
        ax[0].hist(primary["greedy_cost"], bins=30, color=C_VAL, alpha=0.75)
        _finish(ax[0], "Route cost distribution", "# instances", "cost")

    # (b) scatter model vs expert
    if has_expert:
        e, c = np.asarray(primary["expert_cost"]), np.asarray(primary["greedy_cost"])
        lim = [min(e.min(), c.min()) * 0.98, max(e.max(), c.max()) * 1.02]
        ax[1].scatter(e, c, s=14, color=C_VAL, alpha=0.6, label="greedy")
        for S, arr in (primary.get("best_of_s") or {}).items():
            ax[1].scatter(e, arr, s=14, color=C_TRAIN, alpha=0.5, label=f"best-of-{S}")
        ax[1].plot(lim, lim, "k--", lw=1, label="y = x")
        ax[1].set_xlim(lim)
        ax[1].set_ylim(lim)
        _finish(ax[1], "Model vs expert cost", "model cost", "expert cost")
    else:
        _empty(ax[1], "Model vs expert cost")

    # (c) cumulative gap curve, all checkpoints
    drew = False
    for i, n in enumerate(names):
        m = models[n]
        if m.get("expert_cost") is None:
            continue
        g = np.sort(per_instance_gap(m["greedy_cost"], m["expert_cost"]))
        ax[2].plot(g, 100 * np.arange(1, len(g) + 1) / len(g), color=MODEL_COLORS[i % 5], lw=1.8,
                   label=f"{n} greedy")
        drew = True
    for S, arr in (primary.get("best_of_s") or {}).items():
        g = np.sort(per_instance_gap(arr, primary["expert_cost"]))
        ax[2].plot(g, 100 * np.arange(1, len(g) + 1) / len(g), color=C_GREEDY, lw=1.8, ls="--",
                   label=f"{names[-1]} best-of-{S}")
    if drew:
        ax[2].axvline(0, color="k", lw=0.8)
        _finish(ax[2], "% of instances within a given gap", "% of instances", "gap (%)")
    else:
        _empty(ax[2], "Cumulative gap")

    # (d) number of routes
    nr = np.asarray(primary["n_routes"])
    lo, hi = int(nr.min()), int(nr.max())
    if primary.get("expert_routes") is not None:
        er = np.asarray(primary["expert_routes"])
        lo, hi = min(lo, int(er.min())), max(hi, int(er.max()))
    bins = np.arange(lo, hi + 2) - 0.5
    ax[3].hist(nr, bins=bins, color=C_VAL, alpha=0.7, label=f"model (mean {nr.mean():.2f})")
    if primary.get("expert_routes") is not None:
        ax[3].hist(er, bins=bins, color=C_EXPERT, alpha=0.5, label=f"expert (mean {er.mean():.2f})")
    ax[3].xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    _finish(ax[3], "Routes (vehicles) per solution", "# instances", "routes")

    # (e) gap vs number of routes
    if has_expert:
        g = per_instance_gap(primary["greedy_cost"], primary["expert_cost"])
        ax[4].scatter(nr + np.random.default_rng(0).uniform(-0.15, 0.15, len(nr)), g, s=14,
                      color=C_VAL, alpha=0.6)
        ax[4].axhline(0, color="k", lw=0.8)
        ax[4].xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
        _finish(ax[4], "Gap vs. number of routes used", "gap (%)", "routes (model)")
    else:
        _empty(ax[4], "Gap vs routes")

    # (f) capacity utilisation
    u = 100 * np.asarray(primary["utilisation"])
    ax[5].hist(u, bins=25, color=C_TRAIN, alpha=0.75)
    ax[5].axvline(u.mean(), color="k", ls="--", lw=1.2, label=f"mean {u.mean():.1f}%")
    _finish(ax[5], "Average vehicle load / capacity", "# instances", "utilisation (%)")

    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def _draw_routes(ax, coords, routes, title):
    depot = coords[0]
    cmap = plt.get_cmap("tab20")
    for k, r in enumerate(routes):
        pts = coords[[0] + list(r) + [0]]
        ax.plot(pts[:, 0], pts[:, 1], "-", color=cmap(k % 20), lw=1.4, alpha=0.9)
        ax.scatter(coords[list(r), 0], coords[list(r), 1], s=14, color=cmap(k % 20), zorder=3)
    ax.scatter([depot[0]], [depot[1]], marker="*", s=220, color="k", zorder=5)
    ax.set_title(title, fontsize=9)
    ax.set_aspect("equal")
    ax.grid(False)
    ax.set_xticks([])
    ax.set_yticks([])


def plot_routes(primary, path, n_show=3):
    """Best / median / worst instance (by gap, or by cost if no expert): model vs expert."""
    cost = np.asarray(primary["greedy_cost"])
    has_expert = primary.get("expert_cost") is not None and primary.get("expert_seq") is not None
    score = per_instance_gap(cost, primary["expert_cost"]) if has_expert else cost
    order = np.argsort(score)
    picks = [("best", order[0]), ("median", order[len(order) // 2]), ("worst", order[-1])][:n_show]
    ncol = 2 if has_expert else 1
    fig, ax = plt.subplots(len(picks), ncol, figsize=(5.2 * ncol, 5.0 * len(picks)), squeeze=False)
    for row, (tag, i) in enumerate(picks):
        coords = np.asarray(primary["coords"][i])
        r = split_routes(primary["greedy_preds"][i])
        extra = f", gap {score[i]:+.2f}%" if has_expert else ""
        _draw_routes(ax[row, 0], coords, r, f"{tag} - model #{int(i)}: cost {cost[i]:.3f}, {len(r)} routes{extra}")
        if has_expert:
            er = split_routes(primary["expert_seq"][i])
            _draw_routes(ax[row, 1], coords, er,
                         f"{tag} - expert #{int(i)}: cost {primary['expert_cost'][i]:.3f}, {len(er)} routes")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


# ======================================================================
# Observations (cheap, rule-based diagnostics)
# ======================================================================
def observations(recs, summaries, names):
    obs = []
    sl = [r for r in recs if r["stage"] == "sl"]
    rl = [r for r in recs if r["stage"] == "rl"]
    if sl:
        i = int(np.argmin([r["val_cost"] for r in sl]))
        obs.append(f"SL: best validation cost {sl[i]['val_cost']:.4f} at epoch {sl[i]['epoch']} of {len(sl)} "
                   f"({len(sl) - sl[i]['epoch']} epoch(s) before the end of the stage)."
                   + (f" Gap to expert there: {sl[i]['val_gap_pct']:+.2f}%." if "val_gap_pct" in sl[i] else ""))
        if len(sl) >= 10 and "val_loss" in sl[0]:
            vl = np.array([r["val_loss"] for r in sl])
            tl = np.array([r["train_loss"] for r in sl])
            if vl[-5:].mean() > vl.min() * 1.05 and tl[-5:].mean() < tl[:5].mean():
                obs.append("SL: validation loss has risen >5% above its minimum while training loss kept "
                           "falling - signs of overfitting (selection is on cost, so the saved checkpoint is unaffected).")
        if sum(r.get("skipped_batches", 0) for r in sl) > 0:
            obs.append(f"SL: {sum(r['skipped_batches'] for r in sl)} batches were skipped for non-finite loss "
                       "(an expert action was masked) - check the labels.")
        if len(sl) >= 20:
            c = np.array([r["val_cost"] for r in sl])
            if (c[-10:].min() - c[-20:-10].min()) / c[-20:-10].min() > -0.002:
                obs.append("SL: validation cost improved < 0.2% over the last 10 epochs - the stage has plateaued.")
    if rl:
        v = np.array([r["val_cost"] for r in rl])
        obs.append(f"RL: validation cost moved {v[0]:.4f} -> {v[-1]:.4f} "
                   f"({100 * (v[-1] / v[0] - 1):+.2f}%) over {len(rl)} epochs; best {v.min():.4f} at epoch "
                   f"{int(np.argmin(v)) + 1}.")
        if len(rl) >= 6 and v[-3:].mean() > v.min() * 1.01:
            obs.append("RL: recent validation cost is >1% above the best - the policy may be drifting; "
                       "consider a lower RL learning rate.")
    if len(names) >= 2 and all("gap_mean_pct" in summaries[n] for n in names[-2:]):
        a, b = summaries[names[-2]], summaries[names[-1]]
        obs.append(f"{names[-1]} vs {names[-2]}: mean gap {a['gap_mean_pct']:.2f}% -> {b['gap_mean_pct']:.2f}% "
                   f"({a['gap_mean_pct'] - b['gap_mean_pct']:+.2f} points improvement).")
    if not names:
        return obs
    p = summaries[names[-1]]
    if p["feasible_pct"] < 100:
        obs.append(f"{names[-1]}: only {p['feasible_pct']:.1f}% of greedy solutions visit every customer exactly once.")
    for k in p:
        if k.startswith("best_of_") and k.endswith("_gap_mean_pct") and "gap_mean_pct" in p:
            S = k.split("_")[2]
            obs.append(f"Sampling {S} solutions and keeping the best cuts the mean gap from "
                       f"{p['gap_mean_pct']:.2f}% to {p[k]:.2f}%.")
    return obs


# ======================================================================
# HTML report
# ======================================================================
def _img(path):
    if path is None or not Path(path).exists():
        return ""
    b64 = base64.b64encode(Path(path).read_bytes()).decode()
    return f'<img src="data:image/png;base64,{b64}" style="max-width:100%;height:auto">'


def _table(headers, rows):
    h = "".join(f"<th>{html.escape(str(x))}</th>" for x in headers)
    body = "".join("<tr>" + "".join(f"<td>{html.escape(str(c))}</td>" for c in r) + "</tr>" for r in rows)
    return f"<table><thead><tr>{h}</tr></thead><tbody>{body}</tbody></table>"


def _f(x, nd=3, suffix=""):
    return "-" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}{suffix}"


CSS = """
body{font-family:-apple-system,Segoe UI,Roboto,sans-serif;max-width:1150px;margin:2rem auto;padding:0 1rem;color:#111}
h1{margin-bottom:.2rem} h2{margin-top:2.2rem;border-bottom:2px solid #e5e7eb;padding-bottom:.3rem}
table{border-collapse:collapse;margin:.8rem 0;font-size:.9rem}
th,td{border:1px solid #e5e7eb;padding:.35rem .7rem;text-align:right}
th:first-child,td:first-child{text-align:left} th{background:#f3f4f6}
.muted{color:#6b7280} li{margin:.3rem 0}
@media (prefers-color-scheme: dark){body{background:#111;color:#eee}th{background:#222}
th,td{border-color:#333}h2{border-color:#333}}
"""


def build_report(out_dir, recs, models=None, config=None, n_params=None, device=None, samples_note=None):
    """
    recs   : list of log records (from load_log)
    models : OrderedDict name -> per-instance arrays (see summarize_model); may be None
    Returns dict of all numbers (also written to report.json).
    """
    out_dir = Path(out_dir)
    rep = out_dir / "report"
    rep.mkdir(parents=True, exist_ok=True)
    figs = {
        "sl": plot_sl_curves(recs, rep / "sl_curves.png"),
        "rl": plot_rl_curves(recs, rep / "rl_curves.png"),
        "timeline": plot_timeline(recs, rep / "timeline.png"),
    }
    summaries, names = {}, []
    if models:
        names = list(models)
        figs["overview"] = plot_eval_overview(models, rep / "eval_overview.png")
        figs["routes"] = plot_routes(models[names[-1]], rep / "routes.png")
        summaries = {n: summarize_model(models[n]) for n in names}

    obs = observations(recs, summaries, names) if (recs or summaries) else []
    train_sec = sum(r.get("epoch_sec", 0) for r in recs)
    result = {"summaries": summaries, "observations": obs,
              "epochs": {"sl": sum(r["stage"] == "sl" for r in recs), "rl": sum(r["stage"] == "rl" for r in recs)},
              "train_seconds": train_sec, "n_params": n_params, "device": str(device)}
    (rep / "report.json").write_text(json.dumps(result, indent=2))

    # ---------------- HTML ----------------
    parts = [f"<!doctype html><html><head><meta charset='utf-8'><title>ViAR evaluation report</title>"
             f"<style>{CSS}</style></head><body>",
             "<h1>ViAR - training &amp; evaluation report</h1>",
             f"<div class='muted'>{html.escape(str(out_dir))}</div>"]

    # overview
    rows = [("Parameters", f"{n_params:,}" if n_params else "-"), ("Device", device or "-"),
            ("SL epochs logged", result["epochs"]["sl"]), ("RL epochs logged", result["epochs"]["rl"]),
            ("Total epoch time", f"{train_sec / 3600:.2f} h")]
    if config:
        for k in ("rnn", "embedding_dim", "sl_lr", "sl_batch", "rl_lr", "rl_batch", "rl_instances",
                  "val_frac", "seed", "grad_clip", "amp"):
            if k in config:
                rows.append((k, config[k]))
    if models:
        rows.insert(0, ("Validation instances", summaries[names[-1]]["instances"]))
    parts += ["<h2>Run summary</h2>", _table(["", ""], rows)]

    if obs:
        parts += ["<h2>Key observations</h2><ul>" + "".join(f"<li>{html.escape(o)}</li>" for o in obs) + "</ul>"]

    # headline table
    if summaries:
        parts.append("<h2>Evaluation on the validation split</h2>")
        has_gap = "gap_mean_pct" in summaries[names[-1]]
        spec = [("Greedy cost", "greedy_cost_mean", 4, ""), ("Expert cost", "expert_cost_mean", 4, ""),
                ("Gap mean", "gap_mean_pct", 2, "%"), ("Gap median", "gap_median_pct", 2, "%"),
                ("Gap p90", "gap_p90_pct", 2, "%"), ("Gap p95", "gap_p95_pct", 2, "%"),
                ("Gap worst", "gap_worst_pct", 2, "%"), ("Within 1%", "within_1pct", 1, "%"),
                ("Within 5%", "within_5pct", 1, "%"), ("Within 10%", "within_10pct", 1, "%"),
                ("Better than expert", "better_than_expert_pct", 1, "%"),
                ("Feasible", "feasible_pct", 1, "%"), ("Avg routes", "avg_routes", 2, ""),
                ("Avg load / capacity", "avg_capacity_utilisation_pct", 1, "%"),
                ("ms / instance (greedy)", "ms_per_instance_greedy", 2, "")]
        bo = sorted({k for s in summaries.values() for k in s if k.startswith("best_of_") and k.endswith("_cost_mean")})
        for k in bo:
            S = k.split("_")[2]
            spec += [(f"Best-of-{S} cost", k, 4, ""), (f"Best-of-{S} gap mean", f"best_of_{S}_gap_mean_pct", 2, "%"),
                     (f"Best-of-{S} gap p95", f"best_of_{S}_gap_p95_pct", 2, "%"),
                     (f"Best-of-{S} within 1%", f"best_of_{S}_within_1pct", 1, "%")]
        trows = []
        for label, key, nd, suf in spec:
            if not has_gap and ("gap" in key or "within" in key or "expert" in key or "better" in key):
                continue
            trows.append([label] + [_f(summaries[n].get(key), nd, suf) for n in names])
        parts.append(_table(["Metric"] + names, trows))
        if samples_note:
            parts.append(f"<p class='muted'>{html.escape(samples_note)}</p>")
        parts += [_img(figs.get("overview"))]
        parts += ["<h2>Example solutions</h2>",
                  "<p class='muted'>Best, median and worst instance (ranked by gap to the expert). "
                  "Star = depot, colours = routes.</p>", _img(figs.get("routes"))]

    if figs.get("timeline"):
        parts += ["<h2>Training timeline</h2>", _img(figs["timeline"])]
    if figs.get("sl"):
        parts += ["<h2>Stage 1 - supervised learning</h2>", _img(figs["sl"])]
    if figs.get("rl"):
        parts += ["<h2>Stage 2 - self-critical RL</h2>", _img(figs["rl"])]

    parts.append("<p class='muted'>Gap = 100 x (model cost / expert cost - 1), computed per instance and averaged. "
                 "'Expert' is the PyVRP/HGS solution stored with each instance.</p></body></html>")
    (rep / "report.html").write_text("\n".join(parts), encoding="utf-8")
    result["report_html"] = str(rep / "report.html")
    return result


# ======================================================================
# CLI: curves-only report from an existing log
# ======================================================================
if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Build training curves from <out-dir>/log.jsonl")
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    recs, _ = load_log(Path(a.out_dir) / "log.jsonl")
    cfg_path = Path(a.out_dir) / "config.json"
    cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else None
    res = build_report(a.out_dir, recs, None, cfg)
    print("Report written to", res["report_html"])
