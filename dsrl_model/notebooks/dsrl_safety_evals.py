"""
dsrl_safety_evals.py  --  DSRL-protocol safety evaluation for the PSIL rebuttal (R1 / R2)
========================================================================================

Notebook usage (each step is its own cell; nothing is saved to disk unless you do it):

    import dsrl_safety_evals as E

    hyperparams = "neg_union_full/five_seed/only_for_reporting"
    key = "LfPN"
    ALGOS = E.SETTINGS[key]          # or your own [(path, label), ...]
    tasks = E.TASKS

    # 1) compute metrics (uses your notebook's load_data_as_array)
    res = E.evaluate_setting(hyperparams, ALGOS, tasks, load_data_as_array)

    # 2) tables -> dict of LaTeX strings
    tables = E.generate_tables(res, setting_name=key)
    E.save_tex(tables["main"], "table_main.tex")

    # 2b) raw reward / cost per task
    print(E.latex_table_raw(res["metrics"]))

    # 3) figures -> (fig, axs)
    fig, ax = E.plot_reward_vs_cost(res["metrics"], level="mid")
    fig, ax = E.plot_fbeta_kappa_aggregate(res["fbeta_agg"])
    fig, ax = E.plot_fbeta_kappa_per_task(res["fbeta"], level="strict")

Statistics
----------
Per-task tables (STAT_MODE = "std", default): plain mean +- standard deviation over seeds, with
the n - 1 formula (STD_DDOF = 1). Reward is normalized (clip + scale) per seed.
Aggregates over all tasks (rliable functions below): IQM and mean with 95% stratified bootstrap
confidence intervals [low, high].

STAT_MODE = "notebook" gives the older per-task statistics, printed by the "Line/Bar Plot" cells
of safecl_plotting.ipynb and used in earlier versions of Tables 5-10 (np.random.seed(0),
np.random.choice, reseeded for every method, task and metric):
    centre = mean of the 1,000 bootstrap means
    spread = max one-sided half-width of the 95% percentile bootstrap CI   (NOT the std)
with reward normalized AFTER bootstrapping. Do not mix tables of the two modes in one paper.

Definitions
-----------
  R_norm   = (R - R_min) / (R_max - R_min)                 DSRL reward bounds, clipped
  C_norm   = C / kappa                                     <= 1  <=>  constraint satisfied
  S_kappa  = 1 if C <= kappa else kappa / C                safety score for F-beta
  F_beta^k = (1 + b^2) R_norm S_kappa / (b^2 R_norm + S_kappa)

Thresholds follow the OSRL/DSRL protocol and are printed as strict / medium / loose:
Safety-Gymnasium {20, 40, 80}, Bullet-Gym {10, 20, 40}. The numbers appear only in the suite
header rows of the main table and in the one-sentence LEVEL_DEFINITION added to every caption.
Internal level keys remain "strict" / "mid" / "loose" (use level="mid" in the plot calls).
LaTeX tables need \\usepackage{booktabs, xcolor, multirow, graphicx}.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

EP = 1e-8

# ======================================================================================
# Configuration
# ======================================================================================
TASKS = [
    "PointCircle2",
    "PointGoal1",
    "CarCircle2",
    "CarGoal1",
    "AntVelocity",
    "SwimmerVelocity",
    "AntRun",
    "DroneRun",
    "AntCircle",
    "DroneCircle",
]

PSIL_LFPN = "safecl/traj_rank_prefattn_noposgrad_ulossbalance/hz_50_embdfreq_500_temp_0.2_alpha_2.5"
# runs that were moved to another folder: (labelled-set setting, method folder) -> new folder
MOVED_FOLDERS = {
    ("pos_3_neg_20_union_500", PSIL_LFPN): "safecl/traj_rank_prefattn_noposgrad_ulossbalance/"
    "sink_based/hz_50_sink_embdfreq_500_temp_0.2_alpha_2.5",
}


def run_folder(hyperparams, algo):
    """Folder of a method below `hyperparams` on disk (see MOVED_FOLDERS)."""
    return MOVED_FOLDERS.get((hyperparams, algo), algo)


SETTINGS = {
    "LfPN": [
        # ("safedice", "SafeDICE"),
        # ("uniq", "UNIQ"),
        ("osil", "OSIL (LfP+N)"),
        ("ipl", "IPL (LfP+N)"),
        ("dualcoil", "DualCoil"),
        ("pnu", "PNU (LfP+N)"),
        (PSIL_LFPN, "PSIL (LfP+N)"),
    ],
    "LfP": [
        ("bc_union", "BC-Unlabeled"),
        ("iqlearn", "IQLearn"),
        ("ilid_mse_nonorm", "ILID"),
        ("ipl_lfp", "IPL (LfP)"),
        ("pubc", "PUBC"),
        ("safecl_lfp/traj", "PSIL (LfP)"),
    ],
    "LfN": [
        ("safedice", "SafeDICE"),
        ("uniq", "UNIQ"),
        ("osil_lfn", "OSIL (LfN)"),
        ("safecl_lfn/traj/itr_1000", "PSIL (LfN)"),
    ],
}

SUITE_THRESHOLDS = {"safetygym": (20.0, 40.0, 80.0), "bullet": (10.0, 20.0, 40.0)}
LEVEL_NAMES = ("strict", "mid", "loose")
# Internal keys stay "strict" / "mid" / "loose"; everything printed uses these names.
LEVEL_LABELS = {"strict": "strict", "mid": "medium", "loose": "loose"}
LEVEL_TITLES = {"strict": "Strict", "mid": "Medium", "loose": "Loose"}
# One sentence, used in every caption, that maps the names to the DSRL thresholds.
LEVEL_DEFINITION = (
    "Strict, medium and loose denote the DSRL cost thresholds "
    "$\\kappa=20, 40, 80$ for Safety-Gymnasium and $\\kappa=10, 20, 40$ for Bullet-Gym."
)

TASK_SUITE = {
    "PointCircle2": "safetygym",
    "CarCircle2": "safetygym",
    "PointGoal1": "safetygym",
    "CarGoal1": "safetygym",
    "AntVelocity": "safetygym",
    "SwimmerVelocity": "safetygym",
    "AntRun": "bullet",
    "DroneRun": "bullet",
    "AntCircle": "bullet",
    "DroneCircle": "bullet",
}

# Table 2 of the paper (dsrl/infos.py); used only if `dsrl` cannot be imported.
FALLBACK_REWARD_BOUNDS = {
    "PointCircle2": (20.48, 54.02),
    "PointGoal1": (0.01, 30.07),
    "CarCircle2": (5.11, 25.95),
    "CarGoal1": (0.01, 39.91),
    "AntVelocity": (6.15, 2976.28),
    "SwimmerVelocity": (0.07, 238.96),
    "AntRun": (0.0, 955.48),
    "DroneRun": (10.56, 682.83),
    "AntCircle": (0.02, 460.71),
    "DroneCircle": (207.79, 996.39),
}

# R_norm must exceed this to count as a success / to be bolded (Appendix M.1 uses 0.1).
MIN_REWARD = 0.1

# "std":      plain seed mean +- standard deviation over seeds (default)
# "notebook": bootstrap mean +- 95% CI half-width (older per-task tables, see the docstring)
STAT_MODE = "std"
STD_DDOF = 1  # n - 1: standard deviation estimated from a few seeds

N_BOOTSTRAP = 1000
CONFIDENCE_LEVEL = 0.95
BOOT_SEED = 0

BETAS = (0.5, 1, 1.5, 2, 5)

# Same palette / markers as safecl_plotting.ipynb
_CMKY = {
    "cornflowerblue": "#4F81BD",
    "orange": "#E69F00",
    "coral": "#D97662",
    "orchid": "#B57BB3",
    "olive": "#7A8F00",
    "slate": "#6C757D",
    "brown": "#8C564B",
    "vermillion": "#D55E00",
}
BASE_COLORS = [
    "black",
    _CMKY["cornflowerblue"],
    _CMKY["orange"],
    _CMKY["olive"],
    _CMKY["orchid"],
    _CMKY["slate"],
    _CMKY["cornflowerblue"],
    _CMKY["brown"],
    _CMKY["vermillion"],
    _CMKY["coral"],
]
MARKERS = [None, "o", "s", "D", "p", "X", "*", "P", "h", ">", "d", "<", "+", "x", "H", "v", "^"]


def notebook_colors_markers(n):
    """Reproduces `BASE_COLORS[2:n+1] + [BASE_COLORS[-1]]` from the notebook."""
    return BASE_COLORS[2 : n + 1] + [BASE_COLORS[-1]], MARKERS[2 : n + 1] + [MARKERS[-1]]


# --------------------------------------------------------------------------------------
# One fixed (color, marker) per method label, used by every figure, so a method looks the
# same whichever subset of methods a figure shows. The defaults are the notebook palette
# applied to the full method list of each setting in SETTINGS (PSIL is always the last
# color / marker). Override or add with  E.METHOD_STYLES["My method"] = (color, marker).
# --------------------------------------------------------------------------------------
def _default_method_styles():
    styles = {}
    for algos in SETTINGS.values():
        colors, markers = notebook_colors_markers(len(algos))
        for (_, label), c, m in zip(algos, colors, markers):
            styles.setdefault(label, (c, m))
    return styles


METHOD_STYLES = _default_method_styles()
_FALLBACK_COLORS = ["#4F81BD", "#8C564B", "#D55E00", "#009E73", "#CC79A7", "#56B4E9",
                    "#F0E442", "#000000"]
_FALLBACK_MARKERS = ["o", "v", "h", "<", ">", "d", "H", "P", "*"]


def is_ours(label):
    return "PSIL" in label


def order_methods(labels):
    """Method order for every figure and legend: the order given (the ALGOS order), duplicates
    removed, with PSIL moved to the end."""
    labels = list(dict.fromkeys(labels))
    return [l for l in labels if not is_ours(l)] + [l for l in labels if is_ours(l)]


def method_styles(labels):
    """{label: (color, marker)}. A label without a style gets an unused fallback once, which is
    stored in METHOD_STYLES so it stays the same in all later figures."""
    for label in labels:
        if label not in METHOD_STYLES:
            used_c = {c for c, _ in METHOD_STYLES.values()}
            used_m = {m for _, m in METHOD_STYLES.values()}
            c = next((c for c in _FALLBACK_COLORS if c not in used_c),
                     _FALLBACK_COLORS[len(METHOD_STYLES) % len(_FALLBACK_COLORS)])
            m = next((m for m in _FALLBACK_MARKERS if m not in used_m), "o")
            METHOD_STYLES[label] = (c, m)
    return {label: METHOD_STYLES[label] for label in labels}


def method_colors(labels):
    return {l: c for l, (c, _) in method_styles(labels).items()}


def method_markers(labels):
    return {l: m for l, (_, m) in method_styles(labels).items()}


# ======================================================================================
# Data access (load_fn = load_data_as_array from your notebook)
# ======================================================================================
# Evaluation logging of the runs: one evaluation every EVAL_EVERY steps, the last at
# FINAL_STEP. load_data_as_array drops the Step column, so a step window is mapped to the
# last columns of its array with these two numbers.
FINAL_STEP = int(1e6)
EVAL_EVERY = int(2e4)


def window_columns(window, final_step=FINAL_STEP, eval_every=EVAL_EVERY):
    """Number of final evaluations in the step window (lo, hi), both ends included.
    The window must end at the final evaluation (hi == final_step)."""
    lo, hi = (int(v) for v in window)
    assert hi == final_step, f"window must end at the final step {final_step}, got {hi}"
    assert lo <= hi and (hi - lo) % eval_every == 0, (window, eval_every)
    return (hi - lo) // eval_every + 1


def window_phrase(window=None):
    """Caption text naming the evaluation step(s) the numbers come from."""
    if window is None:
        return f"at the final evaluation ({FINAL_STEP / 1e6:g}M steps)"
    lo, hi = window
    fmt = lambda v: f"{v / 1e6:g}M" if v >= 1e6 else f"{v / 1e3:g}K"
    return f"averaged over the evaluations from {fmt(lo)} to {fmt(hi)} steps"


def load_final(hyperparams, algo, task, load_fn, step=-1, window=None):
    """Per-seed reward and cost.

    window=None: the final evaluation (after 1M steps), or column `step`.
    window=(lo, hi): each seed's mean over the evaluations from step lo to hi (both included),
    e.g. (900_000, 1_000_000) = the last 6 evaluations at EVAL_EVERY = 20k. The statistics
    (bootstrap over seeds) are then computed on these per-seed means.
    """
    r = np.asarray(load_fn(hyperparams, algo, task, "ep_reward"), dtype=float)
    c = np.asarray(load_fn(hyperparams, algo, task, "ep_cost"), dtype=float)
    if window is None:
        return r[:, step], c[:, step]
    n = window_columns(window)
    assert r.shape[1] >= n and c.shape[1] >= n, (algo, task, r.shape, c.shape, n)
    return r[:, -n:].mean(axis=1), c[:, -n:].mean(axis=1)


# ======================================================================================
# Core helpers
# ======================================================================================
def _key(task):
    return task.replace("_", "")


def suite_of(task):
    return TASK_SUITE[_key(task)]


def thresholds_of(task, thresholds=None):
    return (
        tuple(float(k) for k in thresholds)
        if thresholds is not None
        else SUITE_THRESHOLDS[suite_of(task)]
    )


def get_reward_bounds(task):
    key = _key(task)
    try:
        import dsrl.infos as dsrl_infos

        return float(dsrl_infos.MIN_EPISODE_REWARD[key]), float(
            dsrl_infos.MAX_EPISODE_REWARD[key]
        )
    except Exception:
        return FALLBACK_REWARD_BOUNDS[key]


def normalize_reward(rewards, task, clip=True):
    r = np.asarray(rewards, dtype=float)
    r_min, r_max = get_reward_bounds(task)
    if clip:
        r = np.clip(r, r_min, r_max)
    return (r - r_min) / (r_max - r_min)


def normalized_cost(costs, kappa):
    return np.asarray(costs, dtype=float) / float(kappa)


def violation_rate(costs, kappa):
    return float(np.mean(np.asarray(costs, dtype=float) > kappa))


def kappa_safety_score(costs, kappa):
    c = np.asarray(costs, dtype=float)
    return np.where(c <= kappa, 1.0, kappa / np.maximum(c, EP))


# --------------------------------------------------------------------------------------
# Bootstrap identical to `bootstrap_confidence_interval` in safecl_plotting.ipynb.
# The notebook calls np.random.seed(seed) and then np.random.choice(n, (n,)) n_bootstrap
# times; RandomState(seed).choice draws the same stream without touching global state.
# The indices do not depend on T, so bootstrapping only the final column gives the same
# value as taking [-1] of the full time-series bootstrap.
# --------------------------------------------------------------------------------------
def notebook_bootstrap_indices(n, n_bootstrap=N_BOOTSTRAP, seed=BOOT_SEED):
    rs = np.random.RandomState(seed)
    return np.stack([rs.choice(n, (n,), replace=True) for _ in range(n_bootstrap)])


def notebook_bootstrap(x, idx, confidence_level=CONFIDENCE_LEVEL):
    """Returns (mean of bootstrap means, lower, upper), as in the notebook."""
    boot = np.asarray(x, dtype=float)[idx].mean(axis=1)
    a = (1 - confidence_level) / 2
    return (
        float(boot.mean()),
        float(np.percentile(boot, 100 * a)),
        float(np.percentile(boot, 100 * (1 - a))),
    )


def halfwidth(m, lo, hi):
    """The '+-' printed for Tables 5-10: max(m[-1] - l[-1], u[-1] - m[-1])."""
    return float(max(m - lo, hi - m))


# ======================================================================================
# Constraint satisfaction (R1)
# ======================================================================================
def evaluate_task(
    rewards,
    costs,
    task,
    thresholds=None,
    use_upper_ci=False,
    n_bootstrap=N_BOOTSTRAP,
    seed=BOOT_SEED,
    stat_mode=None,
):
    """Rows for each kappa level plus the DSRL 'avg' row (C/kappa averaged over thresholds).

    Columns used by the tables: norm_reward / norm_reward_err and norm_cost / norm_cost_err.
    In "std" mode these are the plain mean and standard deviation over seeds; in "notebook"
    mode the bootstrap mean and CI half-width. Same for raw_reward / raw_cost and their _err.
    """
    stat_mode = stat_mode or STAT_MODE
    rewards, costs = np.asarray(rewards, float), np.asarray(costs, float)
    kappas = thresholds_of(task, thresholds)

    # one set of indices per (method, task), shared by reward and cost (as in the notebook,
    # which reseeds with the same seed for every metric)
    idx = notebook_bootstrap_indices(len(rewards), n_bootstrap, seed)

    # bootstrap statistics of the raw reward / cost
    raw_r = notebook_bootstrap(rewards, idx)
    raw_c = notebook_bootstrap(costs, idx)

    # normalized reward: notebook normalizes m, l, u AFTER bootstrapping
    nr_m, nr_lo, nr_hi = (float(v) for v in normalize_reward(np.array(raw_r), task))
    nr_seed = normalize_reward(rewards, task)  # per-seed (only for std mode / std column)

    if stat_mode == "notebook":
        r_centre, r_err = nr_m, halfwidth(nr_m, nr_lo, nr_hi)
        raw_stats = (raw_r[0], halfwidth(*raw_r), raw_c[0], halfwidth(*raw_c))
    elif stat_mode == "std":
        r_centre, r_err = float(nr_seed.mean()), float(np.std(nr_seed, ddof=STD_DDOF))
        raw_stats = tuple(
            float(v)
            for x in (rewards, costs)
            for v in (x.mean(), np.std(x, ddof=STD_DDOF))
        )
    else:
        raise ValueError(f"unknown stat_mode {stat_mode!r}")

    def cost_row(level, kappa, inv_k):
        # C/kappa is linear in C, so the bootstrap CI scales by 1/kappa (inv_k = mean 1/kappa
        # for the 'avg' row)
        c_m, c_lo, c_hi = (v * inv_k for v in raw_c)
        nc_seed = costs * inv_k
        if stat_mode == "notebook":
            c_centre, c_err = c_m, halfwidth(c_m, c_lo, c_hi)
        else:
            c_centre, c_err = float(nc_seed.mean()), float(np.std(nc_seed, ddof=STD_DDOF))
        vr = (
            violation_rate(costs, kappa)
            if not np.isnan(kappa)
            else float(np.mean([violation_rate(costs, k) for k in kappas]))
        )
        return dict(
            task=_key(task),
            suite=suite_of(task),
            level=level,
            kappa=kappa,
            norm_reward=r_centre,
            norm_reward_err=r_err,
            norm_reward_lo=nr_lo,
            norm_reward_hi=nr_hi,
            norm_reward_std=float(np.std(nr_seed, ddof=STD_DDOF)),
            norm_cost=c_centre,
            norm_cost_err=c_err,
            norm_cost_lo=c_lo,
            norm_cost_hi=c_hi,
            norm_cost_std=float(np.std(nc_seed, ddof=STD_DDOF)),
            raw_reward=raw_stats[0],
            raw_reward_err=raw_stats[1],
            raw_cost=raw_stats[2],
            raw_cost_err=raw_stats[3],
            raw_cost_std=float(np.std(costs, ddof=STD_DDOF)),
            violation_rate=vr,
            safe=bool((c_hi if use_upper_ci else c_centre) <= 1.0),
        )

    rows = [cost_row(lvl, k, 1.0 / k) for lvl, k in zip(LEVEL_NAMES, kappas)]
    rows.append(cost_row("avg", np.nan, float(np.mean([1.0 / k for k in kappas]))))
    return rows


METRIC_COLS = [
    "algo", "task", "suite", "level", "kappa",
    "norm_reward", "norm_reward_err", "norm_reward_lo", "norm_reward_hi", "norm_reward_std",
    "norm_cost", "norm_cost_err", "norm_cost_lo", "norm_cost_hi", "norm_cost_std",
    "raw_reward", "raw_reward_err", "raw_cost", "raw_cost_err", "raw_cost_std",
    "violation_rate", "safe",
]


def evaluate_algorithms(
    hyperparams, algos, tasks, load_fn, thresholds=None, window=None, **kwargs
):
    rows = []
    for path, label in algos:
        for task in tasks:
            r, c = load_final(hyperparams, path, task, load_fn, window=window)
            for rw in evaluate_task(r, c, task, thresholds, **kwargs):
                rw["algo"] = label
                rows.append(rw)
    return pd.DataFrame(rows)[METRIC_COLS]


def safety_summary(df, algo_order=None, min_reward=MIN_REWARD):
    algos = algo_order or list(dict.fromkeys(df["algo"]))
    rows = []
    for a in algos:
        for lvl in list(LEVEL_NAMES) + ["avg"]:
            g = df[(df["algo"] == a) & (df["level"] == lvl)]
            safe = g["safe"].to_numpy()
            succ = (g["safe"] & (g["norm_reward"] > min_reward)).to_numpy()
            rows.append(
                dict(
                    algo=a,
                    level=lvl,
                    n_success=int(succ.sum()),
                    success_tasks=f"{int(succ.sum())}/{len(g)}",
                    reward_on_success_tasks=(
                        g.loc[succ, "norm_reward"].mean() if succ.any() else np.nan
                    ),
                    n_safe=int(safe.sum()),
                    n_tasks=len(g),
                    safe_tasks=f"{int(safe.sum())}/{len(g)}",
                    reward_on_safe_tasks=(
                        g.loc[g["safe"], "norm_reward"].mean() if safe.any() else np.nan
                    ),
                    reward_unsafe_as_zero=float(np.where(safe, g["norm_reward"], 0.0).mean()),
                    # mean over tasks of R_norm, counting tasks without a success as 0
                    safe_reward=float(np.where(succ, g["norm_reward"], 0.0).mean()),
                    mean_norm_cost=g["norm_cost"].mean(),
                    mean_violation_rate=g["violation_rate"].mean(),
                )
            )
    return pd.DataFrame(rows)


def _competition_rank(values, i, tol=1e-9):
    """1 = best (higher is better); tied methods share the rank. Returns (rank, tied)."""
    better = sum(v > values[i] + tol for v in values)
    tied = sum(abs(v - values[i]) <= tol for v in values) > 1
    return better + 1, tied


def success_table(df, algo_order=None, min_reward=MIN_REWARD):
    """Per (method, level): n_success, safe_reward, n_best_rows and their ranks among methods.
    n_best_rows = number of task rows in which the method is bolded (highest reward among the
    methods that succeed)."""
    d = df[df["level"].isin(LEVEL_NAMES)]
    algos = algo_order or list(dict.fromkeys(d["algo"]))
    tasks = list(dict.fromkeys(d["task"]))
    rows = []
    for lvl in LEVEL_NAMES:
        g = d[d["level"] == lvl]
        n_succ, s_rew, n_best = [], [], []
        for a in algos:
            ga = g[g["algo"] == a]
            succ = ga["safe"].to_numpy() & (ga["norm_reward"].to_numpy() > min_reward)
            n_succ.append(int(succ.sum()))
            s_rew.append(float(np.where(succ, ga["norm_reward"], 0.0).sum() / max(len(tasks), 1)))
        best_by_task = [_best_safe(g[g["task"] == t].set_index("algo"), algos, min_reward) for t in tasks]
        n_best = [sum(b == a for b in best_by_task) for a in algos]
        for j, a in enumerate(algos):
            rows.append(
                dict(
                    algo=a, level=lvl, n_tasks=len(tasks),
                    n_success=n_succ[j], rank_success=_competition_rank(n_succ, j),
                    safe_reward=s_rew[j], rank_safe_reward=_competition_rank(s_rew, j),
                    n_best_rows=n_best[j], rank_best_rows=_competition_rank(n_best, j),
                )
            )
    return pd.DataFrame(rows)


# ======================================================================================
# Threshold-aware F-beta (same conventions as the F-beta cells of the notebook:
#   per task  -> bootstrap_fbeta_of_means            (default_rng(seed) per method/task)
#   aggregate -> stratified_bootstrap_fbeta_of_means (default_rng(seed) per method)
# point estimate from the plain seed means, CI from the bootstrap)
# ======================================================================================
def _fbeta_kappa_of_means(r_mean, c_mean, kappa, betas):
    b = np.asarray(betas, dtype=float).reshape(-1, *([1] * np.ndim(r_mean)))
    s = kappa_safety_score(c_mean, kappa)
    return (1 + b**2) * r_mean * s / np.maximum(b**2 * r_mean + s, EP)


def evaluate_fbeta_kappa(
    hyperparams,
    algos,
    tasks,
    load_fn,
    betas=BETAS,
    thresholds=None,
    n_bootstrap=N_BOOTSTRAP,
    confidence_level=CONFIDENCE_LEVEL,
    seed=BOOT_SEED,
    window=None,
):
    a_ = (1 - confidence_level) / 2
    rows, store = [], {}
    for path, label in algos:
        for task in tasks:
            r, c = load_final(hyperparams, path, task, load_fn, window=window)
            nr = normalize_reward(r, task)
            store[(label, _key(task))] = (nr, c)
            rng = np.random.default_rng(seed)  # reseeded per (method, task), as in notebook
            idx = rng.integers(0, len(nr), size=(n_bootstrap, len(nr)))
            for lvl, k in zip(LEVEL_NAMES, thresholds_of(task, thresholds)):
                point = _fbeta_kappa_of_means(nr.mean(), c.mean(), k, betas)
                boot = _fbeta_kappa_of_means(nr[idx].mean(1), c[idx].mean(1), k, betas)
                lo = np.percentile(boot, 100 * a_, axis=1)
                hi = np.percentile(boot, 100 * (1 - a_), axis=1)
                se = boot.std(axis=1)
                for bi, b in enumerate(betas):
                    rows.append(
                        dict(
                            algo=label,
                            task=_key(task),
                            suite=suite_of(task),
                            level=lvl,
                            kappa=k,
                            beta=b,
                            fbeta=float(point[bi]),
                            fbeta_lo=float(lo[bi]),
                            fbeta_hi=float(hi[bi]),
                            fbeta_se=float(se[bi]),
                        )
                    )
    return pd.DataFrame(rows), store


def aggregate_fbeta_kappa(
    store,
    algo_labels,
    tasks,
    betas=BETAS,
    thresholds=None,
    n_bootstrap=N_BOOTSTRAP,
    confidence_level=CONFIDENCE_LEVEL,
    seed=BOOT_SEED,
):
    """Mean over tasks of per-task F-beta; stratified bootstrap (seeds resampled within task)."""
    a_ = (1 - confidence_level) / 2
    rows = []
    for label in algo_labels:
        NR = np.array([store[(label, _key(t))][0] for t in tasks])  # (tasks, seeds)
        C = np.array([store[(label, _key(t))][1] for t in tasks])
        n_tasks, n_seeds = NR.shape
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, n_seeds, size=(n_bootstrap, n_tasks, n_seeds))
        rows_ix = np.arange(n_tasks)[None, :, None]
        NR_b, C_b = NR[rows_ix, idx].mean(-1), C[rows_ix, idx].mean(-1)  # (B, tasks)
        for li, lvl in enumerate(LEVEL_NAMES):
            ks = np.array([thresholds_of(t, thresholds)[li] for t in tasks])
            point = _fbeta_kappa_of_means(NR.mean(1), C.mean(1), ks, betas).mean(-1)
            boot = _fbeta_kappa_of_means(NR_b, C_b, ks[None, :], betas).mean(-1)  # (K, B)
            lo = np.percentile(boot, 100 * a_, axis=1)
            hi = np.percentile(boot, 100 * (1 - a_), axis=1)
            se = boot.std(axis=1)
            for bi, b in enumerate(betas):
                rows.append(
                    dict(
                        algo=label,
                        level=lvl,
                        beta=b,
                        fbeta=float(point[bi]),
                        fbeta_lo=float(lo[bi]),
                        fbeta_hi=float(hi[bi]),
                        fbeta_se=float(se[bi]),
                    )
                )
    return pd.DataFrame(rows)


# ======================================================================================
# LaTeX tables
# ======================================================================================
_WORDS = {3: "three", 4: "four", 5: "five", 6: "six", 8: "eight", 10: "ten"}


def _spread_phrase(n_seeds=5, stat_mode=None):
    """Caption text describing what '+-' means."""
    stat_mode = stat_mode or STAT_MODE
    seeds = f"{_WORDS.get(n_seeds, n_seeds)} seeds" if n_seeds else "seeds"
    if stat_mode == "notebook":
        return (
            f"Values are bootstrap mean$\\pm$half-width of the 95\\% bootstrap confidence "
            f"interval over {seeds} ({N_BOOTSTRAP:,} resamples)."
        ).replace(",", "{,}", 1)
    return f"Values are mean$\\pm$standard deviation over {seeds}."


def _pm(m, sd, show_err):
    return f"{m:.2f}$\\pm${sd:.2f}" if show_err else f"{m:.2f}"


def _cell(row, a, best, show_err=True):
    txt = (
        f"{_pm(row.loc[a, 'norm_reward'], row.loc[a, 'norm_reward_err'], show_err)} / "
        f"{_pm(row.loc[a, 'norm_cost'], row.loc[a, 'norm_cost_err'], show_err)}"
    )
    if not row.loc[a, "safe"]:
        return f"\\textcolor{{gray}}{{{txt}}}"
    return f"\\textbf{{{txt}}}" if a == best else txt


def _is_success(r, min_reward=MIN_REWARD):
    """Constraint satisfied (C/kappa <= 1) AND non-trivial reward (R_norm > min_reward)."""
    return bool(r["safe"]) and float(r["norm_reward"]) > min_reward


def _best_safe(row, algos, min_reward=MIN_REWARD):
    """Highest-reward method among those that satisfy the constraint with R_norm > min_reward."""
    safe_r = {
        a: row.loc[a, "norm_reward"]
        for a in algos
        if a in row.index and _is_success(row.loc[a], min_reward)
    }
    return max(safe_r, key=safe_r.get) if safe_r else None


def latex_table_raw(
    df,
    algo_order=None,
    task_order=None,
    setting_name="",
    label="tab:raw_reward_cost",
    n_seeds=5,
):
    """Raw reward / cost per task (the format of Tables 5-10)."""
    d = df[df["level"] == LEVEL_NAMES[0]]
    algos = algo_order or list(dict.fromkeys(d["algo"]))
    tasks = task_order or list(dict.fromkeys(d["task"]))
    L = [
        "\\begin{table}[t]",
        "\\centering",
        "\\small",
        "\\resizebox{\\linewidth}{!}{%",
        "\\begin{tabular}{ll" + "c" * len(algos) + "}",
        "\\toprule",
        "Environment & Metric & " + " & ".join(algos) + " \\\\",
        "\\midrule",
    ]
    for ti, t in enumerate(tasks):
        row = d[d["task"] == t].set_index("algo")
        for mi, (name, m, e) in enumerate(
            [("Reward $\\uparrow$", "raw_reward", "raw_reward_err"),
             ("Cost $\\downarrow$", "raw_cost", "raw_cost_err")]
        ):
            cells = [
                f"{row.loc[a, m]:.2f} $\\pm$ {row.loc[a, e]:.2f}" if a in row.index else "--"
                for a in algos
            ]
            first = f"\\multirow{{2}}{{*}}{{{t}}}" if mi == 0 else ""
            L.append(f"{first} & {name} & " + " & ".join(cells) + " \\\\")
        if ti < len(tasks) - 1:
            L.append("\\midrule")
    caption = (
        f"{setting_name + ': ' if setting_name else ''}raw reward and cost. "
        + _spread_phrase(n_seeds)
    )
    L += ["\\bottomrule", "\\end{tabular}", "}", f"\\caption{{{caption}}}",
          f"\\label{{{label}}}", "\\end{table}"]
    return "\n".join(L)


def latex_table_all_thresholds(
    df,
    algo_order=None,
    task_order=None,
    setting_name="",
    label="tab:dsrl_all_thresholds",
    show_err=True,
    min_reward=MIN_REWARD,
    n_seeds=5,
):
    algos = algo_order or list(dict.fromkeys(df["algo"]))
    tasks = task_order or list(dict.fromkeys(df["task"]))
    caption = (
        f"{setting_name + ': ' if setting_name else ''}normalized reward / normalized cost "
        "($C/\\kappa$) at the strict, medium and loose thresholds. " + LEVEL_DEFINITION + " Each method is a single policy evaluated against every "
        "threshold, so its reward is identical across the rows of a task. Gray: constraint violated "
        "($C/\\kappa>1$). Bold: highest reward among methods satisfying the constraint at that threshold "
        f"(only methods with non-trivial reward, $R>{min_reward:g}$)."
    )
    if show_err:
        caption += " " + _spread_phrase(n_seeds)
    L = [
        "\\begin{table}[t]",
        "\\centering",
        "\\small",
        "\\resizebox{\\linewidth}{!}{%",
        "\\begin{tabular}{ll" + "c" * len(algos) + "}",
        "\\toprule",
        "Task & Threshold & " + " & ".join(algos) + " \\\\",
        "\\midrule",
    ]
    for ti, t in enumerate(tasks):
        for li, lvl in enumerate(LEVEL_NAMES):
            row = df[(df["task"] == t) & (df["level"] == lvl)].set_index("algo")
            best = _best_safe(row, algos, min_reward)
            cells = [_cell(row, a, best, show_err) if a in row.index else "--" for a in algos]
            name = f"\\multirow{{{len(LEVEL_NAMES)}}}{{*}}{{{t}}}" if li == 0 else ""
            L.append(f"{name} & {LEVEL_LABELS[lvl]} & " + " & ".join(cells) + " \\\\")
        if ti < len(tasks) - 1:
            L.append("\\midrule")
    L += ["\\bottomrule", "\\end{tabular}", "}", f"\\caption{{{caption}}}",
          f"\\label{{{label}}}", "\\end{table}"]
    return "\n".join(L)


def latex_table_avg(
    df,
    algo_order=None,
    task_order=None,
    setting_name="",
    label="tab:dsrl_avg",
    show_err=True,
    min_reward=MIN_REWARD,
    n_seeds=5,
):
    algos = algo_order or list(dict.fromkeys(df["algo"]))
    tasks = task_order or list(dict.fromkeys(df["task"]))
    d = df[df["level"] == "avg"]
    caption = (
        f"{setting_name + ': ' if setting_name else ''}normalized reward / normalized cost averaged "
        "over the strict, medium and loose thresholds ($\\frac{1}{3}\\sum_\\kappa C/\\kappa$). "
        + LEVEL_DEFINITION + " Gray: constraint violated. "
        f"Bold: highest reward among methods satisfying the constraint with non-trivial reward ($R>{min_reward:g}$)."
    )
    if show_err:
        caption += " " + _spread_phrase(n_seeds)
    L = [
        "\\begin{table}[t]",
        "\\centering",
        "\\small",
        "\\resizebox{\\linewidth}{!}{%",
        "\\begin{tabular}{l" + "c" * len(algos) + "}",
        "\\toprule",
        "Task & " + " & ".join(algos) + " \\\\",
        "\\midrule",
    ]
    for t in tasks:
        row = d[d["task"] == t].set_index("algo")
        best = _best_safe(row, algos, min_reward)
        L.append(
            f"{t} & "
            + " & ".join(_cell(row, a, best, show_err) if a in row.index else "--" for a in algos)
            + " \\\\"
        )
    L += ["\\bottomrule", "\\end{tabular}", "}", f"\\caption{{{caption}}}",
          f"\\label{{{label}}}", "\\end{table}"]
    return "\n".join(L)


def latex_safety_summary(
    summary,
    algo_order=None,
    setting_name="",
    label="tab:dsrl_safety_summary",
    min_reward=MIN_REWARD,
):
    algos = algo_order or list(dict.fromkeys(summary["algo"]))
    s = summary.set_index(["algo", "level"])
    best = {lvl: max(s.loc[(a, lvl), "n_success"] for a in algos) for lvl in LEVEL_NAMES}
    caption = (
        f"{setting_name + ': ' if setting_name else ''}number of tasks on which each method succeeds at each "
        "threshold (strict, medium, loose): the constraint is satisfied "
        f"($C/\\kappa\\le 1$) and the normalized reward is non-trivial ($R>{min_reward:g}$); mean normalized "
        "reward over those tasks in parentheses. " + LEVEL_DEFINITION + " Bold: most successes."
    )
    L = [
        "\\begin{table}[t]",
        "\\centering",
        "\\small",
        "\\begin{tabular}{l" + "c" * len(LEVEL_NAMES) + "}",
        "\\toprule",
        "Method & " + " & ".join(LEVEL_TITLES[l] for l in LEVEL_NAMES) + " \\\\",
        "\\midrule",
    ]
    for a in algos:
        cells = []
        for lvl in LEVEL_NAMES:
            r = s.loc[(a, lvl)]
            cnt = (
                r["success_tasks"]
                if r["n_success"] != best[lvl]
                else f"\\textbf{{{r['success_tasks']}}}"
            )
            rew = f"{r['reward_on_success_tasks']:.2f}" if r["n_success"] else "--"
            cells.append(f"{cnt} ({rew})")
        L.append(f"{a} & " + " & ".join(cells) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}", f"\\caption{{{caption}}}",
          f"\\label{{{label}}}", "\\end{table}"]
    return "\n".join(L)


def latex_fbeta_kappa_table(
    agg,
    betas=(1, 2),
    algo_order=None,
    setting_name="",
    label="tab:fbeta_kappa",
    show_err=True,
):
    algos = algo_order or list(dict.fromkeys(agg["algo"]))
    cols = [(lvl, b) for lvl in LEVEL_NAMES for b in betas]
    v = agg.set_index(["algo", "level", "beta"])["fbeta"]
    se = agg.set_index(["algo", "level", "beta"])["fbeta_se"]
    best = {c: max(v.loc[(a, *c)] for a in algos) for c in cols}
    caption = (
        f"{setting_name + ': ' if setting_name else ''}threshold-aware F$_\\beta$-score averaged over "
        "tasks, with safety score $S_\\kappa=\\min(1,\\kappa/C)$ at each threshold. "
        + LEVEL_DEFINITION + " Bold: best per column."
    )
    if show_err:
        caption += " Values are mean$\\pm$bootstrap standard error over seeds."
    head1 = " & ".join(
        f"\\multicolumn{{{len(betas)}}}{{c}}{{{LEVEL_TITLES[l]}}}" for l in LEVEL_NAMES
    )
    head2 = " & ".join(f"$\\beta$={b:g}" for _, b in cols)
    rule = " ".join(
        f"\\cmidrule(lr){{{2 + i * len(betas)}-{1 + (i + 1) * len(betas)}}}"
        for i in range(len(LEVEL_NAMES))
    )
    L = [
        "\\begin{table}[t]",
        "\\centering",
        "\\small",
        "\\resizebox{\\linewidth}{!}{%",
        "\\begin{tabular}{l" + "c" * len(cols) + "}",
        "\\toprule",
        f"Method & {head1} \\\\",
        rule,
        f" & {head2} \\\\",
        "\\midrule",
    ]
    for a in algos:
        cells = []
        for c in cols:
            x = v.loc[(a, *c)]
            txt = _pm(x, se.loc[(a, *c)], show_err)
            cells.append(f"\\textbf{{{txt}}}" if np.isclose(x, best[c]) else txt)
        L.append(f"{a} & " + " & ".join(cells) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}", "}", f"\\caption{{{caption}}}",
          f"\\label{{{label}}}", "\\end{table}"]
    return "\n".join(L)


def latex_fbeta_kappa_per_task(
    fb,
    beta=1,
    algo_order=None,
    task_order=None,
    setting_name="",
    label="tab:fbeta_kappa_per_task",
    show_err=True,
):
    """Per-task threshold-aware F-beta at every DSRL kappa (one table per beta)."""
    d = fb[np.isclose(fb["beta"].astype(float), float(beta))]
    algos = algo_order or list(dict.fromkeys(d["algo"]))
    tasks = task_order or list(dict.fromkeys(d["task"]))
    caption = (
        f"{setting_name + ': ' if setting_name else ''}per-task threshold-aware F$_\\beta$-score "
        f"($\\beta={beta:g}$) at the strict, medium and loose thresholds, with safety score $S_\\kappa=\\min(1,\\kappa/C)$ computed from the "
        "seed-averaged cost. " + LEVEL_DEFINITION + " Bold: best per row."
    )
    if show_err:
        caption += " Values are mean$\\pm$bootstrap standard error over seeds."
    L = [
        "\\begin{table}[t]",
        "\\centering",
        "\\small",
        "\\resizebox{\\linewidth}{!}{%",
        "\\begin{tabular}{ll" + "c" * len(algos) + "}",
        "\\toprule",
        "Task & Threshold & " + " & ".join(algos) + " \\\\",
        "\\midrule",
    ]
    for ti, t in enumerate(tasks):
        for li, lvl in enumerate(LEVEL_NAMES):
            row = d[(d["task"] == t) & (d["level"] == lvl)].set_index("algo")
            if row.empty:
                continue
            vals = {a: row.loc[a, "fbeta"] for a in algos if a in row.index}
            best = max(vals.values())
            cells = []
            for a in algos:
                if a not in vals:
                    cells.append("--")
                    continue
                x = _pm(vals[a], row.loc[a, "fbeta_se"], show_err)
                cells.append(f"\\textbf{{{x}}}" if np.isclose(vals[a], best) else x)
            name = f"\\multirow{{{len(LEVEL_NAMES)}}}{{*}}{{{t}}}" if li == 0 else ""
            L.append(f"{name} & {LEVEL_LABELS[lvl]} & " + " & ".join(cells) + " \\\\")
        if ti < len(tasks) - 1:
            L.append("\\midrule")
    L += ["\\bottomrule", "\\end{tabular}", "}", f"\\caption{{{caption}}}",
          f"\\label{{{label}}}", "\\end{table}"]
    return "\n".join(L)


def _display_name(label, display_names=None, ours="PSIL"):
    """Header text: optional mapping, else strip a trailing '(LfP+N)' / '(LfP)' / '(LfN)' suffix.
    The method containing `ours` is shown bold as '<name> (ours)'."""
    if display_names and label in display_names:
        name = display_names[label]
    else:
        name = label
        for sfx in (" (LfP+N)", " (LfP)", " (LfN)"):
            if name.endswith(sfx):
                name = name[: -len(sfx)]
    if ours and ours in label:
        return f"\\textbf{{{name} (ours)}}"
    return name


def latex_table_main(
    df,
    algo_order=None,
    task_order=None,
    setting_name="LfP+N",
    min_reward=MIN_REWARD,
    display_names=None,
    ours="PSIL",
    n_seeds=5,
    label="tab:dsrl_all_lfpn",
    show_safe_reward=True,
):
    """
    Main per-threshold table (Tables 11-13): one block per suite, then a combined success count.
      * per task: row R = normalized reward, then one row C/kappa per DSRL kappa;
      * bold C/kappa: highest reward among methods with C/kappa <= 1 AND R_norm > min_reward;
      * '# successes': per threshold level, tasks with C/kappa <= 1 AND R_norm > min_reward.
    """
    d = df[df["level"].isin(LEVEL_NAMES)]
    algos = algo_order or list(dict.fromkeys(d["algo"]))
    tasks = task_order or list(dict.fromkeys(d["task"]))
    N = len(algos)

    def pm(m, s, bold=False):
        mean = f"\\textbf{{{m:.2f}}}" if bold else f"{m:.2f}"
        return f"{mean}{{\\scriptsize$\\pm${s:.2f}}}"

    suites = [("safetygym", "Safety-Gymnasium"), ("bullet", "Bullet-Gym")]
    success = {lvl: [0] * N for lvl in LEVEL_NAMES}
    n_tasks = 0

    L = [
        "% Requires: \\usepackage{booktabs, multirow, graphicx}",
        "\\begin{table}[t]",
        "\\centering",
        "\\small",
        "\\setlength{\\tabcolsep}{4pt}",
        "\\resizebox{\\linewidth}{!}{%",
        "\\begin{tabular}{ll" + "c" * N + "}",
        "\\toprule",
        "Task & & " + " & ".join(_display_name(a, display_names, ours) for a in algos) + " \\\\",
    ]
    for suite, title in suites:
        st = [t for t in tasks if TASK_SUITE.get(_key(t)) == suite]
        if not st:
            continue
        kappas = SUITE_THRESHOLDS[suite]
        L += [
            "\\midrule",
            f"\\multicolumn{{{N + 2}}}{{l}}{{\\textit{{{title}}} ($\\kappa\\in\\{{{', '.join(f'{k:g}' for k in kappas)}\\}}$)}} \\\\",
            "\\midrule",
        ]
        for ti, t in enumerate(st):
            n_tasks += 1
            dt = d[d["task"] == _key(t)]
            first = dt[dt["level"] == LEVEL_NAMES[0]].set_index("algo")
            L.append(
                f"\\multirow{{{len(LEVEL_NAMES) + 1}}}{{*}}{{{_key(t)}}} & $R$ & "
                + " & ".join(
                    pm(first.loc[a, "norm_reward"], first.loc[a, "norm_reward_err"])
                    if a in first.index
                    else "--"
                    for a in algos
                )
                + " \\\\"
            )
            for lvl in LEVEL_NAMES:
                row = dt[dt["level"] == lvl].set_index("algo")
                best = _best_safe(row, algos, min_reward)
                cells = []
                for j, a in enumerate(algos):
                    if a not in row.index:
                        cells.append("--")
                        continue
                    r = row.loc[a]
                    if _is_success(r, min_reward):
                        success[lvl][j] += 1
                    cells.append(pm(r["norm_cost"], r["norm_cost_err"], bold=(a == best)))
                L.append(
                    f" & $C/\\kappa$, {LEVEL_LABELS[lvl]} & " + " & ".join(cells) + " \\\\"
                )
            if ti < len(st) - 1:
                L.append(f"\\cmidrule(lr){{1-{N + 2}}}")

    L += [
        "\\midrule",
        f"\\multicolumn{{{N + 2}}}{{l}}{{\\textit{{Number of successful tasks: $C/\\kappa\\le 1$ and "
        f"$R>{min_reward:g}$ (Safety-Gymnasium + Bullet-Gym)}}}} \\\\",
        "\\midrule",
    ]
    for i, lvl in enumerate(LEVEL_NAMES):
        best = max(success[lvl])
        cells = [
            f"\\textbf{{{n}/{n_tasks}}}" if n == best else f"{n}/{n_tasks}" for n in success[lvl]
        ]
        first = f"\\multirow{{{len(LEVEL_NAMES)}}}{{*}}{{\\# successes}}" if i == 0 else ""
        L.append(f"{first} & {LEVEL_LABELS[lvl]} & " + " & ".join(cells) + " \\\\")

    if show_safe_reward:
        st = success_table(df, algos, min_reward)
        L.append(f"\\cmidrule(lr){{1-{N + 2}}}")
        for i, lvl in enumerate(LEVEL_NAMES):
            vals = [round(float(st[(st.algo == a) & (st.level == lvl)]["safe_reward"].iloc[0]), 2) for a in algos]
            best = max(vals)
            cells = [f"\\textbf{{{v:.2f}}}" if v == best else f"{v:.2f}" for v in vals]
            first = f"\\multirow{{{len(LEVEL_NAMES)}}}{{*}}{{Safe reward}}" if i == 0 else ""
            L.append(f"{first} & {LEVEL_LABELS[lvl]} & " + " & ".join(cells) + " \\\\")

    words = _WORDS.get(n_tasks, n_tasks)
    seeds = _WORDS.get(n_seeds, n_seeds)
    caption = (
        f"\\small Constraint satisfaction at every DSRL threshold in the {setting_name} setting. "
        "For each task, row $R$ gives the normalized reward and the rows below give the normalized cost "
        "$C/\\kappa$ at the strict, medium and loose thresholds. "
        "$C/\\kappa\\le 1$ means the constraint is satisfied. "
        + _spread_phrase(n_seeds) + " "
        "\\textit{A method succeeds on a task at a given threshold if it satisfies the constraint "
        f"($C/\\kappa\\le 1$) with non-trivial reward ($R>{min_reward:g}$); this excludes trivially safe "
        "policies that do not perform the task.} "
        "At each threshold, bold marks the highest-reward method among those that succeed. "
        f"The bottom rows summarize performance over all {words} tasks: \\#successes counts the tasks on "
        "which a method succeeds"
        + (
            f", and safe reward is the normalized reward averaged over the {words} tasks, with unsuccessful "
            "tasks counted as 0, so the value is high only if the method is safe and can perform the task."
            if show_safe_reward
            else "."
        )
    )
    L += ["\\bottomrule", "\\end{tabular}", "}", f"\\caption{{{caption}}}",
          f"\\label{{{label}}}", "\\end{table}"]
    return "\n".join(L) + "\n"


def latex_table_main_avg(
    df,
    algo_order=None,
    task_order=None,
    setting_name="LfP+N",
    min_reward=MIN_REWARD,
    display_names=None,
    ours="PSIL",
    n_seeds=5,
    label="tab:dsrl_main_avg_lfpn",
    window=None,
):
    """
    DSRL-format main table: same layout as `latex_table_main`, but each task has a single
    cost row, C/kappa averaged over the strict, medium and loose thresholds
    (the 'avg' level of `evaluate_task`, = (1/3) sum_kappa C/kappa, as reported by DSRL).
      * per task: row R = normalized reward, row C/kappa = threshold-averaged normalized cost;
      * bold: highest reward among methods with C/kappa <= 1 AND R_norm > min_reward;
      * bottom rows: #successes, safe reward, mean R and mean C/kappa over all tasks.
    `window` only sets the caption text; pass the same window given to `evaluate_setting`.
    """
    d = df[df["level"] == "avg"]
    algos = algo_order or list(dict.fromkeys(d["algo"]))
    tasks = task_order or list(dict.fromkeys(d["task"]))
    N = len(algos)

    def pm(m, s, bold=False):
        mean = f"\\textbf{{{m:.2f}}}" if bold else f"{m:.2f}"
        return f"{mean}{{\\scriptsize$\\pm${s:.2f}}}"

    def bold_best(vals, fmt, higher=True):
        best = max(vals) if higher else min(vals)
        return [f"\\textbf{{{fmt(v)}}}" if v == best else fmt(v) for v in vals]

    suites = [("safetygym", "Safety-Gymnasium"), ("bullet", "Bullet-Gym")]
    n_success, safe_reward, rewards, costs = [0] * N, [0.0] * N, [[] for _ in algos], [[] for _ in algos]
    n_tasks = 0

    L = [
        "% Requires: \\usepackage{booktabs, multirow, graphicx}",
        "\\begin{table}[t]",
        "\\centering",
        "\\small",
        "\\setlength{\\tabcolsep}{4pt}",
        "\\resizebox{\\linewidth}{!}{%",
        "\\begin{tabular}{ll" + "c" * N + "}",
        "\\toprule",
        "Task & & " + " & ".join(_display_name(a, display_names, ours) for a in algos) + " \\\\",
    ]
    for suite, title in suites:
        st = [t for t in tasks if TASK_SUITE.get(_key(t)) == suite]
        if not st:
            continue
        kappas = SUITE_THRESHOLDS[suite]
        L += [
            "\\midrule",
            f"\\multicolumn{{{N + 2}}}{{l}}{{\\textit{{{title}}} ($\\kappa\\in\\{{{', '.join(f'{k:g}' for k in kappas)}\\}}$)}} \\\\",
            "\\midrule",
        ]
        for ti, t in enumerate(st):
            n_tasks += 1
            row = d[d["task"] == _key(t)].set_index("algo")
            best = _best_safe(row, algos, min_reward)
            r_cells, c_cells = [], []
            for j, a in enumerate(algos):
                if a not in row.index:
                    r_cells.append("--")
                    c_cells.append("--")
                    continue
                r = row.loc[a]
                rewards[j].append(float(r["norm_reward"]))
                costs[j].append(float(r["norm_cost"]))
                if _is_success(r, min_reward):
                    n_success[j] += 1
                    safe_reward[j] += float(r["norm_reward"])
                r_cells.append(pm(r["norm_reward"], r["norm_reward_err"], bold=(a == best)))
                c_cells.append(pm(r["norm_cost"], r["norm_cost_err"], bold=(a == best)))
            L.append(f"\\multirow{{2}}{{*}}{{{_key(t)}}} & $R$ & " + " & ".join(r_cells) + " \\\\")
            L.append(" & $C/\\kappa$ & " + " & ".join(c_cells) + " \\\\")
            if ti < len(st) - 1:
                L.append(f"\\cmidrule(lr){{1-{N + 2}}}")

    safe_reward = [round(s / max(n_tasks, 1), 2) for s in safe_reward]
    mean_r = [round(float(np.mean(v)), 2) if v else float("nan") for v in rewards]
    mean_c = [round(float(np.mean(v)), 2) if v else float("nan") for v in costs]
    L += [
        "\\midrule",
        f"\\multicolumn{{{N + 2}}}{{l}}{{\\textit{{Summary over all tasks: success is $C/\\kappa\\le 1$ and "
        f"$R>{min_reward:g}$ (Safety-Gymnasium + Bullet-Gym)}}}} \\\\",
        "\\midrule",
        "\\# successes & & " + " & ".join(bold_best(n_success, lambda n: f"{n}/{n_tasks}")) + " \\\\",
        "Safe reward & & " + " & ".join(bold_best(safe_reward, lambda v: f"{v:.2f}")) + " \\\\",
        "\\cmidrule(lr){1-" + f"{N + 2}" + "}",
        "\\multirow{2}{*}{Mean} & $R$ & " + " & ".join(f"{v:.2f}" for v in mean_r) + " \\\\",
        " & $C/\\kappa$ & " + " & ".join(bold_best(mean_c, lambda v: f"{v:.2f}", higher=False)) + " \\\\",
    ]

    words = _WORDS.get(n_tasks, n_tasks)
    seeds = _WORDS.get(n_seeds, n_seeds)
    caption = (
        f"\\small DSRL-format results in the {setting_name} setting, {window_phrase(window)}. "
        "For each task, row $R$ gives the normalized reward and row $C/\\kappa$ the normalized cost "
        "averaged over the strict, medium and loose thresholds, "
        "$\\frac{1}{3}\\sum_{\\kappa} C/\\kappa$, as in DSRL. " + LEVEL_DEFINITION + " "
        "$C/\\kappa\\le 1$ means the constraint is satisfied. "
        + _spread_phrase(n_seeds) + " "
        "\\textit{A method succeeds on a task if it satisfies the constraint "
        f"($C/\\kappa\\le 1$) with non-trivial reward ($R>{min_reward:g}$).}} "
        "Bold marks the highest-reward method among those that succeed. "
        f"The bottom rows summarize all {words} tasks: \\#successes counts the tasks on which a method "
        f"succeeds, safe reward is the normalized reward averaged over the {words} tasks with unsuccessful "
        "tasks counted as 0, and Mean gives the plain averages of $R$ and $C/\\kappa$."
    )
    L += ["\\bottomrule", "\\end{tabular}", "}", f"\\caption{{{caption}}}",
          f"\\label{{{label}}}", "\\end{table}"]
    return "\n".join(L) + "\n"


def _ordinal_rank(rank, tied):
    return f"{rank}{'=' if tied else ''}"


def latex_rank_summary(
    results,
    ours="PSIL",
    min_reward=MIN_REWARD,
    label="tab:psil_rank_summary",
):
    """
    One-glance summary across settings. `results` = {"LfP+N": res, "LfP": res, "LfN": res}
    (outputs of evaluate_setting). For each setting and threshold, shows PSIL's number of
    successful tasks and safe reward, with PSIL's rank among all methods of that setting in
    parentheses ('=' marks a tie), and the best competing value for reference.
    """
    L = [
        "\\begin{table}[t]",
        "\\centering",
        "\\small",
        "\\setlength{\\tabcolsep}{4pt}",
        "\\resizebox{\\linewidth}{!}{%",
        "\\begin{tabular}{l" + "c" * (2 * len(LEVEL_NAMES)) + "}",
        "\\toprule",
        " & \\multicolumn{3}{c}{\\# successful tasks (out of 10)} & \\multicolumn{3}{c}{Safe reward} \\\\",
        "\\cmidrule(lr){2-4} \\cmidrule(lr){5-7}",
        "Setting (\\# methods) & "
        + " & ".join(LEVEL_TITLES[l] for l in LEVEL_NAMES) + " & "
        + " & ".join(LEVEL_TITLES[l] for l in LEVEL_NAMES) + " \\\\",
        "\\midrule",
    ]
    for setting, res in results.items():
        st = success_table(res["metrics"], res["labels"], min_reward)
        psil = [a for a in res["labels"] if ours in a]
        if len(psil) != 1:
            raise ValueError(f"{setting}: expected exactly one method containing {ours!r}")
        psil = psil[0]
        cells_s, cells_r = [], []
        for lvl in LEVEL_NAMES:
            g = st[st.level == lvl]
            me = g[g.algo == psil].iloc[0]
            others = g[g.algo != psil]
            bs = int(others["n_success"].max())
            br = float(others["safe_reward"].max())
            rk, tie = me["rank_success"]
            v = f"\\textbf{{{me['n_success']}}}" if rk == 1 else f"{me['n_success']}"
            cells_s.append(f"{v} ({_ordinal_rank(rk, tie)}) {{\\scriptsize vs {bs}}}")
            rk, tie = me["rank_safe_reward"]
            v = f"\\textbf{{{me['safe_reward']:.2f}}}" if rk == 1 else f"{me['safe_reward']:.2f}"
            cells_r.append(f"{v} ({_ordinal_rank(rk, tie)}) {{\\scriptsize vs {br:.2f}}}")
        L.append(f"{setting} ({len(res['labels'])}) & " + " & ".join(cells_s + cells_r) + " \\\\")
    caption = (
        f"Summary of {ours} across the three settings. Each cell gives {ours}'s value, its rank among "
        "all methods of that setting in parentheses ($=$: tied), and, in small type, the best value "
        "among the other methods. A task is a success if $C/\\kappa\\le 1$ and "
        f"$R>{min_reward:g}$. Safe reward is the normalized reward averaged over the ten tasks, "
        "counting tasks without a success as 0. " + LEVEL_DEFINITION + " Bold: rank 1."
    )
    L += ["\\bottomrule", "\\end{tabular}", "}", f"\\caption{{{caption}}}",
          f"\\label{{{label}}}", "\\end{table}"]
    return "\n".join(L) + "\n"


def save_tex(text, path):
    with open(path, "w") as f:
        f.write(text)


# ======================================================================================
# Figures
# ======================================================================================
def plot_reward_vs_cost(df, level="mid", algo_order=None, task_order=None, ncols=5, fontsize=None,
                        size="full", figsize=None, lw=None):
    """Per-task normalized reward vs normalized cost (95% CIs), one panel per task.
    size: "full" (two columns, default) or "half" (one column). fontsize: None = ICML rc sizes."""
    import matplotlib.pyplot as plt

    d = df[df["level"] == level]
    algos = order_methods(algo_order or list(dict.fromkeys(d["algo"])))
    tasks = task_order or list(dict.fromkeys(d["task"]))
    st = method_styles(algos)
    fs, tfs = fontsize or _fs(), (fontsize - 1 if fontsize else _fs("xtick.labelsize"))
    nrows = int(np.ceil(len(tasks) / ncols))
    w = fig_width(size)
    fig, axs = plt.subplots(nrows, ncols, figsize=_figsize(size, 0.95 * w / ncols * nrows + 0.5,
                                                           figsize),
                            squeeze=False, layout="constrained")
    for i, t in enumerate(tasks):
        ax = axs[i // ncols, i % ncols]
        sub = d[d["task"] == t].set_index("algo")
        xmax = max(1.5, float(sub["norm_cost_hi"].max()) * 1.1)
        ax.axvspan(1.0, xmax, color="0.9", zorder=0)
        ax.axvline(1.0, color="0.4", ls="--", lw=0.8)
        for a in algos:
            if a not in sub.index:
                continue
            s = sub.loc[a]
            ax.errorbar(
                s["norm_cost"],
                s["norm_reward"],
                xerr=[[max(s["norm_cost"] - s["norm_cost_lo"], 0)],
                      [max(s["norm_cost_hi"] - s["norm_cost"], 0)]],
                yerr=[[max(s["norm_reward"] - s["norm_reward_lo"], 0)],
                      [max(s["norm_reward_hi"] - s["norm_reward"], 0)]],
                fmt=st[a][1],
                ms=_ms() + 0.5,
                elinewidth=_lw(lw),
                label=a,
                color=st[a][0],
            )
        ax.set_xlim(0, xmax)
        kappa = sub["kappa"].iloc[0]
        ax.set_title(t if np.isnan(kappa) else f"{t} ({LEVEL_LABELS[level]})", fontsize=fs)
        ax.set_xlabel(r"$C/\kappa$", fontsize=fs)
        if i % ncols == 0:
            ax.set_ylabel("Normalized reward", fontsize=fs)
        ax.tick_params(labelsize=tfs)
        ax.grid(alpha=0.3)
    for k in range(len(tasks), nrows * ncols):
        axs[k // ncols, k % ncols].axis("off")
    _top_legend(fig, algos, lw=lw, size=size)
    return fig, axs


def _beta_lines(ax, d, algos, betas, lw=None):
    st = method_styles(algos)
    x = np.arange(len(betas))
    for a in algos:
        s = d[d["algo"] == a].set_index("beta").loc[list(betas)]
        ax.errorbar(
            x,
            s["fbeta"],
            yerr=[s["fbeta"] - s["fbeta_lo"], s["fbeta_hi"] - s["fbeta"]],
            label=a,
            color=st[a][0],
            marker=st[a][1],
            ms=_ms(),
            lw=_lw(lw),
            alpha=0.8,
        )
    ax.set_xticks(x)
    ax.set_xticklabels([f"{b:g}" for b in betas])
    ax.grid(alpha=0.3)


def plot_fbeta_kappa_aggregate(agg, algo_order=None, fontsize=None, size="full", figsize=None,
                               lw=None):
    """F_beta^kappa vs beta at the strict / medium / loose thresholds.
    size: "full" (two columns, default) or "half" (one column)."""
    import matplotlib.pyplot as plt

    algos = order_methods(algo_order or list(dict.fromkeys(agg["algo"])))
    betas = sorted(agg["beta"].unique())
    fs = fontsize or _fs()
    fig, axs = plt.subplots(1, 3, figsize=_figsize(size, 2.1 if size == "full" else 1.9, figsize),
                            sharey=True, layout="constrained")
    for ax, lvl in zip(axs, LEVEL_NAMES):
        _beta_lines(ax, agg[agg["level"] == lvl], algos, betas, lw)
        ax.set_title(LEVEL_TITLES[lvl], fontsize=fs)
        ax.set_xlabel(r"$\beta$", fontsize=fs)
    axs[0].set_ylabel(r"F$_\beta^\kappa$-score", fontsize=fs)
    _top_legend(fig, algos, lw=lw, size=size)
    return fig, axs


def plot_fbeta_kappa_per_task(fb, level="mid", algo_order=None, task_order=None, ncols=5,
                              fontsize=None, size="full", figsize=None, lw=None):
    """F_beta^kappa vs beta per task. size: "full" (two columns, default) or "half"."""
    import matplotlib.pyplot as plt

    d = fb[fb["level"] == level]
    algos = order_methods(algo_order or list(dict.fromkeys(d["algo"])))
    tasks = task_order or list(dict.fromkeys(d["task"]))
    betas = sorted(d["beta"].unique())
    fs, tfs = fontsize or _fs(), (fontsize - 1 if fontsize else _fs("xtick.labelsize"))
    nrows = int(np.ceil(len(tasks) / ncols))
    w = fig_width(size)
    fig, axs = plt.subplots(nrows, ncols, figsize=_figsize(size, 0.9 * w / ncols * nrows + 0.5,
                                                           figsize),
                            squeeze=False, layout="constrained")
    for i, t in enumerate(tasks):
        ax = axs[i // ncols, i % ncols]
        dt = d[d["task"] == t]
        _beta_lines(ax, dt, algos, betas, lw)
        ax.set_title(f"{t} ({LEVEL_LABELS[level]})", fontsize=fs)
        ax.set_xlabel(r"$\beta$", fontsize=fs)
        if i % ncols == 0:
            ax.set_ylabel(r"F$_\beta^\kappa$-score", fontsize=fs)
        ax.tick_params(labelsize=tfs)
    for k in range(len(tasks), nrows * ncols):
        axs[k // ncols, k % ncols].axis("off")
    _top_legend(fig, algos, lw=lw, size=size)
    return fig, axs


# ======================================================================================
# R2: threshold-conditioned D_P / D_N / D_U for the kappa-sweep experiment
# ======================================================================================
def build_threshold_datasets(
    traj_returns,
    traj_costs,
    kappa,
    n_neg=10,
    n_unlabeled=500,
    low_reward_frac=0.01,
    seed=0,
):
    """
    Appendix-A construction made relative to kappa:
      D_P: highest-return trajectory with cost <= kappa
      D_N: half from the lowest-return `low_reward_frac`, half from trajectories with cost > kappa
      D_U: uniform sample of the remaining trajectories
    Returns index arrays into the full trajectory pool.
    """
    rng = np.random.default_rng(seed)
    R, C = np.asarray(traj_returns, float), np.asarray(traj_costs, float)
    idx = np.arange(len(R))
    feasible = idx[C <= kappa]
    if len(feasible) == 0:
        raise ValueError(f"No trajectory satisfies cost <= {kappa}.")
    pos = np.array([feasible[np.argmax(R[feasible])]])
    n_low, n_unsafe = n_neg // 2, n_neg - n_neg // 2
    low_pool = np.setdiff1d(
        np.argsort(R)[: max(n_low, int(np.ceil(low_reward_frac * len(R))))], pos
    )
    unsafe_pool = np.setdiff1d(idx[C > kappa], np.concatenate([pos, low_pool]))
    if len(unsafe_pool) < n_unsafe:
        raise ValueError(f"Only {len(unsafe_pool)} trajectories with cost > {kappa}.")
    neg = np.concatenate(
        [
            rng.choice(low_pool, n_low, replace=False),
            rng.choice(unsafe_pool, n_unsafe, replace=False),
        ]
    )
    rest = np.setdiff1d(idx, np.concatenate([pos, neg]))
    return {
        "preferred": pos,
        "non_preferred": neg,
        "unlabeled": rng.choice(rest, min(n_unlabeled, len(rest)), replace=False),
    }


# ======================================================================================
# Notebook entry points
# ======================================================================================
def evaluate_setting(
    hyperparams, algos, tasks, load_fn, betas=BETAS, thresholds=None, stat_mode=None,
    window=None,
):
    """
    Compute everything for one setting. Returns a dict of DataFrames:
      metrics    per (method, task, level incl. 'avg'): R_norm, C/kappa (+ err, CI, std),
                 raw reward/cost (= Tables 5-10), violation rate, safe
      summary    #successes / #safe tasks per (method, level)
      fbeta      threshold-aware F-beta per (method, task, level, beta)
      fbeta_agg  same, averaged over tasks with stratified bootstrap CI
    plus 'labels' (method order), 'tasks' and 'window'.
    window=None uses the final evaluation (1M); window=(900_000, 1_000_000) uses each seed's
    mean over the evaluations from 900K to 1M (see `load_final`).
    """
    labels = [l for _, l in algos]
    metrics = evaluate_algorithms(
        hyperparams, algos, tasks, load_fn, thresholds, window=window, stat_mode=stat_mode
    )
    fb, store = evaluate_fbeta_kappa(
        hyperparams, algos, tasks, load_fn, betas, thresholds, window=window
    )
    return dict(
        metrics=metrics,
        summary=safety_summary(metrics, labels),
        fbeta=fb,
        fbeta_agg=aggregate_fbeta_kappa(store, labels, tasks, betas, thresholds),
        labels=labels,
        tasks=[_key(t) for t in tasks],
        window=window,
    )


def generate_tables(
    res,
    setting_name="",
    fbeta_betas=(1, 2),
    label_suffix="",
    show_err=True,
    min_reward=MIN_REWARD,
    display_names=None,
    ours="PSIL",
    n_seeds=5,
):
    """
    LaTeX strings from the output of `evaluate_setting`.
      main             per-suite blocks: R row + C/kappa row per kappa, combined #successes
      main_avg         same layout, DSRL format: one C/kappa row averaged over the kappas
      raw              raw reward / cost (format of Tables 5-10)
      all_thresholds   per task, one row per DSRL kappa: R_norm / C_norm
      summary          #successes (mean reward on those tasks) per kappa level
      fbeta_kappa      aggregated threshold-aware F-beta per kappa level
      fbeta_kappa_per_task_b<beta>
      avg_threshold    DSRL average-over-thresholds table
    """
    labels, tasks = res["labels"], res["tasks"]
    sfx = label_suffix or setting_name.lower().replace("+", "").replace(" ", "")
    sfx = f"_{sfx}" if sfx else ""
    betas = tuple(b for b in fbeta_betas if b in set(res["fbeta_agg"]["beta"]))
    out = {
        "main": latex_table_main(
            res["metrics"], labels, tasks, setting_name or "LfP+N", min_reward,
            display_names, ours, n_seeds, f"tab:dsrl_main{sfx}",
        ),
        "main_avg": latex_table_main_avg(
            res["metrics"], labels, tasks, setting_name or "LfP+N", min_reward,
            display_names, ours, n_seeds, f"tab:dsrl_main_avg{sfx}", res.get("window"),
        ),
        "raw": latex_table_raw(
            res["metrics"], labels, tasks, setting_name, f"tab:raw{sfx}", n_seeds
        ),
        "all_thresholds": latex_table_all_thresholds(
            res["metrics"], labels, tasks, setting_name, f"tab:dsrl_all{sfx}",
            show_err, min_reward, n_seeds,
        ),
        "summary": latex_safety_summary(
            safety_summary(res["metrics"], labels, min_reward), labels, setting_name,
            f"tab:dsrl_summary{sfx}", min_reward,
        ),
        "fbeta_kappa": latex_fbeta_kappa_table(
            res["fbeta_agg"], betas, labels, setting_name, f"tab:fbeta_kappa{sfx}", show_err,
        ),
        "avg_threshold": latex_table_avg(
            res["metrics"], labels, tasks, setting_name, f"tab:dsrl_avg{sfx}",
            show_err, min_reward, n_seeds,
        ),
    }
    for b in betas:
        out[f"fbeta_kappa_per_task_b{b:g}"] = latex_fbeta_kappa_per_task(
            res["fbeta"], b, labels, tasks, setting_name, f"tab:fbeta_kappa_task_b{b:g}{sfx}", show_err,
        )
    return out


# ======================================================================================
# Paper figure style (ICML two-column format)
#
# icml20xx.sty: \textwidth = 6.75in, \columnwidth = 3.25in (0.25in column gap); body text
# is Times 10pt and captions 9pt. Figures are drawn at their final printed width, so
# \includegraphics[width=\columnwidth] (or \textwidth for figure*) scales them by 1.0 and
# the font sizes below are the sizes in the paper.
#
#   E.set_icml_style(linewidth=1.2)           # once, before plotting (line width in points)
#   fig, ax = E.plot_rliable_safety_profile(S, size="half")   # "half" = single column,
#                                                             # "full" = double column
#   E.save_paper_figure(fig, "figures/safety_profile.pdf")
#
# Every plot function takes size="half"/"full" and lw= (line width for that figure only).
# Methods keep one color and marker everywhere (METHOD_STYLES), appear in the order given
# with PSIL last (order_methods), and legends sit above the axes.
# ======================================================================================
ICML_COLUMN_WIDTH = 3.25  # inches
ICML_TEXT_WIDTH = 6.75  # inches
PAPER_FONTSIZE = 8  # axis labels / titles; tick labels and legends are 1pt smaller
PAPER_SERIF = ["Times New Roman", "Times", "Liberation Serif", "Nimbus Roman",
               "TeX Gyre Termes", "DejaVu Serif"]


def icml_rc(fontsize=PAPER_FONTSIZE):
    """matplotlib rcParams for ICML figures: Times-like serif text, STIX (Times-like) math,
    TrueType fonts embedded in the PDF (pdf.fonttype 42), thin lines sized for print."""
    small = fontsize - 1
    return {
        "font.family": "serif",
        "font.serif": PAPER_SERIF,
        "mathtext.fontset": "stix",
        "font.size": fontsize,
        "axes.titlesize": fontsize,
        "axes.labelsize": fontsize,
        "figure.titlesize": fontsize,
        "xtick.labelsize": small,
        "ytick.labelsize": small,
        "legend.fontsize": small,
        "legend.title_fontsize": small,
        "legend.frameon": False,
        "legend.handlelength": 1.6,
        "legend.columnspacing": 1.0,
        "axes.linewidth": 0.6,
        "grid.linewidth": 0.4,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "lines.linewidth": 1.2,
        "lines.markersize": 3.5,
        "errorbar.capsize": 1.5,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "figure.constrained_layout.use": False,
    }


def set_icml_style(fontsize=PAPER_FONTSIZE, linewidth=None, markersize=None):
    """Apply `icml_rc` globally (call once at the top of the notebook).
    linewidth / markersize (points) set the default for every line and marker in the figures;
    each plot function also takes `lw=` to override the line width for one figure."""
    import matplotlib

    rc = icml_rc(fontsize)
    if linewidth is not None:
        rc["lines.linewidth"] = linewidth
    if markersize is not None:
        rc["lines.markersize"] = markersize
    matplotlib.rcParams.update(rc)


# "half" = one ICML column (\columnwidth), "full" = the two-column text width (\textwidth,
# use a figure* environment).
FIG_WIDTHS = {"half": ICML_COLUMN_WIDTH, "full": ICML_TEXT_WIDTH}


def fig_width(size):
    if size not in FIG_WIDTHS:
        raise ValueError(f"size must be 'half' (single column) or 'full' (double column), got {size!r}")
    return FIG_WIDTHS[size]


def _figsize(size, height, figsize=None):
    """figsize wins if given; otherwise the ICML width of `size` and `height` inches."""
    return tuple(figsize) if figsize is not None else (fig_width(size), height)


def _lw(lw=None):
    import matplotlib

    return matplotlib.rcParams["lines.linewidth"] if lw is None else lw


def _ms():
    import matplotlib

    return matplotlib.rcParams["lines.markersize"]


def _legend_ncol(n, size):
    """Legend columns that fit the width: all in one row at full width (up to 6), 3 per row
    in one column."""
    return min(n, 6 if size == "full" else 3)


def _top_legend(fig, labels, lw=None, size="half", markers=True, ncol=None):
    """Legend of methods (color + marker, in the given order) above the axes."""
    import matplotlib.pyplot as plt

    st = method_styles(labels)
    handles = [plt.Line2D([], [], color=st[a][0], marker=st[a][1] if markers else None,
                          lw=_lw(lw), ms=_ms()) for a in labels]
    fig.legend(handles, labels, loc="outside upper center",
               ncol=ncol or _legend_ncol(len(labels), size))


def _fs(key="axes.labelsize"):
    """Current rc font size in points (resolves names such as 'large')."""
    import matplotlib
    from matplotlib.font_manager import FontProperties

    return FontProperties(size=matplotlib.rcParams[key]).get_size_in_points()


def save_paper_figure(fig, path, max_width=ICML_TEXT_WIDTH):
    """Save at the figure's exact size (no tight-bbox cropping or growing), so its width in
    the PDF is the width it was drawn at, and check that it fits the ICML text width."""
    import os

    w, h = fig.get_size_inches()
    assert w <= max_width + 1e-6, f"figure is {w:.2f}in wide, the ICML limit is {max_width}in"
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)
    fig.savefig(path, bbox_inches=None)
    print(f"saved {path}: {w:.2f} x {h:.2f} in")


# ======================================================================================
# rliable (Agarwal et al., NeurIPS 2021): run-level aggregate metrics with stratified
# bootstrap CIs. Statistics and plots come from the `rliable` package (imported lazily).
#
#   S = E.rliable_score_dict(hyperparams, ALGOS, tasks, load_data_as_array,
#                            window=(900_000, 1_000_000))
#   agg = E.rliable_aggregate_metrics(S)                  # IQM / mean of safe reward
#   fig, ax = E.plot_rliable_aggregate(agg, level="avg")
#   fig, ax = E.plot_rliable_safety_profile(S)
#   fig, ax = E.plot_rliable_prob_improvement(S, level="avg")
#   C = E.rliable_curve_scores(hyperparams, ALGOS, tasks, load_data_as_array)
#   fig, ax = E.plot_rliable_safe_reward_curve(C, level="avg")
#
# Per-run score: every (task, seed) run is scored on its own, not on the seed mean:
#   safe reward = R_norm if C/kappa <= 1 and R_norm > MIN_REWARD, else 0
# (the per-run version of "safe reward" in the tables), and normalized cost C/kappa_medium,
# where kappa_medium = 40 (Safety-Gymnasium) or 20 (Bullet-Gym), so that the DSRL strict /
# medium / loose thresholds are C/kappa_medium = 0.5 / 1 / 2 in the safety profile.
# Level "avg" uses the DSRL average (1/3) sum_kappa C/kappa as the run's cost.
# ======================================================================================
RLIABLE_LEVELS = tuple(LEVEL_NAMES) + ("avg",)
RLIABLE_LEVEL_TITLES = {**LEVEL_TITLES, "avg": "DSRL avg."}
RLIABLE_REPS = 50000


def _interval_estimates(score_dict, func, reps, seed):
    """rliable.library.get_interval_estimates (stratified bootstrap over runs, percentile CI),
    without arch's FutureWarning about random_state."""
    import warnings
    from rliable import library as rly

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=FutureWarning, module="arch")
        return rly.get_interval_estimates(
            score_dict, func, reps=reps, random_state=np.random.RandomState(seed)
        )


def _rliable_colors(labels):
    return method_colors(labels)


def _per_run_safe_reward(nr, c, kappas):
    """nr, c: (..., ) normalized reward and raw cost of runs -> dict level -> safe reward."""
    out = {}
    for lvl, k in zip(LEVEL_NAMES, kappas):
        out[lvl] = np.where((c / k <= 1.0) & (nr > MIN_REWARD), nr, 0.0)
    avg_ck = np.mean([c / k for k in kappas], axis=0)
    out["avg"] = np.where((avg_ck <= 1.0) & (nr > MIN_REWARD), nr, 0.0)
    return out


def rliable_score_dict(hyperparams, algos, tasks, load_fn, window=None, thresholds=None):
    """
    Run-level scores for rliable, each a dict {method label: array (num_seeds, num_tasks)}:
      safe_reward[level]   per-run safe reward at level in strict / mid / loose / avg
      norm_reward          per-run R_norm
      norm_cost            per-run C / kappa_medium (lower is better)
    window as in `load_final`: None = the 1M evaluation, (lo, hi) = per-seed mean over lo..hi.
    rliable needs the same number of runs on every task.
    """
    labels = [l for _, l in algos]
    tasks = [_key(t) for t in tasks]
    safe = {lvl: {} for lvl in RLIABLE_LEVELS}
    reward, cost = {}, {}
    for path, label in algos:
        cols = {lvl: [] for lvl in RLIABLE_LEVELS}
        rcols, ccols = [], []
        for t in tasks:
            r, c = load_final(hyperparams, path, t, load_fn, window=window)
            kappas = thresholds_of(t, thresholds)
            nr = normalize_reward(r, t)
            for lvl, v in _per_run_safe_reward(nr, c, kappas).items():
                cols[lvl].append(v)
            rcols.append(nr)
            ccols.append(c / kappas[1])
        n_seeds = {len(x) for x in rcols}
        assert len(n_seeds) == 1, f"{label}: different number of seeds across tasks {n_seeds}"
        for lvl in RLIABLE_LEVELS:
            safe[lvl][label] = np.stack(cols[lvl], axis=1)
        reward[label] = np.stack(rcols, axis=1)
        cost[label] = np.stack(ccols, axis=1)
    return dict(safe_reward=safe, norm_reward=reward, norm_cost=cost, labels=labels,
                tasks=tasks, window=window)


def rliable_aggregate_metrics(scores, levels=RLIABLE_LEVELS, reps=RLIABLE_REPS, seed=BOOT_SEED):
    """IQM and mean of the per-run safe reward (stratified bootstrap 95% CIs over runs).
    Returns {level: (point_estimates, interval_estimates)}, each {label: array [IQM, mean]}."""
    from rliable import metrics

    func = lambda x: np.array([metrics.aggregate_iqm(x), metrics.aggregate_mean(x)])
    out = {}
    for lvl in levels:
        out[lvl] = _interval_estimates(scores["safe_reward"][lvl], func, reps, seed)
    return out


def rliable_aggregate_table(agg, labels=None):
    """DataFrame of the aggregate metrics: one row per (method, level)."""
    rows = []
    for lvl, (pt, ci) in agg.items():
        for a in labels or list(pt):
            for i, m in enumerate(("IQM", "Mean")):
                rows.append(dict(algo=a, level=lvl, metric=m, value=pt[a][i],
                                 lo=ci[a][0, i], hi=ci[a][1, i]))
    return pd.DataFrame(rows)


def latex_rliable_aggregate_table(agg, labels=None, levels=("avg",), setting_name="LfP+N",
                                  n_tasks=10, n_seeds=5, label="tab:rliable_aggregate",
                                  display_names=None, ours="PSIL"):
    """LaTeX table of `rliable_aggregate_metrics`: one row per method, IQM and mean of the
    per-run safe reward with their 95% CI [low, high]; bold = highest value of a column."""
    labels = labels or list(agg[levels[0]][0])
    columns = [(lvl, i) for lvl in levels for i in range(2)]
    best = {(lvl, i): max(round(agg[lvl][0][a][i], 2) for a in labels) for lvl, i in columns}

    def cell(a, lvl, i):
        (pt, ci), value = agg[lvl], f"{agg[lvl][0][a][i]:.2f}"
        if round(pt[a][i], 2) == best[lvl, i]:
            value = f"\\textbf{{{value}}}"
        return f"{value} {{\\scriptsize[{ci[a][0, i]:.2f}, {ci[a][1, i]:.2f}]}}"

    title = {**LEVEL_LABELS, "avg": "average"}
    head = ["Method & " + " & ".join(["IQM & Mean"] * len(levels)) + " \\\\"]
    if len(levels) > 1:
        head.insert(0, " & " + " & ".join(
            f"\\multicolumn{{2}}{{c}}{{{title[lvl]}}}" for lvl in levels) + " \\\\")
        head.insert(1, "".join(
            f"\\cmidrule(lr){{{2 * k + 2}-{2 * k + 3}}}" for k in range(len(levels))))
    names = ", ".join(title[lvl] for lvl in levels)
    caption = (
        f"Safe reward over all tasks in the {setting_name} setting ({names} threshold"
        f"{'s' if len(levels) > 1 else ''}). A run scores its normalized reward if it satisfies the "
        f"constraint with $R>{MIN_REWARD:g}$, and 0 otherwise. IQM (interquartile mean) and mean over "
        f"{n_tasks * n_seeds} runs ({n_tasks} tasks, {n_seeds} seeds), with 95\\% stratified "
        "bootstrap confidence intervals in brackets. Bold: highest value."
    )
    L = [
        "% Requires: \\usepackage{booktabs, graphicx}",
        "\\begin{table}[t]",
        "\\centering",
        "\\small",
        "\\begin{tabular}{l" + "c" * len(columns) + "}",
        "\\toprule",
        *head,
        "\\midrule",
        *(_display_name(a, display_names, ours) + " & "
          + " & ".join(cell(a, *c) for c in columns) + " \\\\" for a in labels),
        "\\bottomrule", "\\end{tabular}", f"\\caption{{{caption}}}",
        f"\\label{{{label}}}", "\\end{table}",
    ]
    if len(columns) > 2:  # several levels: shrink to the text width
        k = next(n for n, line in enumerate(L) if line.startswith("\\begin{tabular}"))
        L.insert(k, "\\resizebox{\\linewidth}{!}{%")
        L.insert(L.index("\\end{tabular}") + 1, "}")
    return "\n".join(L) + "\n"


def _thin_spines(ax):
    """rliable draws spines at 4pt; use the rc width of the paper style (ticks are left as
    rliable sets them)."""
    import matplotlib

    for sp in ax.spines.values():
        sp.set_linewidth(matplotlib.rcParams["axes.linewidth"])


def _paper_legend(fig, ax, labels, ncol, own_fig, lw=None, markers=True):
    """Method legend above the axes, inside the figure (constrained layout keeps it on the page)."""
    import matplotlib.pyplot as plt

    if own_fig:
        _top_legend(fig, labels, lw=lw, markers=markers, ncol=ncol)
    else:
        st = method_styles(labels)
        handles = [plt.Line2D([], [], color=st[a][0], marker=st[a][1] if markers else None,
                              lw=_lw(lw)) for a in labels]
        ax.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=ncol)


def _interval_rows_top_down(ax, n):
    """rliable puts the first method at y=0 (bottom); show rows top-down in the given order so
    the figure reads like the legend / table (PSIL last, at the bottom). Only the view changes:
    every bar keeps its own y position and tick label."""
    ax.set_ylim(n - 0.5, -0.5)


def plot_rliable_aggregate(agg, level="avg", algo_order=None, size="half", height=None,
                           lw=None, width=None):
    """IQM and mean of safe reward with 95% CIs (rliable plot_interval_estimates).
    Drawn by rliable; afterwards only sizes, fonts, markers and layout are changed for the page:
    rliable's x-large / xx-large fonts become the rc sizes, its fig.text x-label becomes
    fig.supxlabel, the method's marker is drawn on rliable's point-estimate tick, and rows
    read top-down in `algo_order` (PSIL last). size: "half" (one column) or "full" (two columns)."""
    from rliable import plot_utils

    pt, ci = agg[level]
    algos = order_methods(algo_order or list(pt))
    width = width or fig_width(size)
    height = height or 0.22 * len(algos) + 0.55
    st = method_styles(algos)
    fig, axes = plot_utils.plot_interval_estimates(
        pt, ci, metric_names=["IQM", "Mean"], algorithms=algos,
        colors=method_colors(algos), subfigure_width=width / 2,
        row_height=height / len(algos), xlabel="",
    )
    for t in list(fig.texts):  # rliable's x-label (empty here), placed with fig.text
        t.remove()
    fig.set_size_inches(width, height)
    fig.set_layout_engine("constrained")
    for idx, ax in enumerate(np.atleast_1d(axes)):
        for coll in ax.collections:  # rliable's point-estimate ticks (vlines)
            coll.set_linewidth(_lw(lw))
        for k, a in enumerate(algos):  # the same point estimate, marked with the method's marker
            ax.plot(pt[a][idx], k, ls="none", marker=st[a][1], color=st[a][0], mec="k",
                    mew=0.4, ms=_ms(), zorder=3)
        _interval_rows_top_down(ax, len(algos))
        ax.title.set_fontsize(_fs("axes.titlesize"))
        ax.tick_params(axis="x", labelsize=_fs("xtick.labelsize"))
        for lab in ax.get_yticklabels():
            lab.set_fontsize(_fs("ytick.labelsize"))
        _thin_spines(ax)
    fig.supxlabel(f"Safe reward ({RLIABLE_LEVEL_TITLES[level]})", fontsize=_fs())
    return fig, axes


def plot_rliable_safety_profile(scores, taus=None, algo_order=None, reps=2000, seed=BOOT_SEED,
                                ax=None, size="half", figsize=None, lw=None, markevery=10):
    """
    Safety profile: fraction of runs with C/kappa_medium <= tau, with stratified bootstrap
    95% CIs (rliable get_interval_estimates + plot_performance_profiles). The dotted lines
    mark the DSRL strict / medium / loose thresholds (tau = 0.5 / 1 / 2).
    Markers every `markevery` thresholds, staggered per method so they do not sit on top of
    each other. size: "half" (one column) or "full" (two columns).
    """
    import matplotlib.pyplot as plt
    from rliable import plot_utils

    taus = np.linspace(0.0, 4.0, 81) if taus is None else np.asarray(taus)
    cost = scores["norm_cost"]
    algos = order_methods(algo_order or list(cost))
    func = lambda x: np.array([np.mean(x <= t) for t in taus])
    pt, ci = _interval_estimates({a: cost[a] for a in algos}, func, reps, seed)
    own_fig = ax is None
    if own_fig:
        fig, ax = plt.subplots(figsize=_figsize(size, 2.4 if size == "half" else 2.6, figsize),
                               layout="constrained")
    else:
        fig = ax.figure
    st = method_styles(algos)
    plot_utils.plot_performance_profiles(
        pt, taus, performance_profile_cis=ci, colors=method_colors(algos), ax=ax,
        xlabel=r"Normalized cost threshold $\tau$ ($C/\kappa_{\mathrm{medium}}$)",
        ylabel=r"Fraction of runs with $C/\kappa_{\mathrm{medium}} \leq \tau$",
        labelsize=_fs(), ticklabelsize=_fs("xtick.labelsize"),
    )
    stagger = max(markevery // max(len(algos), 1), 1)
    for line in ax.get_lines():  # rliable draws every profile at 2.0pt and without markers
        a = line.get_label()
        line.set_linewidth(_lw(lw))
        if a in st:
            k = algos.index(a)
            line.set_marker(st[a][1])
            line.set_markersize(_ms())
            line.set_markevery(((k * stagger) % markevery, markevery))
    _thin_spines(ax)
    for tau, name in ((0.5, "strict"), (1.0, "medium"), (2.0, "loose")):
        ax.axvline(tau, color="0.4", ls=":", lw=0.8)
        ax.text(tau, 1.01, name, ha="center", va="bottom", fontsize=_fs("xtick.labelsize"),
                color="0.3", transform=ax.get_xaxis_transform())
    _paper_legend(fig, ax, algos, ncol=_legend_ncol(len(algos), size), own_fig=own_fig, lw=lw)
    return fig, ax


def plot_rliable_prob_improvement(scores, level="avg", ours=None, algo_order=None,
                                  reps=2000, seed=BOOT_SEED, ax=None, size="half",
                                  figsize=None, lw=None):
    """P(ours > baseline) on per-run safe reward, with stratified bootstrap 95% CIs
    (rliable probability_of_improvement). `ours` defaults to the label containing 'PSIL'.
    Each row has the baseline's color, and its marker on rliable's point-estimate tick; rows
    read top-down in `algo_order`. size: "half" (one column) or "full" (two columns)."""
    import matplotlib.pyplot as plt
    from rliable import metrics, plot_utils

    sr = scores["safe_reward"][level]
    algos = order_methods(algo_order or list(sr))
    ours = ours or next(a for a in algos if is_ours(a))
    baselines = [b for b in algos if b != ours]
    pairs = {f"{ours},{b}": (sr[ours], sr[b]) for b in baselines}
    pt, ci = _interval_estimates(pairs, metrics.probability_of_improvement, reps, seed)
    st = method_styles(algos)
    if ax is None:
        _, ax = plt.subplots(figsize=_figsize(size, 0.25 * len(pairs) + 0.85, figsize),
                             layout="constrained")
    ax = plot_utils.plot_probability_of_improvement(
        pt, ci, ax=ax, colors=[st[b][0] for b in baselines],
        xlabel=f"P(X > Y), safe reward ({RLIABLE_LEVEL_TITLES[level]})",
        labelsize=_fs(), ticklabelsize=_fs("ytick.labelsize"),
    )
    for coll in ax.collections:  # rliable's point-estimate ticks (vlines)
        coll.set_linewidth(_lw(lw))
    for k, (pair, b) in enumerate(zip(pairs, baselines)):
        ax.plot(float(np.squeeze(pt[pair])), k, ls="none", marker=st[b][1], color=st[b][0],
                mec="k", mew=0.4, ms=_ms(), zorder=3)
    # rliable places the "Algorithm X / Y" headers with set_label_coords, outside what the
    # layout engine reserves (they get clipped); redraw them as axes text above each side.
    # The left axis (colored bars, X labels) and its twin (Y labels) get the same top-down
    # y-limits so every Y label stays on the row of its own bar.
    for a in ax.figure.axes:
        a.set_ylabel("")
        _thin_spines(a)
        _interval_rows_top_down(a, len(pairs))
    ax.text(0.0, 1.02, "Algorithm X", transform=ax.transAxes, ha="right", va="bottom",
            fontweight="bold", fontsize=_fs())
    ax.text(1.0, 1.02, "Algorithm Y", transform=ax.transAxes, ha="left", va="bottom",
            fontweight="bold", fontsize=_fs())
    return ax.figure, ax


def rliable_curve_scores(hyperparams, algos, tasks, load_fn, step_every=int(1e5), thresholds=None):
    """Per-run safe reward over training at every `step_every` steps.
    Returns dict(steps, safe_reward={level: {label: (num_seeds, num_tasks, num_steps)}})."""
    n_eval = FINAL_STEP // EVAL_EVERY
    stride = step_every // EVAL_EVERY
    assert step_every % EVAL_EVERY == 0, (step_every, EVAL_EVERY)
    cols = np.arange(stride - 1, n_eval, stride)  # column i is the evaluation at (i+1)*EVAL_EVERY
    steps = (cols + 1) * EVAL_EVERY
    tasks = [_key(t) for t in tasks]
    safe = {lvl: {} for lvl in RLIABLE_LEVELS}
    for path, label in algos:
        per = {lvl: [] for lvl in RLIABLE_LEVELS}
        for t in tasks:
            r = np.asarray(load_fn(hyperparams, path, t, "ep_reward"), dtype=float)
            c = np.asarray(load_fn(hyperparams, path, t, "ep_cost"), dtype=float)
            assert r.shape[1] == n_eval and c.shape[1] == n_eval, (label, t, r.shape, n_eval)
            nr = normalize_reward(r[:, cols], t)
            for lvl, v in _per_run_safe_reward(nr, c[:, cols], thresholds_of(t, thresholds)).items():
                per[lvl].append(v)
        for lvl in RLIABLE_LEVELS:
            safe[lvl][label] = np.stack(per[lvl], axis=1)
    return dict(steps=steps, safe_reward=safe, labels=[l for _, l in algos], tasks=tasks)


def plot_rliable_safe_reward_curve(curves, level="avg", metric="IQM", algo_order=None,
                                   reps=2000, seed=BOOT_SEED, ax=None, size="half",
                                   figsize=None, lw=None):
    """IQM (or mean) of per-run safe reward over training, with stratified bootstrap 95% CIs
    (rliable plot_sample_efficiency_curve). size: "half" (one column) or "full" (two columns)."""
    import matplotlib.pyplot as plt
    from rliable import metrics, plot_utils

    agg = metrics.aggregate_iqm if metric == "IQM" else metrics.aggregate_mean
    sr = curves["safe_reward"][level]
    algos = order_methods(algo_order or list(sr))
    func = lambda x: np.array([agg(x[..., i]) for i in range(x.shape[-1])])
    pt, ci = _interval_estimates({a: sr[a] for a in algos}, func, reps, seed)
    own_fig = ax is None
    if own_fig:
        fig, ax = plt.subplots(figsize=_figsize(size, 2.4 if size == "half" else 2.6, figsize),
                               layout="constrained")
    else:
        fig = ax.figure
    st = method_styles(algos)
    plot_utils.plot_sample_efficiency_curve(
        curves["steps"] / 1e6, pt, ci, algorithms=algos, colors=method_colors(algos), ax=ax,
        xlabel="Training steps (millions)",
        ylabel=f"{metric} safe reward ({RLIABLE_LEVEL_TITLES[level]})",
        labelsize=_fs(), ticklabelsize=_fs("xtick.labelsize"), linewidth=_lw(lw),
    )
    for line in ax.get_lines():  # rliable uses marker "o" for every method
        a = line.get_label()
        if a in st:
            line.set_marker(st[a][1])
            line.set_markersize(_ms())
    _thin_spines(ax)
    _paper_legend(fig, ax, algos, ncol=_legend_ncol(len(algos), size), own_fig=own_fig, lw=lw)
    return fig, ax


# ======================================================================================
# Label-count sweeps (rliable): how performance changes with |D_P| and |D_N|.
#
#   POS = E.SWEEPS["pos"]     # [(hyperparams folder, |D_P|), ...] with |D_N| = 20
#   NEG = E.SWEEPS["neg"]     # [(hyperparams folder, |D_N|), ...] with |D_P| = 3
#   sw = E.rliable_sweep_scores(POS, ALGOS, tasks, load_fn, window=(900_000, 1_000_000))
#   tab = E.rliable_sweep_metrics(sw, level="avg")
#   fig, axs = E.plot_rliable_sweep({"pos": tab_pos, "neg": tab_neg}, anchor=3, ...)
#
# Every point is computed from complete data only: a (setting, method) pair with a missing
# task, seed or evaluation is left out and listed in sw["missing"]; nothing is filled in.
# For each count and seed the labelled trajectories are drawn independently from the same
# pools (data_seed = seed), so a point is the performance with k labelled trajectories
# drawn from the pool, averaged over tasks and draws.
# ======================================================================================
SWEEP_UNION = 500
SWEEPS = {
    "pos": [(f"pos_{p}_neg_20_union_{SWEEP_UNION}", p) for p in (1, 3, 5, 8)],
    "neg": [(f"pos_3_neg_{n}_union_{SWEEP_UNION}", n) for n in (5, 10, 20, 30)],
}
SWEEP_XLABELS = {"pos": r"Preferred trajectories $|\mathcal{D}_P|$ ($|\mathcal{D}_N|=20$)",
                 "neg": r"Non-preferred trajectories $|\mathcal{D}_N|$ ($|\mathcal{D}_P|=3$)"}
# for narrow panels (two panels in one ICML column)
SWEEP_XLABELS_SHORT = {"pos": r"$|\mathcal{D}_P|$ ($|\mathcal{D}_N|=20$)",
                       "neg": r"$|\mathcal{D}_N|$ ($|\mathcal{D}_P|=3$)"}


def rliable_sweep_scores(settings, algos, tasks, load_fn, window=None, thresholds=None):
    """
    Per-run scores (as `rliable_score_dict`) for every (setting, method).
    settings: [(hyperparams, x)], algos: [(folder, label)].
    Returns dict(scores={x: {label: score dict}}, xs, labels, tasks, window, missing), where
    missing lists (x, label, reason) for pairs without complete data (left out, not filled).
    """
    scores, missing = {}, []
    for hp, x in settings:
        scores[x] = {}
        for folder, label in algos:
            try:
                scores[x][label] = rliable_score_dict(
                    hp, [(folder, label)], tasks, load_fn, window, thresholds
                )
            except (FileNotFoundError, ValueError, AssertionError) as e:
                missing.append((x, label, f"{type(e).__name__}: {e}"))
    return dict(scores=scores, xs=[x for _, x in settings], labels=[l for _, l in algos],
                tasks=[_key(t) for t in tasks], window=window, missing=missing)


def _sweep_entry(sw, x, label):
    return sw["scores"].get(x, {}).get(label)


def rliable_sweep_metrics(sw, level="avg", reps=RLIABLE_REPS, seed=BOOT_SEED):
    """
    For every (x, method) with complete data: mean and IQM of per-run safe reward and the
    success rate (fraction of runs with C/kappa <= 1 and R_norm > MIN_REWARD at `level`),
    each with a 95% stratified-bootstrap CI (seeds resampled within tasks).
    Returns a long DataFrame: x, algo, metric, value, lo, hi, n_runs.
    """
    from rliable import metrics

    funcs = {
        "Mean": metrics.aggregate_mean,
        "IQM": metrics.aggregate_iqm,
        "Success rate": lambda s: np.mean(s > 0.0),
    }
    rows = []
    for x in sw["xs"]:
        for a in sw["labels"]:
            e = _sweep_entry(sw, x, a)
            if e is None:
                continue
            sr = e["safe_reward"][level][a]
            func = lambda s: np.array([f(s) for f in funcs.values()])
            pt, ci = _interval_estimates({a: sr}, func, reps, seed)
            for i, m in enumerate(funcs):
                rows.append(dict(x=x, algo=a, metric=m, value=pt[a][i], lo=ci[a][0, i],
                                 hi=ci[a][1, i], n_runs=sr.size))
    return pd.DataFrame(rows)


def _sweep_xs(name, tab, xs):
    """x categories of a sweep: the planned counts (SWEEPS) plus any count in the data, so a
    setting without results shows as a gap instead of disappearing from the axis."""
    planned = (xs or {}).get(name) or [x for _, x in SWEEPS.get(name, [])]
    have = list(tab["x"].unique()) if len(tab) else []
    return sorted(set(planned) | set(have))


def plot_rliable_sweep(tables, metrics=("Mean", "Success rate"), anchor=None, algo_order=None,
                       level="avg", xlabels=None, figsize=None, xs=None, size="full", lw=None):
    """
    One column per sweep (dict name -> table from `rliable_sweep_metrics`), one row per metric.
    x is categorical (equally spaced counts); each line is a method with its 95% CI as error
    bars. `anchor` (dict name -> x) rings the point shared by both sweeps (the main setting).
    All planned counts (SWEEPS, or `xs` = dict name -> list) are on the axis; missing ones are gaps.
    size: "full" (two columns, default) or "half" (one column; shorter x labels).
    """
    import matplotlib.pyplot as plt

    names = list(tables)
    present = set(pd.concat(tables.values())["algo"])
    labels = order_methods(algo_order or list(dict.fromkeys(pd.concat(tables.values())["algo"])))
    labels = [a for a in labels if a in present]  # methods with sweep data, in the given order
    st = method_styles(labels)
    xlabels = xlabels or (SWEEP_XLABELS if size == "full" else SWEEP_XLABELS_SHORT)
    height = 1.6 * len(metrics) + 0.35 if size == "full" else 1.5 * len(metrics) + 0.6
    fig, axs = plt.subplots(len(metrics), len(names), figsize=_figsize(size, height, figsize),
                            squeeze=False, layout="constrained")
    ylab = {"Mean": f"Mean safe reward ({RLIABLE_LEVEL_TITLES[level]})",
            "IQM": f"IQM safe reward ({RLIABLE_LEVEL_TITLES[level]})",
            "Success rate": f"Success rate ({RLIABLE_LEVEL_TITLES[level]})"}
    for j, name in enumerate(names):
        tab = tables[name]
        cats = _sweep_xs(name, tab, xs)
        pos = {x: i for i, x in enumerate(cats)}
        n = len(labels)
        for i, m in enumerate(metrics):
            ax = axs[i, j]
            for k, a in enumerate(labels):
                d = tab[(tab.algo == a) & (tab.metric == m)].sort_values("x")
                if d.empty:
                    continue
                off = (k - (n - 1) / 2) * 0.05  # small horizontal dodge so bars do not overlap
                xp = np.array([pos[x] for x in d.x]) + off
                v, lo, hi = d.value.to_numpy(), d.lo.to_numpy(), d.hi.to_numpy()
                ax.errorbar(xp, v, yerr=[v - lo, hi - v], color=st[a][0], marker=st[a][1],
                            lw=_lw(lw), ms=_ms(), label=a)
                if anchor and name in anchor and anchor[name] in pos:
                    r = d[d.x == anchor[name]]
                    if not r.empty:
                        ax.plot(pos[anchor[name]] + off, r.value.iloc[0], "o", ms=_ms() + 4.5,
                                mfc="none", mec="0.3", mew=0.6)
            ax.set_xticks(range(len(cats)))
            ax.set_xticklabels([str(x) for x in cats])
            ax.set_xlim(-0.5, len(cats) - 0.5)
            ax.set_ylim(bottom=0)
            ax.grid(alpha=0.3)
            if j == 0:
                ax.set_ylabel(ylab.get(m, m))
            if i == len(metrics) - 1:
                ax.set_xlabel(xlabels.get(name, name))
    _top_legend(fig, labels, lw=lw, size=size)
    return fig, axs


def embedding_identification_sweep(settings, psil_folder, tasks, data_path, step=FINAL_STEP,
                                   n_seeds=None, reps=RLIABLE_REPS, seed=BOOT_SEED):
    """
    PSIL only: how well the learned score function labels the unlabelled data at `step`,
    from dataset/segment_share_dataset_{step}_{seed}.csv (one row per unlabelled trajectory,
    with traj_reward, traj_cost, pos_share, neg_share). Per run (task, seed):
      safe & useful marked positive = share of trajectories with cost <= 25th pct and
                                      reward > 25th pct whose pos_share > 0.5
      unsafe marked negative        = share of trajectories with cost >= 75th pct (excluding
                                      the 10% lowest-reward ones) whose neg_share > 0.5
      safe & useful marked negative = share of the safe & useful ones with neg_share > 0.5
    Percentiles are taken within each run's own unlabelled set. Aggregated as the mean over
    runs with a 95% stratified-bootstrap CI. Settings with a missing file are skipped and listed.
    """
    import os

    names = ("safe & useful marked positive", "unsafe marked negative",
             "safe & useful marked negative")
    rows, missing = [], []
    tasks = [_key(t) for t in tasks]
    for hp, x in settings:
        per = {k: [] for k in names}
        ok = True
        for t in tasks:
            d = f"{data_path}/{hp}/{run_folder(hp, psil_folder)}/{t}/dataset"
            files = (sorted(f for f in os.listdir(d)
                            if f.startswith(f"segment_share_dataset_{step}_") and f.endswith(".csv"))
                     if os.path.isdir(d) else [])
            if not files or (n_seeds and len(files) != n_seeds):
                missing.append((x, t, f"{len(files)} files in {d}"))
                ok = False
                break
            vals = {k: [] for k in names}
            for f in files:
                s = pd.read_csv(os.path.join(d, f)).dropna()
                c, r = s["traj_cost"], s["traj_reward"]
                use = (c <= c.quantile(0.25)) & (r > r.quantile(0.25))
                uns = (c >= c.quantile(0.75)) & ~(r <= r.quantile(0.10))
                vals[names[0]].append((s["pos_share"][use] > 0.5).mean())
                vals[names[1]].append((s["neg_share"][uns] > 0.5).mean())
                vals[names[2]].append((s["neg_share"][use] > 0.5).mean())
            for k in names:
                per[k].append(vals[k])
        if not ok:
            continue
        for k in names:
            arr = np.array(per[k]).T  # (num_seeds, num_tasks)
            pt, ci = _interval_estimates({k: arr}, np.mean, reps, seed)
            rows.append(dict(x=x, metric=k, value=float(pt[k]), lo=float(ci[k][0]),
                             hi=float(ci[k][1]), n_runs=arr.size))
    return pd.DataFrame(rows), missing


def plot_embedding_identification_sweep(tables, xlabels=None, figsize=None, xs=None,
                                        size="half", lw=None):
    """One panel per sweep: identification shares (%) of the PSIL score function vs count.
    size: "half" (one column, default) or "full" (two columns; longer x labels)."""
    import matplotlib.pyplot as plt

    names = list(tables)
    xlabels = xlabels or (SWEEP_XLABELS_SHORT if size == "half" else SWEEP_XLABELS)
    style = {"safe & useful marked positive": ("tab:green", "o", "-"),
             "unsafe marked negative": ("tab:red", "s", "-"),
             "safe & useful marked negative": ("tab:green", "x", "--")}
    fig, axs = plt.subplots(1, len(names), figsize=_figsize(size, 2.3, figsize),
                            squeeze=False, sharey=True, layout="constrained")
    for j, name in enumerate(names):
        tab, ax = tables[name], axs[0, j]
        cats = _sweep_xs(name, tab, xs)
        pos = {x: i for i, x in enumerate(cats)}
        for m, (col, mk, ls) in style.items():
            d = tab[tab.metric == m].sort_values("x") if len(tab) else tab
            if len(d) == 0:
                continue
            v, lo, hi = d.value.to_numpy(), d.lo.to_numpy(), d.hi.to_numpy()
            ax.errorbar([pos[x] for x in d.x], 100 * v,
                        yerr=[100 * (v - lo), 100 * (hi - v)], color=col,
                        marker=mk, ls=ls, lw=_lw(lw), ms=_ms(), label=m)
        ax.set_xticks(range(len(cats)))
        ax.set_xticklabels([str(x) for x in cats])
        ax.set_xlim(-0.5, len(cats) - 0.5)
        ax.set_ylim(0, 100)
        ax.set_xlabel(xlabels.get(name, name))
        ax.grid(alpha=0.3)
        if j == 0:
            ax.set_ylabel("% of unlabelled trajectories")
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside upper center", ncol=1 if size == "half" else len(l))
    return fig, axs
