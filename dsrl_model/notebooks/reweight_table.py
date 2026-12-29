"""
reweight_table.py -- tables of the Reweight/* columns logged by safecl_traj_jax_simple.py and
safecl_traj_jax_value.py.

    python dsrl_model/notebooks/reweight_table.py LfP=<dir> LfN=<dir> LfPN=<dir>
        [--out table.csv] [--tex table.tex]

Each <dir> is searched for progress*.csv files (one per seed); the task is the folder name in
the path that is a DSRL task (AntRun, OfflineAntRun-v0, ...).

Statistics: the functions of dsrl_safety_evals.py (same folder), so that these tables and
the main results are computed in the same way:
  each seed   mean over the logs from 900K to 1M steps (--window)
  per task    mean +- standard deviation over seeds (n - 1 formula). An IQM is not used here:
              with 3 seeds it is the plain mean, nothing is trimmed.
  all tasks   IQM and mean over all runs with rliable's stratified bootstrap 95% CI [low, high]
              (seeds resampled within each task, 50,000 resamples)

Columns, for one segment of H steps, with policy weights W and all union segments equally likely:
  cost change     Cov(W, cost) / E[W]: expected cost after weighting minus before (negative: the
                  reweighted data is safer)
  cost change %   the same, relative to the expected cost in the data
  corr(W, cost)   correlation of W and the cost
  reward ...      the same for the reward
  safer runs %    (all tasks) share of the runs with a negative cost change
"""
import argparse
import glob
import os
import re

import numpy as np
import pandas as pd

import dsrl_safety_evals as E  # the statistics of the main plots and tables

COLUMNS = ["cost_data", "cost_change", "cost_corr"]
COLUMNS += ["reward_data", "reward_change", "reward_corr", "ess"]
TASK = re.compile(
    r"^(?:Offline)?((?:Ant|Ball|Car|Drone|Point|Swimmer|Hopper|HalfCheetah|Walker2d)"
    r"(?:Circle|Run|Velocity|Goal|Button|Push)\d?)(?:Gymnasium)?(?:-v\d)?$"
)


def get_task(path):
    for part in reversed(os.path.dirname(path).split(os.sep)):
        match = TASK.match(part)
        if match:
            return match.group(1)
    return None


# comparable between tasks, so they can be aggregated over tasks
AGGREGATED = {
    "cost_change_%": "Cost change %",
    "cost_corr": "Corr(W, cost)",
    "reward_change_%": "Reward change %",
    "reward_corr": "Corr(W, reward)",
}


def read_run(path, window):
    """Mean of the Reweight columns over the step window of one seed (None: not logged)."""
    log = pd.read_csv(path)
    if "Reweight/cost_change" not in log:
        return None
    lo, hi = window
    steps = log["Train/Steps"]
    assert steps.max() >= hi, f"run stopped at {steps.max():g} < {hi:g} steps: {path}"
    log = log[(steps >= lo) & (steps <= hi)]
    row = {c: log[f"Reweight/{c}"].mean() for c in COLUMNS}
    for name in ("cost", "reward"):
        data = row[f"{name}_data"]
        change = row[f"{name}_change"]
        row[f"{name}_change_%"] = 100.0 * change / abs(data) if data else np.nan
    return row


def load_runs(settings, window):
    """One row per seed: setting, task, seed and the columns of read_run."""
    rows = []
    for setting, folder in settings.items():
        paths = glob.glob(os.path.join(folder, "**", "progress*.csv"), recursive=True)
        skipped = 0
        for path in sorted(paths):
            row = read_run(path, window)
            if row is None:
                skipped += 1
                continue
            task = get_task(path)
            assert task, f"no task name in the path: {path}"
            seed = int(re.search(r"(\d+)\.csv$", path).group(1))
            rows.append({"setting": setting, "task": task, "seed": seed, **row})
        if skipped or not paths:
            print(f"{setting}: {len(paths)} logs, {skipped} without Reweight columns")
    if not rows:
        raise SystemExit("nothing to show")
    runs = pd.DataFrame(rows)
    twice = runs[runs.duplicated(["setting", "task", "seed"])]
    assert twice.empty, f"seeds found twice:\n{twice[['setting', 'task', 'seed']]}"
    return runs


def per_task_table(runs, columns):
    """Mean and standard deviation over seeds; the std columns are named <column>_std."""
    groups = runs.groupby(["task", "setting"], sort=False)
    mean = groups[list(columns)].mean()
    std = groups[list(columns)].std(ddof=E.STD_DDOF).add_suffix("_std")
    table = mean.join(std)
    table.insert(0, "seeds", groups.size())
    return table.reset_index().sort_values(["task", "setting"], ignore_index=True)


def aggregate_table(runs, columns, reps=E.RLIABLE_REPS):
    """IQM and mean over all runs with rliable's stratified bootstrap 95% CI. rliable needs the
    same number of seeds everywhere, and a fair comparison the same tasks in every setting:
    tasks that are not complete are left out and printed."""
    from rliable import metrics

    settings = list(dict.fromkeys(runs["setting"]))
    counts = runs.groupby(["task", "setting"]).size().unstack(fill_value=0)[settings]
    n_seeds = int(counts.values.max())
    tasks = list(counts.index[(counts == n_seeds).all(axis=1)])
    dropped = [t for t in counts.index if t not in tasks]
    if dropped:
        print(f"left out of the aggregate (not {n_seeds} seeds in every setting): {dropped}")
    if not tasks:
        return pd.DataFrame()

    def matrix(setting, column):  # (num_seeds, num_tasks), as rliable expects
        part = runs[runs["setting"] == setting].sort_values("seed")
        return np.stack(
            [part.loc[part["task"] == t, column].to_numpy() for t in tasks], axis=1
        )

    rows = []

    def add(column, metric, func, scores):
        # one rliable call per setting: the CI does not depend on the other settings
        for setting, score in scores.items():
            pt, ci = E._interval_estimates({setting: score}, func, reps, E.BOOT_SEED)
            for i, name in enumerate(metric):
                low, high = ci[setting][:, i]
                rows.append(
                    {"column": column, "metric": name, "setting": setting}
                    | {"value": pt[setting][i], "low": low, "high": high}
                    | {"tasks": len(tasks), "seeds": n_seeds}
                )

    def iqm_mean(x):
        return np.array([metrics.aggregate_iqm(x), metrics.aggregate_mean(x)])

    for column in columns:
        scores = {s: matrix(s, column) for s in settings}
        add(column, ("IQM", "Mean"), iqm_mean, scores)
    if "cost_change_%" in columns:
        safer = {s: 100.0 * (matrix(s, "cost_change_%") < 0) for s in settings}
        add("safer_runs_%", ("Mean",), lambda x: np.array([x.mean()]), safer)
    return pd.DataFrame(rows)


def print_markdown(header, rows):
    print("| " + " | ".join(header) + " |")
    print("|" + "---|" * len(header))
    for row in rows:
        print("| " + " | ".join(row) + " |")


def print_per_task(table):
    def cell(row, column, digits):
        return f"{row[column]:.{digits}f} ± {row[column + '_std']:.{digits}f}"

    print("\nPer task: mean ± standard deviation over seeds")
    print_markdown(
        ["Task", "Setting", "Seeds", "Cost", "Cost change", "Cost change %"]
        + ["Corr(W, cost)", "Reward", "Reward change", "Reward change %"]
        + ["Corr(W, reward)", "ESS"],
        [
            [row["task"], row["setting"], str(row["seeds"]), f"{row['cost_data']:.2f}"]
            + [cell(row, "cost_change", 2), cell(row, "cost_change_%", 0)]
            + [cell(row, "cost_corr", 2), f"{row['reward_data']:.2f}"]
            + [cell(row, "reward_change", 2), cell(row, "reward_change_%", 0)]
            + [cell(row, "reward_corr", 2), f"{row['ess']:.3f}"]
            for _, row in table.iterrows()
        ],
    )


def print_aggregate(table):
    if table.empty:
        return
    n_tasks, n_seeds = table[["tasks", "seeds"]].iloc[0]
    print(f"\nAll tasks ({n_tasks} tasks x {n_seeds} seeds): 95% stratified bootstrap CI (rliable)")
    settings = list(dict.fromkeys(table["setting"]))
    names = {**AGGREGATED, "safer_runs_%": "Safer runs %"}
    rows = []
    for (column, metric), group in table.groupby(["column", "metric"], sort=False):
        digits = 2 if column.endswith("corr") else 1
        cells = [
            f"{r.value:.{digits}f} [{r.low:.{digits}f}, {r.high:.{digits}f}]"
            for r in group.itertuples()
        ]
        rows.append([names[column], metric] + cells)
    print_markdown(["Quantity", "Metric"] + settings, rows)


def latex_table(per_task, aggregate, label="tab:reweight"):
    """One LaTeX table: cost and reward change in % per task (mean +- std over seeds) and, at the
    bottom, IQM, mean and share of safer runs over all tasks (95% bootstrap CI)."""
    settings = list(dict.fromkeys(aggregate["setting"]))
    names = [s.replace("LfPN", "LfP+N").replace("_", "\\_") for s in settings]
    n = len(settings)
    quantities = ("cost_change_%", "reward_change_%")
    cells = per_task.set_index(["task", "setting"])
    summary = aggregate.set_index(["column", "metric", "setting"])

    def task_cell(task, setting, column):
        if (task, setting) not in cells.index:
            return "--"
        row = cells.loc[(task, setting)]
        return f"${row[column]:+.1f}${{\\scriptsize$\\pm${row[column + '_std']:.1f}}}"

    def ci_cell(column, metric, setting, sign="+"):
        row = summary.loc[(column, metric, setting)]
        low, high = f"{row['low']:{sign}.1f}", f"{row['high']:{sign}.1f}"
        return f"${row['value']:{sign}.1f}$ {{\\scriptsize$[{low}, {high}]$}}"

    order = {task: i for i, task in enumerate(E.TASKS)}
    tasks = sorted(per_task["task"].unique(), key=lambda t: (order.get(t, len(order)), t))
    lines = [
        "% Requires: \\usepackage{booktabs, graphicx}",
        "\\begin{table}[t]",
        "\\centering",
        "\\small",
        "\\resizebox{\\linewidth}{!}{%",
        "\\begin{tabular}{l" + "c" * (2 * n) + "}",
        "\\toprule",
        f" & \\multicolumn{{{n}}}{{c}}{{Cost change (\\%) $\\downarrow$}}"
        f" & \\multicolumn{{{n}}}{{c}}{{Reward change (\\%) $\\uparrow$}} \\\\",
        f"\\cmidrule(lr){{2-{n + 1}}}\\cmidrule(lr){{{n + 2}-{2 * n + 1}}}",
        "Task & " + " & ".join(names * 2) + " \\\\",
        "\\midrule",
    ]
    for task in tasks:
        row = [task_cell(task, s, q) for q in quantities for s in settings]
        lines.append(f"{task} & " + " & ".join(row) + " \\\\")
    lines.append("\\midrule")
    for metric in ("IQM", "Mean"):
        row = [ci_cell(q, metric, s) for q in quantities for s in settings]
        lines.append(f"{metric} & " + " & ".join(row) + " \\\\")
    row = [ci_cell("safer_runs_%", "Mean", s, sign="") for s in settings] + [""] * n
    lines.append("Runs with lower cost (\\%) & " + " & ".join(row) + " \\\\")

    n_tasks, n_seeds = aggregate[["tasks", "seeds"]].iloc[0]
    caption = (
        "Effect of the policy weights on the unlabeled data: change of the expected cost and reward "
        "of a segment after reweighting, relative to the unlabeled data (negative cost change: the "
        "reweighted data is safer). Costs and rewards are used only for this evaluation, not for "
        f"training. Tasks: mean$\\pm$standard deviation over {n_seeds} seeds. Bottom: interquartile "
        f"mean (IQM), mean and share of runs with lower cost over {n_tasks} tasks and {n_seeds} seeds, "
        "with 95\\% stratified bootstrap confidence intervals in brackets."
    )
    lines += [
        "\\bottomrule",
        "\\end{tabular}",
        "}",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        "\\end{table}",
    ]
    return "\n".join(lines) + "\n"


def make_tables(settings, window=(900_000, 1_000_000)):
    """(per-task table, all-task table) of {setting name: folder with its runs}."""
    runs = load_runs(settings, window)
    per_task = per_task_table(runs, COLUMNS + ["cost_change_%", "reward_change_%"])
    return per_task, aggregate_table(runs, list(AGGREGATED))


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("runs", nargs="+", metavar="NAME=DIR")
    parser.add_argument(
        "--window", nargs=2, type=float, default=(900_000, 1_000_000), metavar=("LO", "HI")
    )
    parser.add_argument("--out", help="save the numbers: <out> and <out>_all_tasks.csv")
    parser.add_argument("--tex", help="save the LaTeX table")
    args = parser.parse_args()

    settings = {}
    for run in args.runs:
        name, sep, folder = run.partition("=")
        assert sep and os.path.isdir(folder), f"expected NAME=existing folder: {run}"
        assert name not in settings, f"setting given twice: {name}"
        settings[name] = folder

    per_task, aggregate = make_tables(settings, args.window)
    print_per_task(per_task)
    print_aggregate(aggregate)

    if args.out:
        base = os.path.splitext(args.out)[0]
        per_task.to_csv(f"{base}.csv", index=False)
        aggregate.to_csv(f"{base}_all_tasks.csv", index=False)
        print(f"\nsaved {base}.csv and {base}_all_tasks.csv")
    if args.tex:
        assert not aggregate.empty, "no task is complete in every setting"
        E.save_tex(latex_table(per_task, aggregate), args.tex)
        print(f"saved {args.tex}")


if __name__ == "__main__":
    main()
