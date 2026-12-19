"""Summarize NEO-DS benchmark results across solver seeds."""

import json
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import pandas as pd


METRICS = ["gap", "T_LA", "T_total"]


def load_results(dataset, normalize):
    root = Path(__file__).resolve().parents[2] / "neo-lrp"
    folder = root / "output" / dataset
    solutions = folder / "deepsets_vroom_cost_over_fi_110000"
    if not any(solutions.glob("*/run_[2-5].json")):
        df = pd.read_excel(folder / f"{dataset}_deepsets_110000_cost_over_fi_vroom.xlsx",
                           sheet_name="results")
        df.columns = df.columns.astype(str).str.strip()
        df["Instance"] = df["Instance"].map(normalize)
        df["gap"] = df["Optimization_gap_signed"]
        df["T_LA"] = df["NN model execution time"]
        df["T_total"] = df["T_LA"] + df["vroom model solve time"]
        return df.set_index("Instance"), None

    with (root / "configs" / "BKS" / f"{dataset}.json").open() as f:
        bks = json.load(f, parse_float=Decimal)
    rows = []
    for name, value in bks.items():
        reference = Decimal(value)
        for seed in range(5):
            path = solutions / Path(name).stem / f"run_{seed + 1}.json"
            result = json.loads(path.read_text())
            if result["gurobi_seed"] != seed or result["instance"] != name:
                raise ValueError(f"Unexpected instance or seed in {path}")
            cost = Decimal(str(result["objective"]["lrp_total_actual"]))
            gap = float(100 * (cost - reference) / reference)
            if cost.quantize(reference, rounding=ROUND_HALF_UP) == reference:
                gap = 0.0
            timing = result["timing_sec"]
            t_la = timing["lrp_solve_time"]
            rows.append((normalize(name), seed, gap, t_la, t_la + timing["vrp_solve_time"]))
    runs = pd.DataFrame(rows, columns=["Instance", "seed", *METRICS])
    groups = runs.groupby("Instance")[METRICS]
    return groups.mean().join(groups.std().add_suffix("_std")), runs


def average(df, runs):
    """Compute the mean and sample standard deviation of the per-seed averages."""
    if runs is None:
        return df[METRICS].mean()
    per_seed = runs[runs["Instance"].isin(df.index)].groupby("seed")[METRICS].mean()
    return pd.concat([per_seed.mean(), per_seed.std().add_suffix("_std")])


def format_results(row, *, grouped=False):
    cells = []
    for metric in METRICS:
        cell = f"{row[metric]:.2f}"
        sd = row.get(metric + "_std")
        if pd.notna(sd):
            suffix = rf"\(\pm {sd:.2f}\)"
            cell += "{" + suffix + "}" if grouped else suffix
        cells.append(cell)
    return cells
