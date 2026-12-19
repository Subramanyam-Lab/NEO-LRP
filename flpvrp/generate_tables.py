"""
Generates instance-wise comparison tables (CSV and LaTeX) between FLP-VRP and NEO-DS solutions.
Analyzes opened depots, facility costs, routing costs, and customer allocations
across benchmark instances.
"""

import argparse
import json
import math
from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--dataset", default="P_prodhon", choices=["P_prodhon", "T_tuzun", "B_barreto", "S_schneider"])
dataset = parser.parse_args().dataset
DIR_FLP = ROOT / "flpvrp" / "results" / "solutions_flpvrp" / dataset
DIR_NEO = ROOT / "neo-lrp" / "output" / dataset / "deepsets_vroom_cost_over_fi_110000"
instances = json.loads((ROOT / "neo-lrp" / "configs" / "BKS" / f"{dataset}.json").read_text())
n_runs = 5 if any(DIR_NEO.glob("*/run_[2-5].json")) else 1

suffix = "" if dataset == "P_prodhon" else f"_{dataset[0]}"
OUT_CSV = f"surrogate_analysis{suffix}.csv"
OUT_LATEX_INSTANCES_TXT = f"table_value_loc_alloc_instances{suffix}.tex"


def summary(rows, column):
    d = np.array([r["flp_objective"] - r[column] for r in rows])
    reductions = 100 * d / np.array([r["flp_objective"] for r in rows])
    wins, losses = int((d > 1e-8).sum()), int((d < -1e-8).sum())
    n = wins + losses
    p = min(1.0, 2 * sum(math.comb(n, k) for k in range(min(wins, losses) + 1)) / 2**n)
    rng = np.random.default_rng(42)
    means = np.concatenate([rng.choice(reductions, (10000, len(d))).mean(axis=1) for _ in range(10)])
    return dict(instances=len(rows), neo_wins=wins, ties=len(rows) - n, flp_wins=losses,
                mean_relative_reduction_pct=float(reductions.mean()),
                median_relative_reduction_pct=float(np.median(reductions)),
                mean_reduction_ci95_pct=np.percentile(means, [2.5, 97.5]).tolist(),
                bootstrap_seed=42, bootstrap_samples=len(means), sign_test_p_value=p)


def binvec_from_opened_indices(opened_indices, n_candidates):
    vec = [0] * n_candidates
    for j in opened_indices:
        if 0 <= j < n_candidates:
            vec[j] = 1
    return vec


def sum_fixed_cost(vec, facility_cost):
    return math.fsum(facility_cost[j] for j, v in enumerate(vec) if v == 1)


def norm_diff_count(vec_a, vec_b, norm="opened"):
    raw = sum(1 for a, b in zip(vec_a, vec_b) if a != b)
    if norm == "opened":
        denom = max(1, sum(vec_a) + sum(vec_b))
        return raw, raw / denom
    denom = len(vec_a)
    return raw, raw / max(1, denom)


def flatten_opened_indices(payload):
    sets = payload.get("sets", {})
    data = payload.get("data", {})
    opened_indices = sets.get("opened_indices", [])
    facility_cost = data.get("facility_cost")
    return opened_indices, facility_cost


def get_assignment_vector(payload):
    sets = payload.get("sets", {})
    assign = sets.get("assign_depot_per_customer")
    return list(assign) if isinstance(assign, (list, tuple)) else None


rows = []
for name in sorted(instances):
    stem = Path(name).stem
    flp = json.loads((DIR_FLP / stem / "FLPVRP" / "run_1.json").read_text())
    vroom = json.loads((DIR_FLP / stem / "VROOM" / "run_1.json").read_text())
    runs = [json.loads((DIR_NEO / stem / f"run_{i + 1}.json").read_text()) for i in range(n_runs)]
    if any(r["instance"] != name for r in [flp, vroom, *runs]):
        raise ValueError(f"Instance mismatch for {name}")
    if flp["gurobi_seed"] != 0 or any(r["gurobi_seed"] != i for i, r in enumerate(runs)):
        raise ValueError(f"Unexpected solver seed for {name}")
    neo = runs[0]

    flp_opened_idx, flp_fac_cost = flatten_opened_indices(flp)
    neo_opened_idx, neo_fac_cost = flatten_opened_indices(neo)

    n_cand = len(flp_fac_cost) if flp_fac_cost else (
        max([*(flp_opened_idx or [0]), *(neo_opened_idx or [0])]) + 1
    )

    flp_vec = binvec_from_opened_indices(flp_opened_idx, n_cand)
    neo_vec = binvec_from_opened_indices(neo_opened_idx, n_cand)

    # opened depots
    dep_flp = sum(flp_vec)
    dep_neo = sum(neo_vec)
    dep_diff = dep_neo - dep_flp

    # S-norm difference
    s_raw, s_norm = norm_diff_count(flp_vec, neo_vec, norm="opened")

    # facility costs
    fac_cost = flp_fac_cost or neo_fac_cost or []
    if fac_cost:
        f_flp = sum_fixed_cost(flp_vec, fac_cost)
        f_neo = sum_fixed_cost(neo_vec, fac_cost)
        f_diff = f_neo - f_flp
    else:
        f_flp = f_neo = f_diff = np.nan

    identical_locations = (flp_vec == neo_vec)

    flp_assign = get_assignment_vector(flp)
    neo_assign = get_assignment_vector(neo)

    alloc_norm_sameS = np.nan
    ident_alloc_sameS = None

    if (flp_assign and neo_assign and len(flp_assign) == len(neo_assign)
            and set(flp_assign) <= set(flp_opened_idx) and set(neo_assign) <= set(neo_opened_idx)):
        n_c = len(flp_assign)
        alloc_count = sum(1 for i in range(n_c) if flp_assign[i] != neo_assign[i])
        alloc_norm = alloc_count / max(1, n_c)
        if identical_locations:
            alloc_norm_sameS = alloc_norm
            ident_alloc_sameS = (alloc_count == 0)
    else:
        raise ValueError(f"Missing or inconsistent assignments for {name}")

    r_flp = vroom["objective"]["routing_total"]
    r_neo = neo["objective"]["vrp_actual"]
    r_diff = r_neo - r_flp
    fo = vroom["objective"]["lrp_total"]
    no = neo["objective"]["lrp_total_actual"]

    rows.append({
        "instance": name,
        "size": n_c,
        "flp_objective": fo,
        "neo_objective": no,
        "relative_reduction_pct": 100 * (fo - no) / fo,

        "OpenDepots_FLPVRP": dep_flp,
        "OpenDepots_NEOLRP": dep_neo,
        "OpenDepots_Diff_NEOLRP_minus_FLPVRP": dep_diff,

        "OpenedSet_DiffNorm": s_norm,

        "FixedFacilityCost_FLPVRP": f_flp,
        "FixedFacilityCost_NEOLRP": f_neo,
        "FixedFacilityCost_Diff_NEOLRP_minus_FLPVRP": f_diff,

        "Routing_FLPVRP": r_flp,
        "Routing_NEOLRP": r_neo,
        "Routing_Diff_NEOLRP_minus_FLPVRP": r_diff,

        "Alloc_DiffNorm_ifSameOpen": alloc_norm_sameS,
        "Identical_Allocation_ifSameOpen": ("" if ident_alloc_sameS is None else bool(ident_alloc_sameS)),
    })

    if n_runs == 5:
        avg = math.fsum(r["objective"]["lrp_total_actual"] for r in runs) / n_runs
        rows[-1].update(neo_five_run_mean=avg, relative_reduction_five_run_pct=100 * (fo - avg) / fo)

stats = {"seed_0": summary(rows, "neo_objective")}
if n_runs == 5:
    stats["five_run_neo_means"] = summary(rows, "neo_five_run_mean")
Path(OUT_CSV).with_suffix(".json").write_text(json.dumps(stats, indent=2) + "\n")

df = pd.DataFrame(rows).sort_values(["size", "instance"])
print(df)

df.to_csv(OUT_CSV, index=False)
print(f"\nWrote {OUT_CSV}")

def yesno(b):
    if b == "": 
        return "—"
    return "Yes" if bool(b) else "No"


def _display_instance_name(name: str):
    base = name
    if base.endswith((".dat", ".json")):
        base = Path(base).stem
    if base.startswith("coord"):
        base = base[len("coord"):]
        if base.startswith("-"):
            base = base[1:]
    return base


def write_instance_table(df: pd.DataFrame, path: str):
    decimals = 2 if dataset in ("T_tuzun", "B_barreto") else 0

    def fmt_i(x): return f"{int(x)}" if pd.notna(x) else ""
    def fmt_cost(x): return f"{x:.{decimals}f}" if pd.notna(x) else ""
    def fmt_f3(x): return f"{x:.3f}" if pd.notna(x) else "—"

    L = []
    L.append(r"\begin{table}")
    L.append(r"\centering")
    L.append(r"\caption{Instance-wise comparison of FLP-VRP and NEO-DS (seed 0) on the $\mathbb{" +
             dataset[0] + r"}$ benchmark. " + "\n" +
             r"For each instance: " + "\n" +
             r"$n^{\text{open}}$ is the number of opened depots; " + "\n" +
             r"$F$ is the total fixed facility cost; " + "\n" +
             r"$R$ is the total routing cost. " + "\n" +
             r"Differences are defined as NEO minus FLP: " + "\n" +
             r"$\Delta n^{\text{open}} = n^{\text{open}}_{\text{NEO}} - n^{\text{open}}_{\text{FLP}}$, " + "\n" +
             r"$\Delta F = F_{\text{NEO}} - F_{\text{FLP}}$, " + "\n" +
             r"$\Delta R = R_{\text{NEO}} - R_{\text{FLP}}$. " + "\n" +
             r"$\|\Delta \mathcal{D}\|_{\text{norm}}$ measures the normalized symmetric difference between opened-depot sets. " + "\n" +
             r"$\|\Delta A\|_{\text{norm}}$ measures the normalized Hamming distance between customer assignments, computed only when both methods open the same depot set.}")
    label_index = len(L)
    L.append(r"\label{tab:flp_vrp" + suffix + "}")
    L.append(r"\scriptsize")
    L.append(r"\setlength{\tabcolsep}{2pt}")

    L.append(r"\begin{tabular}{l r r r  r r r  r r r r  r c}")
    L.append(r"\toprule")

    L.append(
        r"\textbf{Instance} & "
        r"\multicolumn{3}{c}{\textbf{FLP--VRP}} & "
        r"\multicolumn{3}{c}{\textbf{NEO--DS}} & "
        r"\multicolumn{4}{c}{\textbf{Diff.\ (NEO$-$FLP)}} & "
        r"\multicolumn{2}{c}{\textbf{Alloc (same $\mathcal{D}$)}} \\"
    )

    L.append(r"\cmidrule(lr){2-4}")
    L.append(r"\cmidrule(lr){5-7}")
    L.append(r"\cmidrule(lr){8-11}")
    L.append(r"\cmidrule(lr){12-13}")

    L.append(
        r"& $n^{open}$ & $F$ & $R$ & "
        r"$n^{open}$ & $F$ & $R$ & "
        r"$\Delta n^{open}$ & $\Delta F$ & $\Delta R$ & $\|\Delta \mathcal{D}\|_{\text{norm}}$ & "
        r"$\|\Delta A\|_{\text{norm}}$ & Identical \\"
    )
    L.append(r"\midrule")

    header = L.copy()
    for i, (_, r) in enumerate(df.iterrows()):
        if i and i % 36 == 0:
            L.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
            header[label_index] = r"\label{tab:flp_vrp" + suffix + f"_{i // 36 + 1}" + "}"
            L.extend(header)
        inst_clean = _display_instance_name(str(r["instance"]))

        L.append(
            r"%s & %s & %s & %s & %s & %s & %s & %s & %s & %s & %s & %s & %s \\"
            % (
                inst_clean,

                fmt_i(r["OpenDepots_FLPVRP"]),
                fmt_cost(r["FixedFacilityCost_FLPVRP"]),
                fmt_cost(r["Routing_FLPVRP"]),

                fmt_i(r["OpenDepots_NEOLRP"]),
                fmt_cost(r["FixedFacilityCost_NEOLRP"]),
                fmt_cost(r["Routing_NEOLRP"]),

                fmt_i(r["OpenDepots_Diff_NEOLRP_minus_FLPVRP"]),
                fmt_cost(r["FixedFacilityCost_Diff_NEOLRP_minus_FLPVRP"]),
                fmt_cost(r["Routing_Diff_NEOLRP_minus_FLPVRP"]),
                fmt_f3(r["OpenedSet_DiffNorm"]),

                fmt_f3(r["Alloc_DiffNorm_ifSameOpen"]),
                yesno(r["Identical_Allocation_ifSameOpen"]),
            )
        )

    L.append(r"\bottomrule")
    L.append(r"\end{tabular}")
    L.append(r"\end{table}")

    Path(path).write_text("\n".join(L), encoding="utf-8")
    print(f"Wrote instance-wise table to %s" % path)


write_instance_table(df, OUT_LATEX_INSTANCES_TXT)
