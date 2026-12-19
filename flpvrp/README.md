# Instructions

This part of the repo implements code related to the **value of location allocation decision ablation study** from our paper. Please refer to the corresponding section in our paper for details on the methodology.

## Step 1: Run Main

Run `main.py` from `flpvrp/` to solve FLP-VRP on benchmark instances of P, T, B and S.

```bash
python main.py --dataset P_prodhon
```

The supported datasets are `P_prodhon`, `T_tuzun`, `B_barreto` and `S_schneider`. We solve the FLP using Gurobi 10.0.3 (MIP gap of 1%, time limit of 3600 seconds and seed 0) and the CVRPs using VROOM (5 seconds per depot).

**Expected outputs:**
- `results/solutions_flpvrp/<DATASET>/lp_results.xlsx` - Excel results
- `results/solutions_flpvrp/<DATASET>/` - JSON solution files for each instance

## Step 2: Generate Comparison Tables

Run `generate_tables.py` to create instance-wise comparisons:

```bash
python generate_tables.py --dataset P_prodhon
```

Please ensure that you have run NEO-DS on the corresponding benchmark. The instance-wise comparison uses seed 0. We also report statistics using the average over five NEO-DS runs.

**Expected outputs:**
- `surrogate_analysis.csv` - Numerical comparison data
- `surrogate_analysis.json` - Summary statistics
- `table_value_loc_alloc_instances.tex` - Instance-wise LaTeX table (presented in paper)

For T, B and S the output filenames have the suffix `_T`, `_B` and `_S` respectively.

## Step 3: Visualizations

Run `plot_comparison.py` for instance-level visual comparisons:

```bash
python plot_comparison.py
```

**Before running**:
- **Requires TeXLive** (or similar LaTeX distribution) for rendering

**Expected outputs:**
- `{instance}_FLPvsNEO_2x2.pdf` - 2×2 panel plots comparing FLP-VRP and NEO-DS solutions (presented in the paper)
