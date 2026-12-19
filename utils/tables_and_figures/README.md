# Instructions

This part of the repo contains code to generate all plots and figures presented in our paper.

## Prerequisites

- Ensure you have run NEO-DS on all benchmarks and NEO-GT on the Prodhon benchmark using 5 runs per instance.
- A LaTeX distribution (e.g., TeX Live) is required for generating figures with LaTeX-rendered text.

## Comparison with Baselines

For each benchmark folder (`barretto`, `prodhon`, `schneider`, `tuzun`), run:

```bash
python baselines_table.py
python baselines_ecdf.py
```

For T and B, a CSV of instance averages can replace the Excel results:

```bash
python baselines_table.py --results path/to/results.csv
python baselines_ecdf.py
```

The CSV columns are `Instance`, `gap`, `T_LA`, and `T_total`, with optional `gap_std`, `T_LA_std`, and `T_total_std`. Gaps are percentages and times are seconds. An optional `Average` row provides the benchmark average.

## Ablation Studies

| Ablation | Folder | Script |
|----------|--------|--------|
| Effect of problem size | `schneider` | `baselines_ecdf.py` |
| Effect of sample size | `prodhon` | `ablation_samplesize.py` |
| Effect of routing solver | `prodhon` | `ablation_solvers.py` |
| Effect of neural network architecture | `prodhon` | `ablation_neods_neogt.py` |
| Effect of target normalization | `prodhon` | `ablation_norm_compare.py` |
| Effect of offline training on total computational time | `prodhon` | `cost_recovery.py` |
| Effect of latent dimension and number of hidden units | `prodhon` | `ablation_model_size.py` |
| Effect of the solver used to generate training labels | `prodhon` | `ablation_solver_labels.py` |

Run `cost_recovery.py` after `baselines_table.py` in `prodhon`. Run `ablation_solvers.py`, `ablation_neods_neogt.py` and `ablation_norm_compare.py` from the directory containing `NEO-LRP/`.

Run the following from `prodhon` with the saved ablation results:

```bash
python ablation_model_size.py path/to/model_size.csv
python ablation_solver_labels.py --results path/to/solver_labels.csv
```

For `ablation_model_size.py`, the CSV contains `latent_dimension`, `rho_width`, `instance`, `n_runs`, `e_pred_pct_mean` and `gap_bks_pct_mean`. Include the 30 Prodhon instances for both sweeps over 2, 6, 8 and 16, fixing the other hyperparameter at 6. Each row contains an instance average over five runs. Use the default NEO-DS results for (6, 6). Use `Prediction_gap_abs` and `Optimization_gap_signed` from the Excel results for `e_pred_pct_mean` and `gap_bks_pct_mean` respectively.

For `ablation_solver_labels.py`, the CSV contains `instance`, `baseline_gap_bks_pct`, `gap_bks_pct`, `objective`, and `bks` for the 30 Prodhon instances. The baseline uses heuristic training labels. The comparison uses VRPSolverEasy training labels. Match the Excel files by `Instance` and use `Optimization_gap_signed` from both files with `LRP_total_actual` and `BKS` from the comparison file. Both gaps are percentages. Paired label costs and solve times are read from `training/data/labels/` by default, or from `--data`. Only instances with both VROOM and VRPSolverEasy scaled labels are included.

Result files and generated figures and tables are kept locally and are not tracked in Git.

The saved model trained with VRPSolverEasy labels is in `trained_models/deepsets/scaled/solver_labels/vrpsolvereasy`. From the repository root, run:

```bash
python neo-lrp/run.py --dataset P_prodhon --normalization cost_over_fi --N 110000 --solver vroom --num_runs 5 --model_dir trained_models/deepsets/scaled/solver_labels/vrpsolvereasy --output_dir output/solver_labels
```

This selects the model trained with VRPSolverEasy labels and keeps VROOM for final routing.

For the model-size ablation, specify the corresponding model directory using `--model_dir` (e.g., `trained_models/deepsets/scaled/model_size/latent_02_rho_06`) and a separate `--output_dir` for each configuration.
