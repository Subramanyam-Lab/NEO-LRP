# Neural Embedded Optimization for Location-Routing Problems

[![arXiv](https://img.shields.io/badge/arXiv-2412.05665-b31b1b.svg)](https://arxiv.org/abs/2412.05665)
[![IISE preliminary](https://img.shields.io/badge/Preliminary-Paper-blue.svg)](https://drive.google.com/file/d/12TlysoLStWExp3q76sj4FWRbQJpa7LKM/view)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.11-blue.svg)]()

This repository contains the implementation, datasets, pre-trained models, and training data for the Neural Embedded Optimization approach for solving Location-Routing Problems. We provide everything needed to reproduce our results: benchmark instances, pre-trained neural networks, data sampling and label generation scripts, and training code. The original Graph Transformer related code was contributed by [Doyoung](https://github.com/2dozero) ([#8](https://github.com/Subramanyam-Lab/NEO-LRP/pull/8), [#10](https://github.com/Subramanyam-Lab/NEO-LRP/pull/10)) and [Dr. Kwon](https://github.com/chkwon) ([#9](https://github.com/Subramanyam-Lab/NEO-LRP/pull/9)), later restructured and integrated.

**Naming Convention:** We refer to our approach as **NEO-LRP**. In the paper and codebase:
- **NEO-DS** = NEO-LRP using DeepSets surrogate
- **NEO-GT** = NEO-LRP using Graph Transformer surrogate

## Table of Contents
- [Repository Structure](#repository-structure)
- [Installation](#installation)
- [Running NEO-LRP](#running-neo-lrp)
- [Training Neural Networks](#training-neural-networks)
- [Ablation Studies](#ablation-studies)
- [Generating Figures and Tables](#generating-figures-and-tables)
- [Citation](#citation)

---

## Repository Structure

```
NEO-LRP/
├── benchmark_instances/            # Benchmark datasets (compressed)
│   ├── B_barreto.tar.gz            # Barreto benchmark (12 instances)
│   ├── P_prodhon.tar.gz            # Prodhon benchmark (30 instances)
│   ├── S_schneider.tar.gz          # Schneider benchmark (203 instances)
│   └── T_tuzun.tar.gz              # Tuzun benchmark (36 instances)
│
├── trained_models/                 # Pre-trained neural networks
│   ├── deepsets/
│   │   ├── scaled/                 # For P_prodhon, S_schneider
│   │   │   ├── phi/
│   │   │   └── rho/
│   │   └── unscaled/               # For T_tuzun, B_barreto
│   │       ├── phi/
│   │       └── rho/
│   └── graph_transformer/
│       └── scaled/
│
├── neo-lrp/                        # Main NEO-LRP implementation
│   ├── run.py                      # Main runner script
│   ├── combine_results.py          # Combine array job Excel files
│   ├── verify_solutions.py         # Verify solution correctness
│   ├── submit.sh                   # SLURM/bash submission script
│   ├── configs/                    # Dataset configs and BKS values
│   │   ├── {P_prodhon,S_schneider,T_tuzun,B_barreto}.json
│   │   ├── schneider_instances.txt
│   │   └── BKS/                    # Best Known Solutions (from the literature)
│   └── core/                       # Core modules
│       ├── dataparse.py            # Data parsing utilities
│       ├── lrp_model.py            # Neural embedded LRP model
│       ├── network_ds.py           # DeepSets network wrapper
│       ├── network_gt.py           # Graph Transformer network wrapper
│       └── solver.py               # CVRP solvers (VROOM, ORTools, VRPSolverEasy)
│
├── training/                       # Training pipeline (see training/README.md)
│   ├── data/                       # Pre-sampled training data
│   ├── sampling/                   # CVRP instance generation (GVS sampling)
│   ├── labeling/                   # Label generation using VROOM
│   └── scripts/                    # Training scripts
│       ├── train_deepsets/
│       └── train_graph_transformer/
│
├── flpvrp/                         # FLP-VRP ablation study (see flpvrp/README.md)
│
└── utils/
    └── tables_and_figures/         # Generate paper figures (see its README.md)
```

---

## Installation

1. **Clone the Repository**
```bash
git clone https://github.com/Subramanyam-Lab/NEO-LRP.git
cd NEO-LRP
git lfs install
git lfs pull
```

2. **Extract Benchmark Instances**
```bash
cd benchmark_instances
tar -xzf B_barreto.tar.gz
tar -xzf P_prodhon.tar.gz
tar -xzf S_schneider.tar.gz
tar -xzf T_tuzun.tar.gz
cd ..
```

3. **Create Conda Environment**
```bash
conda create --name neolrp python=3.11
conda activate neolrp
pip install -r requirements.txt
```
> **Some Notes**
> - For macOS users: If you encounter version conflicts, some packages (like `torch` and `ortools`) have different available versions on macOS vs Linux. Use `python -m pip install -r requirements.txt` to ensure packages install to the correct environment.
> - In our current implementation we use [Gurobi-ML](https://gurobi-machinelearning.readthedocs.io/en/stable/) package to write the neural network constraints and solve the model using Gurobi and so a license is required and you can get one from [Gurobi Academic Program](https://www.gurobi.com/academia/academic-program-and-licenses/).

---

## Running NEO-LRP

### Arguments

| Argument | Options | Description |
|----------|---------|-------------|
| `--dataset` | `P_prodhon`, `S_schneider`, `T_tuzun`, `B_barreto` | Benchmark dataset |
| `--normalization` | `raw`, `minmax`, `cost_over_fi`, `cost_over_fi_minmax` | Use model trained with this target normalization |
| `--N` | Positive integer | Training sample count in the model filename |
| `--solver` | `vroom`, `ortools`, `vrpeasy` | VRP solver for generating final routes |
| `--model_type` | `deepsets`, `graph_transformer` | Trained neural network architecture |
| `--model_dir` | (optional) | DeepSets model directory containing `phi` and `rho` |
| `--num_runs` | Integer >= 1 | Number of runs per instance (we use 5 runs with solver seeds 0-4) |
| `--instance` | (optional) | Single instance filename |
| `--output_dir` | (optional) | Directory for saving results (default: `output`) |

If using `--solver vrpeasy`, you need to install [VRPSolverEasy](https://github.com/inria-UFF/VRPSolverEasy) separately.

### Using Python

```bash
cd neo-lrp

# All instances in a dataset
python run.py --dataset P_prodhon --normalization cost_over_fi --N 110000 --solver vroom --model_type deepsets --num_runs 5

# Single instance
python run.py --dataset S_schneider --instance 100-5-1c.json --normalization cost_over_fi --N 110000 --solver vroom --model_type deepsets --num_runs 1
```

### Using Bash

Edit `submit.sh` to set `BASE_DIR` and conda environment, then remove or comment out `#SBATCH` lines:

```bash
cd neo-lrp
bash submit.sh P_prodhon cost_over_fi 110000 vroom deepsets 5
```

### Using SLURM

```bash
cd neo-lrp

# Edit submit.sh: set BASE_DIR and conda environment

# DeepSets on Prodhon
sbatch --job-name=prodhon_ds submit.sh P_prodhon cost_over_fi 110000 vroom deepsets 5

# Graph Transformer on Prodhon
sbatch --job-name=prodhon_gt submit.sh P_prodhon cost_over_fi 110000 vroom graph_transformer 5

# Array jobs for large datasets (e.g., Schneider)
python -c 'import json; print(*json.load(open("configs/BKS/S_schneider.json")), sep="\n")' > schneider_instances.txt
sbatch --job-name=schneider_ds --array=1-202 submit.sh S_schneider cost_over_fi 110000 vroom deepsets 5 schneider_instances.txt
```

### Output

Results are saved to `neo-lrp/output/<DATASET>/`:
- **Solution JSONs**: `<model_type>_<solver>_<normalization>_<N>/<instance>/run_<i>.json`
- **Excel summary**: `<DATASET>_<model_type>_<N>_<normalization>_<solver>.xlsx`

### Utilities

**Combine array job results:**
```bash
python combine_results.py --dataset S_schneider --normalization cost_over_fi --N 110000 --solver vroom --model_type deepsets --instances_file schneider_instances.txt --delete_temp
```

**Verify solutions:**
```bash
python verify_solutions.py --dataset P_prodhon --model_type deepsets --solver vroom --normalization cost_over_fi --N 110000
```

---

## Training Neural Networks

For training new models from scratch, see [`training/README.md`](training/README.md).

The training pipeline consists of:
1. **Data Sampling** - Generate synthetic CVRP instances (GVS sampling)
2. **Label Generation** - Solve instances using VROOM to obtain routing cost labels
3. **Model Training** - Train DeepSets or Graph Transformer architectures

Pre-trained models and pre-sampled data are provided.

---

## Ablation Studies

### Value of Location Allocation Decisions (FLP-VRP Comparison)

See [`flpvrp/README.md`](flpvrp/README.md) for instructions on running the FLP-VRP ablation study.

### Other Ablation Studies

After running NEO-LRP on all benchmarks, ablation study results can be generated using scripts in `utils/tables_and_figures/prodhon/`:

| Ablation | Script |
|----------|--------|
| Effect of sample size | `ablation_samplesize.py` |
| Effect of routing solver | `ablation_solvers.py` |
| Effect of neural network architecture | `ablation_neods_neogt.py` |
| Effect of target normalization | `ablation_norm_compare.py` |

---

## Generating Figures and Tables

After running NEO-LRP on all benchmarks, see [`utils/tables_and_figures/README.md`](utils/tables_and_figures/README.md) for instructions on generating all figures and tables presented in the paper.

---

## Running on Your Own Instances

> [!TIP]
> You can directly apply our pre-trained models to new LRP instances **without retraining**.

1. **Determine your problem type:**
   - **Scaled**: Distances = `ceil(100 * euclidean)`, fixed route cost = 1000 → use `scaled` models
   - **Unscaled**: Float distances, fixed route cost = 10 for T_tuzun and 0 for B_barreto → use `unscaled` models

2. **Add your benchmark:** Place instances in `benchmark_instances/H_hypothetical/`, create config in `neo-lrp/configs/H_hypothetical.json` (copy existing), optionally add BKS to `neo-lrp/configs/BKS/`

3. **Run:**
   ```bash
   python run.py --dataset H_hypothetical --normalization cost_over_fi --N 110000 --solver vroom --model_type deepsets --num_runs 1
   ```
   The code automatically selects scaled/unscaled models based on your config.

---

## Citation

If you find this repository helpful, use our pre-trained models, code, or training data in your research, or work on similar problems, we would appreciate a citation to our papers:

```bibtex
@article{kaleem2026neolrp,
      title={Neural Embedded Mixed-Integer Optimization for Location-Routing Problems}, 
      author={Waquar Kaleem and Doyoung Lee and Changhyun Kwon and Anirudh Subramanyam},
      year={2026},
      eprint={2412.05665},
      archivePrefix={arXiv},
      url={https://arxiv.org/abs/2412.05665}, 
}

@inproceedings{kaleem2024neuraliise,
  title={Neural Embedded Optimization for Integrated Location and Routing Problems},
  author={Kaleem, Waquar and Ayala, Harshita and Subramanyam, Anirudh},
  booktitle={IISE Annual Conference. Proceedings},
  pages={1--6},
  year={2024},
  organization={Institute of Industrial and Systems Engineers (IISE)}
}
```

If you find this work useful, consider giving the repository a ⭐!

For questions and support, please open an issue in the repository.
