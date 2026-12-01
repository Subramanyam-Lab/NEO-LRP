# Instructions

This part of the repo provides a three step pipeline for training neural network models to predict CVRP routing costs:

1. **Data Sampling** - Generate synthetic CVRP instances
2. **Label Generation** - Solve instances to obtain routing costs labels
3. **Model Training**
   - a: DeepSets architecture
   - b: Graph Transformer architecture

---

**Note:** We provide pre-sampled and labeled data in `training/data/`:
- `training/data/original/train_val.txt` - Training and validation instances
- `training/data/original/test.txt` - Test instances

The training scripts use these original data by default. Previous VRPSolverEasy labels are retained in `training/data/original/vrpsolvereasy_scaled/`. Regenerated labeled instances are in `training/data/labels/`, using the label suffixes described below. All instances have VROOM and ORTools labels; scaled VRPSolverEasy labels are included where available.

To use them directly, set up Git LFS and pull the files:
```bash
git lfs install
git lfs pull
```
Then skip to **Step 3** for model training, but you would like to sample and generate the label yourself please procced Step 1 -> 2 -> 3

---

## Step 1: Data Sampling

We adopt the GVS sampling procedure from [Uchoa et al. (2017)](https://www.sciencedirect.com/science/article/pii/S0377221716306270) and [Queiroga et al.](https://openreview.net/pdf?id=yHiMXKN6nTl). The generator code (`sampling/generator.py`) is taken directly from [CVRPLib webpage](http://vrp.galgos.inf.puc-rio.br/index.php/en/updates) and we make very small modifications to it (please see the data sammpling section of our paper). The script `sampling/gvs_sampling.py` generates the bash file `generation.sh` with all instance configurations.

**Run:**
```bash
# 1. Set output_directory in sampling/generator.py to your desired path
# 2. Generate the batch script
cd sampling
python gvs_sampling.py
# 3. Run generation
bash generation.sh
```

---

## Step 2: Label Generation

The label generator uses [VROOM](https://github.com/VROOM-Project/vroom), ORTools, or VRPSolverEasy to compute routing costs for each CVRP instance from Step 1.

For VRPSolverEasy installation, see its [GitHub repository](https://github.com/inria-UFF/VRPSolverEasy).

**Run:**
```bash
cd labeling
python label_generator.py <input_path> --solver <vroom|ortools|vrpsolvereasy> --mode <scaled|unscaled> --output_dir <output_path>
```
Where `<input_path>` is a single `.vrp` file or a directory containing multiple `.vrp` files from Step 1.

- **scaled**: Arc costs `ceil(100 * distance)`, fixed cost of 1000 per route.
- **unscaled**: Labels use floating-point Euclidean distances, with no fixed cost.
- **unscaled with `--fixed_cost 10`**: Same distances, fixed cost of 10 per route.

Use separate output directories for each solver, mode, and fixed-cost setting. Without `--output_dir`, labels are appended to the input files.

Label fields use the suffix `<solver>_<mode>_f<fixed_cost>`, for example `cost_vroom_unscaled_f10`.

For more details on scaled and unscaled, please refer to Section 5 (Experimental Results and Discussion) in our paper.

The default solver is VROOM. Time limits are 10 seconds for VROOM and ORTools, and 3600 seconds for VRPSolverEasy. Change them with `--time_limit`.

After labeling, concatenate files into training and test sets. We use 110K instances for `train_val.txt` and 10K for `test.txt`. The pre-generated data files we provide in `training/data/` follow this split.

---

## Step 3a: Training DeepSets

Training scripts are in `scripts/train_deepsets/`. The training uses [DeepHyper](https://github.com/deephyper/deephyper) for hyperparameter optimization.

**Run:**
```bash
cd scripts/train_deepsets
# 1. Edit submit.sh: set BASE_DIR, conda environment and SLURM parameters (if using SLURM)
# 2. Run training
sbatch submit.sh        # if using SLURM
bash submit.sh          # if running locally (remove #SBATCH lines first)
```

HPO parameters can be modified in `hpo.py`. Training parameters (num_instances, max_evals, normalization_modes) can be adjusted in `submit.sh`.

Trained models are saved to `trained_models/`. We provide our pre-trained DeepSets models in this folder (requires `git lfs pull`).

---

## Step 3b: Training Graph Transformer

Training scripts are in `scripts/train_graph_transformer/`. The majority of this code was written by [Doyoung Lee](https://github.com/2dozero) and edited and formatted by [Waquar Kaleem](https://github.com/theSubsurfaceGuy).

**HPO (uses [Weights & Biases](https://wandb.ai/)):**
```bash
cd scripts/train_graph_transformer
# Edit submit_pretrain.sh: set BASE_DIR, conda env, SLURM params, and WANDB_API_KEY
sbatch submit_pretrain.sh   # if using SLURM
bash submit_pretrain.sh     # if running locally (remove #SBATCH lines first)
```

**Training (after HPO):**
```bash
# Update the best architecture found from HPO in train.py
# Edit submit_train.sh: set BASE_DIR, conda env, SLURM params
sbatch submit_train.sh      # if using SLURM
bash submit_train.sh        # if running locally (remove #SBATCH lines first)
```

Trained models are saved to `trained_models/`. We provide our pre-trained Graph Transformer models in this folder (requires `git lfs pull`).
