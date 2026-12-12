# Differentiable Darcy Solver Enables a General Permeability Model for Rough Fractures

Code for training and evaluating the Differentiable Darcy Cubic Law (DDCL) model. Evaluation compares DDCL with the local cubic law (LCL) and lattice Boltzmann (LBM) reference results.

## Installation

The cluster checkout uses Python 3.12 and PyTorch 2.5.1 with CUDA 12.4. The Julia available on the cluster login node is 1.8.5.

```bash
conda create -n ddcl python=3.12
conda activate ddcl
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install numpy pytorch-lightning==2.6.6 tensorboard huggingface_hub julia==0.6.2
```

Install Julia and make sure `julia` is on your `PATH`. From the activated environment, run the following in the Julia REPL to install the solver dependencies and configure PyCall to use the same Python environment.

```julia
using Pkg
ENV["PYTHON"] = Sys.which("python")
Pkg.add(["PyCall", "DPFEHM", "Zygote"])
Pkg.build("PyCall")
```

## Dataset

Use an existing local copy of [DDCL_dataset on Hugging Face](https://huggingface.co/datasets/smartFRACs/DDCL_dataset), or download just the subset you need. The full dataset is approximately 190 GB.

```python
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="smartFRACs/DDCL_dataset",
    repo_type="dataset",
    allow_patterns=["test/open-source/**"],
    local_dir="smartFRACs",
)
```

Use `test/pysimfrac/**` for pySimFrac evaluation, or `train/**` for training.

## Training

```bash
python ddcl_model.py --mode train --dataset_root ./smartFRACs
```

By default, training reads `train/pysimfrac` and `train/simple_geometries`. Checkpoints and run configurations are saved under `experiments/`.

## Evaluation

```bash
python ddcl_model.py --mode eval_drp --dataset_root ./smartFRACs --checkpoint_path /path/to/model.ckpt --padding_mode circular
python ddcl_model.py --mode eval_pysimfrac --dataset_root ./smartFRACs --checkpoint_path /path/to/model.ckpt --padding_mode circular
```



