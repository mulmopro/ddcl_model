import json
import os
import shutil
from glob import glob as gb
from pathlib import Path

import torch
from pytorch_lightning import Trainer
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import TensorBoardLogger

from dataloader import dataloader_DRP, dataloader_pca
from parser import parse_args
from src.lightning_model import DPmodel


def sanitize_run_name(run_name):
    if run_name is None:
        return None
    keep = []
    for char in run_name:
        keep.append(char if char.isalnum() or char in ("-", "_") else "_")
    return "".join(keep)


def resolve_checkpoint_path(model_config):
    if model_config.get("checkpoint_path"):
        return model_config["checkpoint_path"]
    checkpoint_dir = model_config.get("checkpoint_dir")
    if checkpoint_dir:
        ckpts = sorted(Path(checkpoint_dir).glob("*.ckpt"))
        if not ckpts:
            raise FileNotFoundError(f"No checkpoints found in {checkpoint_dir}")
        return str(ckpts[-1])
    return None


def copy_repro_files(target_dir):
    os.makedirs(target_dir, exist_ok=True)
    for script in gb("*.py"):
        shutil.copy(script, os.path.join(target_dir, os.path.basename(script)))
    if os.path.isdir("src"):
        shutil.copytree("src", os.path.join(target_dir, "src"), dirs_exist_ok=True)


def save_run_config(run_dir, data_config, model_config):
    serializable = {
        "data_config": data_config,
        "model_config": model_config,
    }
    with open(Path(run_dir) / "run_config.json", "w") as file:
        json.dump(serializable, file, indent=2, default=str)


def build_trainer(model_config):
    experiment_root = Path(model_config["experiment_root"])
    experiment_root.mkdir(parents=True, exist_ok=True)
    run_name = sanitize_run_name(model_config.get("run_name"))

    logger = TensorBoardLogger(save_dir=str(experiment_root), name=run_name or "default")
    run_dir = Path(logger.log_dir)

    callbacks = [
        ModelCheckpoint(
            dirpath=str(run_dir / "checkpoints"),
            filename="epoch={epoch:03d}-step={step:07d}",
            monitor=None,
            every_n_epochs=model_config["checkpoint_every_n_epochs"],
            save_on_train_epoch_end=True,
            save_top_k=model_config["save_top_k"],
            auto_insert_metric_name=False,
        )
    ]

    if model_config["checkpoint_every_n_train_steps"] > 0:
        callbacks.append(
            ModelCheckpoint(
                dirpath=str(run_dir / "checkpoints"),
                filename="step={step:07d}",
                monitor=None,
                every_n_train_steps=model_config["checkpoint_every_n_train_steps"],
                save_on_train_epoch_end=False,
                save_top_k=-1,
                auto_insert_metric_name=False,
            )
        )

    trainer = Trainer(
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        max_epochs=model_config["max_epochs"],
        max_steps=model_config["max_steps"],
        log_every_n_steps=1,
        callbacks=callbacks,
        accumulate_grad_batches=model_config["accum_grads"],
        logger=logger,
        default_root_dir=str(run_dir),
    )
    return trainer, run_dir


def load_model_for_eval(data_config, model_config, checkpoint_path):
    model = DPmodel(data_config, model_config)
    state = torch.load(checkpoint_path, map_location="cpu")
    if "state_dict" in state:
        model.load_state_dict(state["state_dict"], strict=True)
    else:
        model.load_state_dict(state, strict=True)
    model.to(data_config["device"])
    model.eval()
    return model


def run_train(data_config, model_config):
    train_loader = dataloader_pca(
        data_config,
        num_workers=data_config["num_workers"],
        batch_size=data_config["num_batches"],
    )
    model = DPmodel(data_config, model_config)
    trainer, run_dir = build_trainer(model_config)
    copy_repro_files(run_dir / "source_snapshot")
    save_run_config(run_dir, data_config, model_config)

    checkpoint_path = resolve_checkpoint_path(model_config)
    print(f"Training run directory: {run_dir}")
    trainer.fit(model, train_dataloaders=train_loader, ckpt_path=checkpoint_path)


def evaluate_checkpoint_on_drp(data_config, model_config, checkpoint_path):
    drp_loader = dataloader_DRP(
        data_config,
        num_workers=data_config["num_workers"],
        batch_size=1,
    )
    print(
        f"Evaluating {len(drp_loader)} DRP fractures on {data_config['device']} "
        f"with {Path(checkpoint_path).name}",
        flush=True,
    )
    model = load_model_for_eval(data_config, model_config, checkpoint_path)

    ckpt_name = Path(checkpoint_path).stem
    eval_root = Path(model_config["drp_eval_root"])
    run_name = sanitize_run_name(model_config.get("run_name")) or Path(checkpoint_path).parent.parent.name
    out_dir = eval_root / run_name / ckpt_name
    out_dir.mkdir(parents=True, exist_ok=True)

    model.test_DRP(drp_loader, str(out_dir))
    print(f"Saved DDCL and LCL reports to {out_dir}")

def evaluate_checkpoint_on_pysimfrac(data_config, model_config, checkpoint_path):
    eval_data_config = dict(data_config)
    eval_data_config["training_sources"] = ["pysimfrac"]
    eval_data_config["pysimfrac_selection"] = "all"
    eval_data_config["shuffle_train"] = False
    pysimfrac_loader = dataloader_pca(
        eval_data_config,
        num_workers=eval_data_config["num_workers"],
        batch_size=1,
    )
    print(
        f"Evaluating {len(pysimfrac_loader)} pySimFrac fractures on {eval_data_config['device']} "
        f"with {Path(checkpoint_path).name}",
        flush=True,
    )
    model = load_model_for_eval(eval_data_config, model_config, checkpoint_path)
    ckpt_name = Path(checkpoint_path).stem
    eval_root = Path(model_config["pysimfrac_eval_root"])
    run_name = sanitize_run_name(model_config.get("run_name")) or Path(checkpoint_path).parent.parent.name
    out_dir = eval_root / run_name / ckpt_name
    out_dir.mkdir(parents=True, exist_ok=True)
    model.test_DRP(pysimfrac_loader, str(out_dir))
    print(f"Saved DDCL and LCL reports to {out_dir}")


def run_eval_drp(data_config, model_config):
    checkpoint_path = resolve_checkpoint_path(model_config)
    if checkpoint_path is None:
        raise ValueError("Provide --checkpoint_path or --checkpoint_dir for eval_drp.")
    evaluate_checkpoint_on_drp(data_config, model_config, checkpoint_path)


def run_eval_drp_sweep(data_config, model_config):
    checkpoint_dir = model_config.get("checkpoint_dir")
    if not checkpoint_dir:
        raise ValueError("Provide --checkpoint_dir for eval_drp_sweep.")

    checkpoint_paths = sorted(Path(checkpoint_dir).glob("*.ckpt"))
    if not checkpoint_paths:
        raise FileNotFoundError(f"No checkpoints found in {checkpoint_dir}")

    for checkpoint_path in checkpoint_paths:
        evaluate_checkpoint_on_drp(data_config, model_config, str(checkpoint_path))


def run_eval_pysimfrac(data_config, model_config):
    checkpoint_path = resolve_checkpoint_path(model_config)
    if checkpoint_path is None:
        raise ValueError("Provide --checkpoint_path or --checkpoint_dir for eval_pysimfrac.")
    evaluate_checkpoint_on_pysimfrac(data_config, model_config, checkpoint_path)



def main():
    data_config, model_config = parse_args()
    mode = model_config["mode"]

    if mode == "train":
        run_train(data_config, model_config)
    elif mode == "eval_drp":
        run_eval_drp(data_config, model_config)
    elif mode == "eval_drp_sweep":
        run_eval_drp_sweep(data_config, model_config)
    elif mode == "eval_pysimfrac":
        run_eval_pysimfrac(data_config, model_config)
    else:
        raise ValueError(f"Unsupported mode: {mode}")


if __name__ == "__main__":
    main()
