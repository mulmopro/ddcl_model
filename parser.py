import argparse
from pathlib import Path

import torch


def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ("yes", "true", "t", "y", "1"):
        return True
    if v.lower() in ("no", "false", "f", "n", "0"):
        return False
    raise argparse.ArgumentTypeError("Boolean value expected.")


def parse_csv(value):
    if value is None:
        return []
    return [item.strip() for item in value.split(",") if item.strip()]


def parse_args():
    parser = argparse.ArgumentParser(description="Train or evaluate the DDCL fracture model.")

    # Workflow
    parser.add_argument(
        "--mode",
        default="train",
        choices=("train", "eval_drp", "eval_drp_sweep", "eval_pysimfrac"),
        help="Train DDCL, evaluate a checkpoint on DRP or pySimFrac, or evaluate a checkpoint directory on DRP.",
    )

    # Data
    parser.add_argument("--num_batches", default=1, type=int)

    parser.add_argument(
        "--dataset_root",
        default="smartFRACs",
        type=str,
        help="Root HF dataset folder. It must contain train/ and test/.",
    )

    # Kept for compatibility with old scripts.
    # In the new HF layout, this should point to the same folder as dataset_root.
    parser.add_argument(
        "--data_folder",
        default=None,
        type=str,
        help="Backward-compatible alias for dataset_root.",
    )

    parser.add_argument(
        "--training_sources",
        default="pysimfrac,simple_geometries",
        type=str,
        help="Comma-separated subset of: pysimfrac,synfrac,simple_geometries.",
    )

    parser.add_argument(
        "--test_sources",
        default="DRP,HYDROSHARE",
        type=str,
        help="Comma-separated subset of open-source test folders: DRP,HYDROSHARE.",
    )

    parser.add_argument(
        "--open_source_ids",
        default="",
        type=str,
        help="Optional comma-separated open-source ids to test, e.g. 49,195,314.",
    )

    parser.add_argument(
        "--pysimfrac_selection",
        default="all",
        choices=("selected", "all"),
        help="Use selected ids or all HF train/pysimfrac fractures.",
    )

    parser.add_argument(
        "--pysimfrac_ids_file",
        default=None,
        type=str,
        help="Optional allow-list for pysimfrac when pysimfrac_selection=selected.",
    )

    parser.add_argument(
        "--synfrac_selection",
        default="all",
        choices=("selected", "all"),
        help="Selection strategy for synfrac fractures.",
    )

    parser.add_argument(
        "--selected_synfrac_ids",
        default="",
        type=str,
        help="Optional comma-separated synfrac ids when synfrac_selection=selected.",
    )

    parser.add_argument(
        "--synthetic_ids_file",
        default=None,
        type=str,
        help="Optional allow-list for train/simple_geometries.",
    )

    parser.add_argument("--pysimfrac_min_id", default=1, type=int)
    parser.add_argument("--pysimfrac_max_id", default=799, type=int)
    parser.add_argument("--synfrac_min_id", default=901, type=int)
    parser.add_argument("--synfrac_max_id", default=None, type=int)

    parser.add_argument("--num_workers", default=4, type=int)
    parser.add_argument("--seed", default=101, type=int)
    parser.add_argument("--shuffle_train", default=True, type=str2bool)

    parser.add_argument("--pad_training", default=False, type=str2bool)
    parser.add_argument("--pad_test", default=True, type=str2bool)

    # Geometry / physics
    parser.add_argument("--aperture_value", default=50e-6, type=float)
    parser.add_argument("--aperture_cells", default=15, type=float)
    parser.add_argument("--domain_size_x", default=128, type=int)
    parser.add_argument("--domain_size_y", default=512, type=int)
    parser.add_argument("--max_aperture", default=0.00012, type=float)
    parser.add_argument("--max_top", default=35, type=float)
    parser.add_argument("--conversion", default=1.0, type=float)

    # Optimization
    parser.add_argument("--checkpoint_path", default=None, type=str)
    parser.add_argument("--checkpoint_dir", default=None, type=str)
    parser.add_argument("--lr", default=1e-4, type=float)
    parser.add_argument("--grad_clip", default=None, type=float)
    parser.add_argument("--accum_grads", default=1, type=int)
    parser.add_argument("--accum_grad", default=10, type=int)
    parser.add_argument("--max_epochs", default=30, type=int)
    parser.add_argument("--max_steps", default=-1, type=int)
    parser.add_argument("--checkpoint_every_n_epochs", default=1, type=int)
    parser.add_argument("--checkpoint_every_n_train_steps", default=0, type=int)
    parser.add_argument("--save_top_k", default=-1, type=int)
    parser.add_argument("--loss_mean_weight", default=1.0, type=float)
    parser.add_argument("--loss_field_weight", default=1.0, type=float)

    # Architecture
    parser.add_argument("--num_scales", default=4, type=int)
    parser.add_argument("--num_features", default=2, type=int)
    parser.add_argument("--num_filters", default=8, type=int)
    parser.add_argument("--f_mult", default=2, type=int)
    parser.add_argument("--num_layers", default=6, type=int)

    parser.add_argument(
        "--padding_mode",
        default="zeros",
        choices=("circular", "reflect", "zeros"),
    )

    parser.add_argument(
        "--norm_type",
        default="instance",
        choices=("instance", "batch", "none"),
    )

    parser.add_argument(
        "--activation",
        default="celu",
        choices=("celu", "relu"),
    )

    # Runtime / logging
    parser.add_argument("--gpu", default=None, type=int)
    parser.add_argument("--notes", default="None", type=str)
    parser.add_argument("--experiment_root", default="experiments", type=str)
    parser.add_argument("--run_name", default=None, type=str)
    parser.add_argument("--drp_eval_root", default="drp_evaluations", type=str)
    parser.add_argument("--pysimfrac_eval_root", default="pysimfrac_evaluations", type=str)
    args = parser.parse_args()

    dataset_root = Path(args.data_folder or args.dataset_root)

    domain_size = [args.domain_size_x, args.domain_size_y]
    training_sources = parse_csv(args.training_sources)
    test_sources = parse_csv(args.test_sources)
    selected_synfrac_ids = [int(v) for v in parse_csv(args.selected_synfrac_ids)]
    open_source_ids = [int(v) for v in parse_csv(args.open_source_ids)]
    open_source_ids = open_source_ids if open_source_ids else None

    if torch.cuda.is_available():
        gpu = args.gpu if args.gpu is not None else torch.cuda.current_device()
        device = f"cuda:{gpu}"
        if args.mode == "train":
            print(f"Using GPU ID: {gpu}")
    else:
        device = "cpu"
        if args.mode == "train":
            print("CUDA is not available.")

    data_config = dict(
        num_batches=args.num_batches,

        # New HF layout
        dataset_root=str(dataset_root),

        # Kept for compatibility with older code that reads data_folder.
        data_folder=str(dataset_root),

        # Useful aliases, also for compatibility.
        synthetic_folder=str(dataset_root / "train" / "simple_geometries"),
        DRP_folder=str(dataset_root / "test" / "open-source" / "DRP"),

        training_sources=training_sources,
        test_sources=test_sources,
        open_source_ids=open_source_ids,

        pysimfrac_selection=args.pysimfrac_selection,
        pysimfrac_ids_file=args.pysimfrac_ids_file,
        synfrac_selection=args.synfrac_selection,
        selected_synfrac_ids=selected_synfrac_ids,
        synthetic_ids_file=args.synthetic_ids_file,

        pysimfrac_min_id=args.pysimfrac_min_id,
        pysimfrac_max_id=args.pysimfrac_max_id,
        synfrac_min_id=args.synfrac_min_id,
        synfrac_max_id=args.synfrac_max_id,

        num_workers=args.num_workers,
        aperture_value=args.aperture_value,
        aperture_cells=args.aperture_cells,
        domain_size=domain_size,
        domain_size_x=args.domain_size_x,
        domain_size_y=args.domain_size_y,
        device=device,
        seed=args.seed,
        max_aperture=args.max_aperture,
        max_top=args.max_top,
        shuffle_train=args.shuffle_train,
        num_scales=args.num_scales,
        pad_training=args.pad_training,
        pad_test=args.pad_test,
        conversion=args.conversion,
        test=args.mode != "train",
    )

    model_config = dict(
        checkpoint_path=args.checkpoint_path,
        checkpoint_dir=args.checkpoint_dir,
        lr=args.lr,
        accum_grads=args.accum_grads,
        grad_clip=args.grad_clip,
        accum_grad=args.accum_grad,
        notes=args.notes,
        max_epochs=args.max_epochs,
        max_steps=args.max_steps,
        checkpoint_every_n_epochs=args.checkpoint_every_n_epochs,
        checkpoint_every_n_train_steps=args.checkpoint_every_n_train_steps,
        save_top_k=args.save_top_k,
        loss_mean_weight=args.loss_mean_weight,
        loss_field_weight=args.loss_field_weight,
        num_scales=args.num_scales,
        num_features=args.num_features,
        num_filters=args.num_filters,
        f_mult=args.f_mult,
        num_layers=args.num_layers,
        padding_mode=args.padding_mode,
        norm_type=args.norm_type,
        activation=args.activation,
        mode=args.mode,
        experiment_root=args.experiment_root,
        run_name=args.run_name,
        drp_eval_root=args.drp_eval_root,
        pysimfrac_eval_root=args.pysimfrac_eval_root,
    )

    return data_config, model_config

