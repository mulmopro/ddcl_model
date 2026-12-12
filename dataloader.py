from pathlib import Path
import re

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset


def dataloader_pca(data_config, num_workers=1, batch_size=None):
    batch_size = batch_size or data_config.get("num_batches", 1)

    return DataLoader(
        TrainingFracturesLoader(data_config),
        pin_memory=True,
        shuffle=data_config.get("shuffle_train", True),
        num_workers=num_workers,
        batch_size=batch_size,
    )


def dataloader_DRP_rocks(data_config, num_workers=1, batch_size=None):
    batch_size = batch_size or data_config.get("num_batches", 1)

    return DataLoader(
        OpenSourceFracturesLoader(data_config),
        pin_memory=True,
        shuffle=False,
        num_workers=num_workers,
        batch_size=batch_size,
    )


def dataloader_DRP(data_config, num_workers=1, batch_size=None):
    return dataloader_DRP_rocks(
        data_config,
        num_workers=num_workers,
        batch_size=batch_size,
    )


class BaseFractureLoader(Dataset):
    def __init__(self, data_config):
        self.dataset_root = Path(
            data_config.get("dataset_root")
            or data_config.get("data_folder")
            or "dataset"
        )

        self.seed = data_config.get("seed", None)
        self.test = data_config.get("test", False)
        self.device = data_config.get("device", "cpu")
        self.max_top = data_config["max_top"]
        self.max_aperture = data_config["max_aperture"]
        self.num_scales = data_config.get("num_scales", 4)

        if self.seed:
            torch.manual_seed(self.seed)

    def scale_tensor(self, x, scale_factor=1, mode="nearest"):
        if mode != "nearest":
            raise NotImplementedError("Only nearest mode is implemented.")

        if scale_factor < 1:
            return nn.AvgPool2d(kernel_size=int(1 / scale_factor))(x)

        if scale_factor > 1:
            for _ in range(0, int(np.log2(scale_factor))):
                for ax in range(2, 4):
                    x = x.repeat_interleave(repeats=2, axis=ax)
            return x

        if scale_factor == 1:
            return x

        raise ValueError(f"Scale factor not understood: {scale_factor}")

    def get_masks(self, x, scales):
        masks = [None] * scales
        pooled = [None] * scales

        pooled[0] = (x > 0).float()
        masks[0] = pooled[0].squeeze(0)

        for scale in range(1, scales):
            pooled[scale] = nn.AvgPool2d(kernel_size=2)(pooled[scale - 1])

            denom = pooled[scale].clone()
            denom[denom == 0] = 1e8

            for ax in range(1, 3):
                denom = denom.repeat_interleave(repeats=2, axis=ax)

            masks[scale] = torch.div(pooled[scale - 1], denom)

        return masks[::-1]

    def get_downscaled_list(self, x, num_scales):
        ds_x = [x]

        for _ in range(num_scales - 1):
            ds_x.append(
                self.scale_tensor(
                    ds_x[-1],
                    scale_factor=1 / 2,
                    mode="nearest",
                )
            )

        return ds_x[::-1]

    def pad_to_multiple_periodic(self, tensor, multiple=16):
        if tensor.ndim == 3:
            tensor = tensor.unsqueeze(0)
            added_batch = True
        elif tensor.ndim == 4:
            added_batch = False
        else:
            raise ValueError(
                f"Expected tensor of shape (C,H,W) or (N,C,H,W), got {tensor.shape}"
            )

        _, _, h, w = tensor.shape

        pad_h = (multiple - h % multiple) % multiple
        pad_w = (multiple - w % multiple) % multiple

        if pad_h == 0 and pad_w == 0:
            return tensor.squeeze(0) if added_batch else tensor

        if pad_h > 0:
            top_pad = tensor[:, :, :pad_h // 2, :]
            bottom_pad = tensor[:, :, -((pad_h + 1) // 2):, :]
            tensor = torch.cat([bottom_pad, tensor, top_pad], dim=2)

        if pad_w > 0:
            left_pad = tensor[:, :, :, :pad_w // 2]
            right_pad = tensor[:, :, :, -((pad_w + 1) // 2):]
            tensor = torch.cat([right_pad, tensor, left_pad], dim=3)

        return tensor.squeeze(0) if added_batch else tensor

    def _parse_frac_name(self, folder_name, no_suffix="same"):
        match = re.fullmatch(r"frac_(\d+)(?:_(\d+))?", folder_name)

        if match is None:
            return None

        folder_id = int(match.group(1))

        if match.group(2) is not None:
            frac_id = int(match.group(2))
        elif no_suffix == "zero":
            frac_id = 0
        else:
            frac_id = folder_id

        return folder_id, frac_id

    def _list_frac_dirs(self, root, no_suffix="same"):
        root = Path(root)

        if not root.is_dir():
            return []

        frac_dirs = []

        for child in root.iterdir():
            if not child.is_dir():
                continue

            parsed = self._parse_frac_name(child.name, no_suffix=no_suffix)

            if parsed is None:
                continue

            if not self._has_required_files(child):
                continue

            folder_id, frac_id = parsed
            frac_dirs.append((folder_id, frac_id, child))

        return sorted(frac_dirs, key=lambda item: (item[0], item[1], str(item[2])))

    def _has_required_files(self, frac_dir):
        frac_dir = Path(frac_dir)

        return (
            (frac_dir / "top.npy").is_file()
            and (frac_dir / "aperture.npy").is_file()
            and (frac_dir / "flux.npy").is_file()
        )

    def _load_sample_arrays(self, sample):
        frac_dir = sample["path"]

        top_raw = np.load(frac_dir / "top.npy").astype(np.float32)
        aperture = np.load(frac_dir / "aperture.npy").astype(np.float32)[None,]
        vel_x = np.load(frac_dir / "flux.npy").astype(np.float32)[None,]

        aperture = aperture / self.max_aperture

        nonzero_top = top_raw[top_raw != 0]

        if nonzero_top.size > 0:
            top = (
                np.where(top_raw == 0, 0, top_raw - np.min(nonzero_top))[None,]
                / self.max_top
            )
        else:
            top = top_raw[None,] / self.max_top

        real_units = frac_dir / "real_units.txt"

        if real_units.is_file():
            lines = real_units.read_text().splitlines()
            delta_p_real = float(lines[0].split()[1])
            l_real = float(lines[1].split()[1])
        else:
            delta_p_real = 1.0
            l_real = float(aperture.shape[-1]) * 50e-6 / 15

        scaling_factor = 50e-6 / 15 / (l_real / aperture.shape[-1])

        return top, aperture, vel_x, delta_p_real, l_real, scaling_factor

    def _make_features(self, aperture, top):
        aperture_scales = self.get_downscaled_list(aperture, self.num_scales)
        top_scales = self.get_downscaled_list(top, self.num_scales)

        return [
            torch.cat((a, t), dim=0)
            for a, t in zip(aperture_scales, top_scales)
        ]


class TrainingFracturesLoader(BaseFractureLoader):
    def __init__(self, data_config):
        super().__init__(data_config)

        self.training_sources = set(
            data_config.get("training_sources", ["pysimfrac"])
        )

        self.pysimfrac_selection = data_config.get("pysimfrac_selection", "all")
        self.synfrac_selection = data_config.get("synfrac_selection", "all")

        self.pysimfrac_ids_file = data_config.get("pysimfrac_ids_file")
        self.synthetic_ids_file = data_config.get("synthetic_ids_file")

        self.pysimfrac_min_id = data_config.get("pysimfrac_min_id", 1)
        self.pysimfrac_max_id = data_config.get("pysimfrac_max_id", 799)

        self.synfrac_min_id = data_config.get("synfrac_min_id", 901)
        self.synfrac_max_id = data_config.get("synfrac_max_id")

        self.selected_synfrac_ids = set(
            data_config.get("selected_synfrac_ids", [])
        )

        self.pad_training = data_config.get("pad_training", False)

        self.samples = []

        if "pysimfrac" in self.training_sources:
            self.samples.extend(self._build_pysimfrac_samples())

        if "synfrac" in self.training_sources:
            self.samples.extend(self._build_synfrac_samples())

        if "syntetic" in self.training_sources:
            self.samples.extend(self._build_simple_geometry_samples("syntetic"))

        if "simple_geometries" in self.training_sources:
            self.samples.extend(self._build_simple_geometry_samples("simple_geometries"))

        if not self.samples:
            raise RuntimeError(
                "No training samples were found. Check dataset_root and training_sources."
            )

        self.domain_counts = {}

        for sample in self.samples:
            source = sample["source"]
            self.domain_counts[source] = self.domain_counts.get(source, 0) + 1

        print(f"Loaded training samples by source: {self.domain_counts}")

    def _load_allow_list(self, file_path):
        if not file_path:
            return None

        path = Path(file_path)

        if not path.is_file():
            return None

        ids = np.loadtxt(path, dtype=int)
        return set(int(v) for v in np.atleast_1d(ids))

    def _build_pysimfrac_samples(self):
        split = "test" if self.test else "train"
        root = self.dataset_root / split / "pysimfrac"
        allow_list = None

        if self.pysimfrac_selection == "selected":
            allow_list = self._load_allow_list(self.pysimfrac_ids_file)

        samples = []

        for folder_id, frac_id, frac_dir in self._list_frac_dirs(root):
            if not (self.pysimfrac_min_id <= folder_id <= self.pysimfrac_max_id):
                continue

            if allow_list is not None and folder_id not in allow_list:
                continue

            samples.append(
                dict(
                    source="pysimfrac",
                    folder_id=folder_id,
                    frac_id=frac_id,
                    path=frac_dir,
                )
            )

        return samples

    def _build_synfrac_samples(self):
        root = self.dataset_root / "train" / "pysimfrac"
        samples = []

        for folder_id, frac_id, frac_dir in self._list_frac_dirs(root):
            max_id = self.synfrac_max_id if self.synfrac_max_id is not None else folder_id

            if not (self.synfrac_min_id <= folder_id <= max_id):
                continue

            if self.synfrac_selection == "selected" and folder_id not in self.selected_synfrac_ids:
                continue

            samples.append(
                dict(
                    source="synfrac",
                    folder_id=folder_id,
                    frac_id=frac_id,
                    path=frac_dir,
                )
            )

        return samples

    def _build_simple_geometry_samples(self, source):
        root = self.dataset_root / "train" / "simple_geometries"
        allow_list = self._load_allow_list(self.synthetic_ids_file)

        samples = []

        for folder_id, frac_id, frac_dir in self._list_frac_dirs(root):
            if allow_list is not None and folder_id not in allow_list:
                continue

            samples.append(
                dict(
                    source=source,
                    folder_id=folder_id,
                    frac_id=frac_id,
                    path=frac_dir,
                )
            )

        return samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]

        top, aperture, vel_x, delta_p, l_real, scaling_factor = self._load_sample_arrays(sample)

        aperture = torch.tensor(aperture)
        top = torch.tensor(top)
        vel_x = torch.tensor(vel_x)

        if self.pad_training:
            aperture = self.pad_to_multiple_periodic(aperture, multiple=16)
            top = self.pad_to_multiple_periodic(top, multiple=16)
            vel_x = self.pad_to_multiple_periodic(vel_x, multiple=16)

        features = self._make_features(aperture, top)
        mask = self.get_masks(aperture, self.num_scales)

        return (
            features,
            vel_x,
            mask,
            idx,
            sample["folder_id"],
            sample["frac_id"],
            delta_p,
            l_real,
            scaling_factor,
            sample["source"],
        )


class OpenSourceFracturesLoader(BaseFractureLoader):
    def __init__(self, data_config):
        super().__init__(data_config)

        self.test_sources = data_config.get(
            "test_sources",
            ["DRP", "HYDROSHARE"],
        )

        self.open_source_ids = data_config.get("open_source_ids", None)
        self.pad_test = data_config.get("pad_test", True)

        if self.open_source_ids is not None:
            self.open_source_ids = set(int(v) for v in self.open_source_ids)

        self.samples = self._build_open_source_samples()

        if not self.samples:
            raise RuntimeError(
                "No open-source test samples were found. "
                "Expected dataset/test/open-source/DRP and/or HYDROSHARE."
            )

        self.folder_ids = [sample["folder_id"] for sample in self.samples]
        self.frac_ids = [sample["frac_id"] for sample in self.samples]
        self.indices = torch.arange(len(self.samples))

        print(f"Loaded open-source test samples: {len(self.samples)}")

    def _build_open_source_samples(self):
        root = self.dataset_root / "test" / "open-source"
        samples = []

        for source_name in self.test_sources:
            source_root = root / source_name

            for folder_id, frac_id, frac_dir in self._list_frac_dirs(
                source_root,
                no_suffix="zero",
            ):
                if self.open_source_ids is not None and folder_id not in self.open_source_ids:
                    continue

                samples.append(
                    dict(
                        source=source_name,
                        folder_id=folder_id,
                        frac_id=frac_id,
                        path=frac_dir,
                    )
                )

        return samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]

        top, aperture, vel_x, delta_p, l_real, scaling_factor = self._load_sample_arrays(sample)

        aperture = torch.tensor(aperture)
        top = torch.tensor(top)
        vel_x = torch.tensor(vel_x)

        if self.pad_test:
            aperture = self.pad_to_multiple_periodic(aperture, multiple=16)
            top = self.pad_to_multiple_periodic(top, multiple=16)
            vel_x = self.pad_to_multiple_periodic(vel_x, multiple=16)

        features = self._make_features(aperture, top)
        mask = self.get_masks(aperture, self.num_scales)

        return (
            features,
            vel_x,
            mask,
            idx,
            sample["folder_id"],
            sample["frac_id"],
            delta_p,
            l_real,
            scaling_factor,
        )


fractures_loader = TrainingFracturesLoader
