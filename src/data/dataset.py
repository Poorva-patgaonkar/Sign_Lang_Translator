"""
PyTorch Dataset and Signer-Independent Splitting Module.
Ensures zero data leakage between training, validation, and test signers.
"""
import os
import glob
from typing import List, Dict, Tuple, Optional
import numpy as np
import torch
from torch.utils.data import Dataset
from src.data.augment import LandmarkAugmentor


class ISLDataset(Dataset):
    """
    PyTorch Dataset for (30, 126) landmark sequences with in-memory caching.
    """
    def __init__(
        self,
        filepaths: List[str],
        labels: List[int],
        augmentor: Optional[LandmarkAugmentor] = None,
        preload: bool = True
    ):
        self.filepaths = filepaths
        self.labels = labels
        self.augmentor = augmentor
        self.cached_data = None
        if preload and len(filepaths) > 0:
            # Preload all sequences into RAM (only ~20-30MB) to eliminate disk I/O bottleneck
            self.cached_data = [np.load(p).astype(np.float32) for p in filepaths]

    def __len__(self) -> int:
        return len(self.filepaths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.cached_data is not None:
            data = self.cached_data[idx].copy()
        else:
            path = self.filepaths[idx]
            data = np.load(path).astype(np.float32)

        if self.augmentor is not None:
            data = self.augmentor.augment(data)

        # Shape: (T=30, D=126)
        x = torch.from_numpy(data).float()
        y = torch.tensor(self.labels[idx], dtype=torch.long)
        return x, y


def load_signer_split_data(
    data_dir: str,
    signers: List[str],
    label_to_idx: Dict[str, int]
) -> Tuple[List[str], List[int]]:
    """Collect filepaths and integer labels for a specific list of signers."""
    filepaths = []
    labels = []
    for signer in signers:
        signer_path = os.path.join(data_dir, signer)
        if not os.path.exists(signer_path):
            continue
        for class_name, class_idx in label_to_idx.items():
            class_path = os.path.join(signer_path, class_name)
            if not os.path.exists(class_path):
                continue
            files = glob.glob(os.path.join(class_path, "*.npy"))
            for f in files:
                filepaths.append(f)
                labels.append(class_idx)
    return filepaths, labels


def get_signer_independent_splits(
    data_dir: str,
    classes: List[str],
    train_signers: List[str],
    val_signers: List[str],
    test_signers: List[str],
    augment_train: bool = True,
    augment_config: Optional[dict] = None
) -> Tuple[ISLDataset, ISLDataset, ISLDataset, Dict[str, int], Dict[int, str]]:
    """
    Create training, validation, and testing datasets strictly partitioned by signer identity.
    """
    label_to_idx = {cls: idx for idx, cls in enumerate(classes)}
    idx_to_label = {idx: cls for cls, idx in label_to_idx.items()}

    train_files, train_labels = load_signer_split_data(data_dir, train_signers, label_to_idx)
    val_files, val_labels = load_signer_split_data(data_dir, val_signers, label_to_idx)
    test_files, test_labels = load_signer_split_data(data_dir, test_signers, label_to_idx)

    augmentor = None
    if augment_train:
        cfg = augment_config or {}
        augmentor = LandmarkAugmentor(
            rotation_deg=cfg.get("rotation_deg", 12.0),
            scale_range=tuple(cfg.get("scale_range", [0.88, 1.12])),
            jitter_sigma=cfg.get("jitter_sigma", 0.012),
            time_warp_factor=cfg.get("time_warp_factor", 0.15),
            frame_drop_prob=cfg.get("frame_drop_prob", 0.05)
        )

    train_dataset = ISLDataset(train_files, train_labels, augmentor=augmentor)
    val_dataset = ISLDataset(val_files, val_labels, augmentor=None)
    test_dataset = ISLDataset(test_files, test_labels, augmentor=None)

    return train_dataset, val_dataset, test_dataset, label_to_idx, idx_to_label
