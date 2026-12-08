from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import datasets
from torchvision.transforms import v2


DATASET_CLASSES = {
    "mnist": datasets.MNIST,
    "cifar10": datasets.CIFAR10,
}


def _mnist_transforms():
    train_transform = v2.Compose([
        v2.ToImage(),
        v2.RandomCrop(28, padding=2, fill=0),
        v2.RandomErasing(
            p=0.1,
            scale=(0.02, 0.08),
            ratio=(0.3, 3.0),
            value=0.0,
        ),
        v2.ToDtype(torch.float32, scale=True),
    ])
    test_transform = v2.Compose([
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
    ])
    return train_transform, test_transform


def _cifar10_transforms():
    train_transform = v2.Compose([
        v2.ToImage(),
        v2.RandomCrop(32, padding=4),
        v2.RandomHorizontalFlip(),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=[0.4914, 0.4822, 0.4465], std=[0.2470, 0.2435, 0.2616]),
    ])
    test_transform = v2.Compose([
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=[0.4914, 0.4822, 0.4465], std=[0.2470, 0.2435, 0.2616]),
    ])
    return train_transform, test_transform


TRANSFORMS = {
    "mnist": _mnist_transforms,
    "cifar10": _cifar10_transforms,
}


def build_datasets(dataset_name: str, data_dir: str | Path = "./data"):
    root = Path(data_dir)
    dataset_name = dataset_name.lower()

    try:
        dataset_cls = DATASET_CLASSES[dataset_name]
        train_transform, test_transform = TRANSFORMS[dataset_name]()
    except KeyError as exc:
        raise ValueError(f"Unsupported dataset: {dataset_name}") from exc

    return (
        dataset_cls(root=root, train=True, download=True, transform=train_transform),
        dataset_cls(root=root, train=False, download=True, transform=test_transform),
    )


def build_dataloaders(
    dataset_name: str,
    batch_size: int,
    data_dir: str | Path = "./data",
    num_workers: int = 2,
    drop_last_train: bool = True,
    seed: int | None = None,
):
    train_dataset, test_dataset = build_datasets(dataset_name, data_dir=data_dir)
    generator = torch.Generator()
    generator.manual_seed(int(seed) if seed is not None else torch.initial_seed())
    use_pin_memory = torch.cuda.is_available()
    use_persistent_workers = num_workers > 0
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
        num_workers=num_workers,
        drop_last=drop_last_train,
        pin_memory=use_pin_memory,
        persistent_workers=use_persistent_workers,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=1000,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=use_pin_memory,
        persistent_workers=use_persistent_workers,
    )
    return train_loader, test_loader


def build_test_loader(
    dataset_name: str,
    batch_size: int,
    data_dir: str | Path = "./data",
    num_workers: int = 2,
):
    _, test_dataset = build_datasets(dataset_name, data_dir=data_dir)
    return DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
    )
