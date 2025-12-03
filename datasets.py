from pathlib import Path
from typing import Tuple, List
import torch
from torch.utils.data import DataLoader, random_split, Subset
from PIL import Image
from torchvision import datasets, transforms

def to_rgb(img: Image.Image) -> Image.Image:
    return img.convert("RGB")

def _build_transforms(img_size: int, augment: bool, in_channels: int):
    """
    Robust för godtyckliga bildstorlekar:
    - Träning: RandomResizedCrop + HorizontalFlip
    - Val/Test: Resize till img_size
    - Kanalhantering: to_rgb eller Grayscale först
    """
    if in_channels == 3:
        preprocess = [transforms.Lambda(to_rgb)]
        norm = transforms.Normalize(mean=(0.485, 0.456, 0.406),
                                    std=(0.229, 0.224, 0.225))
    else:
        preprocess = [transforms.Grayscale(num_output_channels=1)]
        norm = transforms.Normalize(mean=(0.5,), std=(0.5,))

    if augment:
        train_tfms = transforms.Compose(
            preprocess + [
                transforms.RandomResizedCrop(img_size, scale=(0.8, 1.0), ratio=(0.9, 1.1)),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                norm,
            ]
        )
    else:
        train_tfms = transforms.Compose(
            preprocess + [
                transforms.Resize((img_size, img_size)),
                transforms.ToTensor(),
                norm,
            ]
        )

    eval_tfms = transforms.Compose(
        preprocess + [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            norm,
        ]
    )

    return train_tfms, eval_tfms


def get_dataloaders(
    dataset: str,
    data_dir: str,
    batch_size: int = 64,
    img_size: int = 32,
    augment: bool = True,
    val_split: float = 0.1,
) -> Tuple[DataLoader, DataLoader, DataLoader, List[str], int]:

    root = Path(data_dir)
    dataset = dataset.lower()

    if dataset == "cifar10":
        in_channels = 3
        t_train, t_eval = _build_transforms(img_size, augment, in_channels)
        train_ds = datasets.CIFAR10(root=str(root), train=True, download=True, transform=t_train)
        test_ds  = datasets.CIFAR10(root=str(root), train=False, download=True, transform=t_eval)
        class_names = train_ds.classes
        n_total = len(train_ds)
        n_val = int(n_total * val_split)
        n_train = n_total - n_val
        train_ds, val_ds = random_split(train_ds, [n_train, n_val])

    elif dataset == "fashion_mnist":
        in_channels = 1
        t_train, t_eval = _build_transforms(img_size, augment, in_channels)
        train_ds = datasets.FashionMNIST(root=str(root), train=True, download=True, transform=t_train)
        test_ds  = datasets.FashionMNIST(root=str(root), train=False, download=True, transform=t_eval)
        class_names = train_ds.classes
        n_total = len(train_ds)
        n_val = int(n_total * val_split)
        n_train = n_total - n_val
        train_ds, val_ds = random_split(train_ds, [n_train, n_val])

    elif dataset == "caltech101":
        in_channels = 3
        t_train, t_eval = _build_transforms(img_size, augment, in_channels)
        full_ds = datasets.Caltech101(root=str(root), download=True, target_type="category", transform=t_train)
        class_names = full_ds.categories
        n_total = len(full_ds)
        n_train = int(n_total * 0.8)
        n_val   = int(n_total * 0.1)
        n_test  = n_total - n_train - n_val
        train_ds, val_ds, test_idx = random_split(full_ds, [n_train, n_val, n_test])
        test_ds = Subset(datasets.Caltech101(root=str(root), target_type="category", transform=t_eval),
                         test_idx.indices)

    elif dataset == "imagefolder":
        in_channels = 3
        t_train, t_eval = _build_transforms(img_size, augment, in_channels)
        full = datasets.ImageFolder(root=str(root), transform=t_train)
        class_names = full.classes
        n_total = len(full)
        n_train = int(n_total * 0.8)
        n_val   = int(n_total * 0.1)
        n_test  = n_total - n_train - n_val
        train_ds, val_ds, test_ds = random_split(full, [n_train, n_val, n_test])
        val_ds = Subset(datasets.ImageFolder(root=str(root), transform=t_eval), val_ds.indices)
        test_ds = Subset(datasets.ImageFolder(root=str(root), transform=t_eval), test_ds.indices)

    else:
        raise ValueError(f"Okänt dataset: {dataset}")

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,  num_workers=0, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)

    return train_loader, val_loader, test_loader, class_names, in_channels

