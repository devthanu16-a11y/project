import os
import hashlib
import json
from collections import defaultdict, Counter
from typing import Dict, List, Tuple, Any, Optional

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

def get_train_transforms():
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomResizedCrop(224, scale=(0.85, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
    ])

def get_val_test_transforms():
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
    ])

class RiceLeafDataset(Dataset):
    """
    Custom PyTorch Dataset for Rice Leaf Disease Classification.
    """
    def __init__(self, samples: List[Tuple[str, int]], transform=None):
        self.samples = samples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        img_path, label = self.samples[idx]
        with Image.open(img_path) as img:
            img = img.convert("RGB")
        
        if self.transform:
            img_tensor = self.transform(img)
        else:
            img_tensor = transforms.ToTensor()(img)

        return img_tensor, label

def inspect_and_prepare_dataset(
    dataset_dir: str = r"c:\Users\Eswar\OneDrive\Desktop\palnt\dataset\Rice_Leaf_AUG",
    split_save_path: Optional[str] = None,
    seed: int = 42
) -> Dict[str, Any]:
    """
    Scans dataset directory, identifies classes, prevents duplicate data leakage,
    performs stratified 70/15/15 train/val/test split, and computes class weights.
    """
    if not os.path.exists(dataset_dir):
        raise FileNotFoundError(f"Dataset directory not found: {dataset_dir}")

    # Identify classes in sorted order
    class_names = sorted([
        d for d in os.listdir(dataset_dir)
        if os.path.isdir(os.path.join(dataset_dir, d))
    ])
    class_to_idx = {cls: idx for idx, cls in enumerate(class_names)}
    idx_to_class = {idx: cls for idx, cls in enumerate(class_names)}

    # Group images by class and by file content hash to prevent duplicate leakage
    class_hash_clusters: Dict[str, Dict[str, List[str]]] = defaultdict(lambda: defaultdict(list))
    total_images_scanned = 0
    all_files_by_class: Dict[str, List[str]] = defaultdict(list)

    for cls in class_names:
        cls_dir = os.path.join(dataset_dir, cls)
        files = [f for f in os.listdir(cls_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        for f in files:
            fpath = os.path.join(cls_dir, f)
            try:
                with open(fpath, "rb") as fp:
                    f_hash = hashlib.md5(fp.read()).hexdigest()
                class_hash_clusters[cls][f_hash].append(fpath)
                all_files_by_class[cls].append(fpath)
                total_images_scanned += 1
            except Exception as e:
                print(f"[WARNING] Skipping unreadable file {fpath}: {e}")

    # Set deterministic random seed
    import random
    rng = random.Random(seed)

    train_samples: List[Tuple[str, int]] = []
    val_samples: List[Tuple[str, int]] = []
    test_samples: List[Tuple[str, int]] = []

    train_class_counts = Counter()
    val_class_counts = Counter()
    test_class_counts = Counter()

    # Stratified split per class by clusters (unique hashes)
    for cls in class_names:
        label_idx = class_to_idx[cls]
        clusters = list(class_hash_clusters[cls].values())
        rng.shuffle(clusters)

        n_clusters = len(clusters)
        n_train = int(round(0.70 * n_clusters))
        n_val = int(round(0.15 * n_clusters))
        # remainder to test
        train_clusters = clusters[:n_train]
        val_clusters = clusters[n_train:n_train + n_val]
        test_clusters = clusters[n_train + n_val:]

        for cl in train_clusters:
            for fpath in cl:
                train_samples.append((fpath, label_idx))
                train_class_counts[cls] += 1

        for cl in val_clusters:
            for fpath in cl:
                val_samples.append((fpath, label_idx))
                val_class_counts[cls] += 1

        for cl in test_clusters:
            for fpath in cl:
                test_samples.append((fpath, label_idx))
                test_class_counts[cls] += 1

    # Shuffle splits
    rng.shuffle(train_samples)
    rng.shuffle(val_samples)
    rng.shuffle(test_samples)

    # Compute balanced class weights for training: weight = total_train / (num_classes * class_count)
    total_train = len(train_samples)
    num_classes = len(class_names)
    class_weights_list = []
    for cls in class_names:
        count = train_class_counts[cls]
        w = total_train / (num_classes * count) if count > 0 else 1.0
        class_weights_list.append(w)

    class_weights_tensor = torch.tensor(class_weights_list, dtype=torch.float32)

    split_info = {
        "dataset_dir": dataset_dir,
        "total_images": total_images_scanned,
        "num_classes": num_classes,
        "class_names": class_names,
        "class_to_idx": class_to_idx,
        "idx_to_class": idx_to_class,
        "split_counts": {
            "train": len(train_samples),
            "val": len(val_samples),
            "test": len(test_samples)
        },
        "train_class_counts": dict(train_class_counts),
        "val_class_counts": dict(val_class_counts),
        "test_class_counts": dict(test_class_counts),
        "class_weights": class_weights_list
    }

    if split_save_path:
        os.makedirs(os.path.dirname(split_save_path), exist_ok=True)
        with open(split_save_path, "w") as f:
            json.dump({
                **split_info,
                "train_samples": train_samples,
                "val_samples": val_samples,
                "test_samples": test_samples
            }, f, indent=2)

    return {
        "split_info": split_info,
        "train_samples": train_samples,
        "val_samples": val_samples,
        "test_samples": test_samples,
        "class_weights": class_weights_tensor
    }

def get_data_loaders(
    dataset_dir: str = r"c:\Users\Eswar\OneDrive\Desktop\palnt\dataset\Rice_Leaf_AUG",
    batch_size: int = 32,
    num_workers: int = 0
) -> Tuple[DataLoader, DataLoader, DataLoader, Dict[str, Any], torch.Tensor]:
    """
    Creates PyTorch DataLoaders for train, val, and test splits with ImageNet augmentations.
    """
    prep = inspect_and_prepare_dataset(dataset_dir)
    train_ds = RiceLeafDataset(prep["train_samples"], transform=get_train_transforms())
    val_ds = RiceLeafDataset(prep["val_samples"], transform=get_val_test_transforms())
    test_ds = RiceLeafDataset(prep["test_samples"], transform=get_val_test_transforms())

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    return train_loader, val_loader, test_loader, prep["split_info"], prep["class_weights"]

if __name__ == "__main__":
    prep = inspect_and_prepare_dataset()
    info = prep["split_info"]
    print("Dataset Prep Completed Successfully:")
    print(f"Total Images: {info['total_images']}")
    print(f"Classes ({info['num_classes']}): {info['class_names']}")
    print(f"Splits: Train={info['split_counts']['train']}, Val={info['split_counts']['val']}, Test={info['split_counts']['test']}")
    print(f"Class Weights: {[round(w, 3) for w in info['class_weights']]}")
