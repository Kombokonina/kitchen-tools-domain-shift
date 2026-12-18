"""Datasets and image transforms."""
import csv
from pathlib import Path

from PIL import Image, ImageOps
from torch.utils.data import Dataset
from torchvision import transforms as T

from sources import CLASSES

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def train_transform(size=224, strong=False):
    steps = [T.RandomResizedCrop(size, scale=(0.6, 1.0)), T.RandomHorizontalFlip(), T.RandomRotation(15)]
    if strong:
        steps += [T.ColorJitter(0.6, 0.5, 0.5, 0.05), T.RandomGrayscale(0.2),
                  T.RandomApply([T.GaussianBlur(5, sigma=(0.1, 2.0))], p=0.3)]
    else:
        steps += [T.ColorJitter(0.3, 0.3, 0.3)]
    return T.Compose(steps + [T.ToTensor(), T.Normalize(MEAN, STD)])


def eval_transform(size=224):
    return T.Compose([T.Resize(size * 256 // 224), T.CenterCrop(size), T.ToTensor(), T.Normalize(MEAN, STD)])


def load_rgb(path):
    return ImageOps.exif_transpose(Image.open(path)).convert("RGB")


class ImageList(Dataset):
    def __init__(self, items, transform):
        self.items = items
        self.transform = transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, label, _ = self.items[i]
        return self.transform(load_rgb(path)), label


def web_items(split, splits_csv="data/splits.csv", raw="data/raw"):
    """(path, label index, name) for split 'train' or 'val'."""
    rows = csv.DictReader(open(splits_csv, encoding="utf-8"))
    return [(Path(raw) / r["file"], CLASSES.index(r["label"]), r["file"]) for r in rows if r["split"] == split]


def phone_items(labels_csv="testset/test_labels.csv", root="testset"):
    rows = csv.DictReader(open(labels_csv, encoding="utf-8"))
    return [(Path(root) / r["file"], CLASSES.index(r["label"]), r["file"]) for r in rows]


def items_for(split):
    return phone_items() if split == "phone" else web_items(split)
