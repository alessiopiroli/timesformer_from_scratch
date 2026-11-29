import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

from timesformer.utils.misc import load_config


def get_paths(cfg, dataset):
    root_dir = Path(cfg.DATA.root_dir)

    if dataset == "ucf11":
        dataset_name = Path("UCF11_updated_mpg")
        extension = "*.mpg"
    elif dataset == "ucf50":
        dataset_name = Path("UCF50")
        extension = "*.avi"
    else:
        raise ValueError(f"Could not recognize dataset {dataset}")

    main_folder = Path.joinpath(root_dir, dataset_name)

    if not main_folder.exists():
        raise FileNotFoundError(f"Could not find {main_folder}")

    paths = sorted(main_folder.rglob(extension))

    return paths


def organize_by_class(paths, dataset):
    organized_paths = defaultdict(lambda: defaultdict(list))

    for path in paths:
        if dataset == "ucf11":
            class_name = path.parents[1].name
            group = path.parent.name
        else:
            class_name = path.parent.name
            group = path.stem.split("_")[-2]

        organized_paths[class_name][group].append(path)

    classes = sorted(organized_paths.keys())

    return organized_paths, classes


def create_split(organized_paths, classes, split_ratio, seed):
    train_split = {}
    val_split = {}
    rng = random.Random(seed)

    for class_name in classes:
        groups = sorted(organized_paths[class_name].keys())
        rng.shuffle(groups)

        n_train = int(len(groups) * split_ratio)

        for group in groups[:n_train]:
            for class_path in organized_paths[class_name][group]:
                train_split[str(class_path)] = class_name

        for group in groups[n_train:]:
            for class_path in organized_paths[class_name][group]:
                val_split[str(class_path)] = class_name

    return train_split, val_split


def save_split_files(train_split, val_split, dataset):
    root_dir = Path("timesformer/dataset")
    train_name = Path(f"{dataset}_train_split.json")
    val_name = Path(f"{dataset}_val_split.json")

    train_split_path = Path.joinpath(root_dir, train_name)
    val_split_path = Path.joinpath(root_dir, val_name)

    with open(train_split_path, "w") as f:
        json.dump(train_split, f, indent=4)

    with open(val_split_path, "w") as f:
        json.dump(val_split, f, indent=4)


def main(args):
    cfg = load_config(args.cfg)
    paths = get_paths(cfg, args.dataset)
    organized_paths, classes = organize_by_class(paths, args.dataset)
    train_split, val_split = create_split(organized_paths, classes, args.split, args.seed)
    save_split_files(train_split, val_split, args.dataset)
    print(f"train: {len(train_split)} clips, val: {len(val_split)} clips")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cfg", type=str, nargs="?", default="timesformer/config/timesformer_config.yaml")
    parser.add_argument("split", type=float, nargs="?", default=0.8)
    parser.add_argument("--dataset", type=str, choices=["ucf11", "ucf50"], default="ucf11")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    main(args)
