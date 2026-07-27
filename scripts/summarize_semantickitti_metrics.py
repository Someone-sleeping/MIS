#!/usr/bin/env python3
import argparse
import csv
from pathlib import Path


def find_metrics_csv(experiment_dir):
    candidates = sorted(Path(experiment_dir).glob("csv/version_*/metrics.csv"))
    if not candidates:
        raise FileNotFoundError(f"No CSV metrics found below {experiment_dir}")
    return candidates[-1]


def read_last_values(path):
    values = {}
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            for key, value in row.items():
                if value not in (None, ""):
                    values[key] = value
    return values


def as_float(values, key):
    value = values.get(key)
    return None if value is None else float(value)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("experiments", nargs="+", help="name=path pairs")
    args = parser.parse_args()

    headers = ["Variant"] + [f"IoU@{index}" for index in range(1, 11)] + ["NoC@50", "NoC@65", "NoC@80", "NoC@85", "NoC@90"]
    print("| " + " | ".join(headers) + " |")
    print("| " + " | ".join(["---"] + ["---:"] * (len(headers) - 1)) + " |")

    for item in args.experiments:
        if "=" not in item:
            raise ValueError(f"Expected name=path, got {item}")
        name, directory = item.split("=", 1)
        values = read_last_values(find_metrics_csv(directory))
        cells = [name]
        for index in range(1, 11):
            value = as_float(values, f"validation/Interactive_metrics/IoU_{index}")
            cells.append("-" if value is None else f"{100.0 * value:.2f}")
        noc_keys = {
            50: "validation/Interactive_metrics/NoC_50_scene",
            65: "validation/Interactive_metrics/NoC_65_scene",
            80: "validation/Interactive_metrics/NoC_80_scene",
            85: "validation/Interactive_metrics/NoC_85_scene",
            90: "validation/Interactive_metrics/NoC_90_Scene",
        }
        for threshold, key in noc_keys.items():
            value = as_float(values, key)
            cells.append("-" if value is None else f"{value:.2f}")
        print("| " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
