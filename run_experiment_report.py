"""Chạy tại thư mục gốc project: python -u run_experiment_report.py."""

import os

# Đặt trước khi import NumPy/Cornac để thống nhất số thread.
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import argparse
import csv
import hashlib
import importlib.metadata
import json
import platform
import subprocess
import sys
import traceback
import zipfile
from collections import Counter
from datetime import datetime
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from compare import CONFIGS, SEEDS, LEARNING_RATE, LAMBDA_REG, CornacModel, evaluate
from cornac.data import Dataset as CornacDataset
from implement.datasets import movielens
from implement.eval_methods import StratifiedSplit
from implement.models import MF


def save_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def save_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def environment():
    info = {
        "timestamp": datetime.now().astimezone().isoformat(),
        "os": platform.platform(),
        "python": sys.version,
        "cpu": platform.processor(),
        "logical_cpus": os.cpu_count(),
        "threads": {name: os.environ[name] for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")},
    }
    for package in ("numpy", "scipy", "cornac"):
        info[package] = importlib.metadata.version(package)
    if platform.system() == "Windows":
        command = "$c=Get-CimInstance Win32_Processor; $m=Get-CimInstance Win32_ComputerSystem; @{CPU=@($c.Name); RAM_bytes=$m.TotalPhysicalMemory} | ConvertTo-Json -Compress"
        try:
            result = subprocess.run(["powershell", "-NoProfile", "-Command", command], capture_output=True, text=True, timeout=30, check=True)
            info["hardware"] = json.loads(result.stdout)
        except Exception as error:
            info["hardware_error"] = str(error)
    else:
        try:
            info["RAM_bytes"] = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
        except (ValueError, OSError, AttributeError):
            info["RAM_bytes"] = None
    return info


def check_mapping(train, seed):
    """Kiểm tra giả định index của adapter gốc, dừng nếu sai."""
    dataset = CornacDataset.from_uir(zip(*train.uir_tuple), seed=seed)
    users_ok = all(dataset.uid_map.get(i) == i for i in range(train.num_users))
    items_ok = all(dataset.iid_map.get(i) == i for i in range(train.num_items))
    if not users_ok or not items_ok:
        raise ValueError("Cornac mapping differs from internal indices. Do not use the original adapter results; send error.txt for an adapter fix.")
    return {"seed": seed, "user_mapping_identity": users_ok, "item_mapping_identity": items_ok}


def split_stats(split, data, seed):
    train, test = split.split(data)
    test_users, test_items, ratings = split.test_set.uir_tuple
    positive_users = {int(u) for u, r in zip(test_users, ratings) if r >= 4.0}
    return {
        "seed": seed,
        "train_interactions": len(train),
        "test_before_filter": len(test),
        "test_after_filter": len(ratings),
        "removed_unknown_interactions": len(test) - len(ratings),
        "train_users": split.train_set.num_users,
        "train_items": split.train_set.num_items,
        "test_users_after_filter": len(set(test_users)),
        "evaluated_users": len(positive_users),
        "skipped_no_positive_users": len(set(test_users)) - len(positive_users),
    }


def summarize(rows):
    summary = []
    for model, k in dict.fromkeys((r["model"], r["k"]) for r in rows):
        group = [r for r in rows if r["model"] == model and r["k"] == k]
        row = {"model": model, "k": k, "runs": len(group)}
        for name in ("recall_at_10", "ndcg_at_10", "train_seconds", "evaluation_seconds"):
            values = [r[name] for r in group]
            row[name + "_mean"] = mean(values)
            row[name + "_std"] = stdev(values) if len(values) > 1 else None
        summary.append(row)
    return summary


def run(out, smoke):
    save_json(out / "environment.json", environment())
    # Lưu hash để biết đúng phiên bản code nào sinh ra kết quả.
    paths = [Path("compare.py"), Path(__file__)] + sorted(Path("implement").rglob("*.py"))
    save_json(out / "source_hashes.json", {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
    if smoke:
        # Chỉ kiểm tra luồng, tuyệt đối không dùng số liệu này trong report.
        data = [(str(u), str(i), float(4 + (u + i) % 2)) for u in range(8) for i in range(12) if (u + i) % 4 != 0]
        configs, seeds = ({"k": 3, "max_iter": 1},), (42,)
    else:
        data = list(movielens.load_feedback())
        configs, seeds = CONFIGS, SEEDS
    users = Counter(u for u, i, r in data)
    items = {i for u, i, r in data}
    pairs = {(u, i) for u, i, r in data}
    ratings = [float(r) for u, i, r in data]
    if not data:
        raise ValueError("Dataset is empty")
    stats = {
        "interactions": len(data), "users": len(users), "rated_items": len(items),
        "rating_min": min(ratings), "rating_max": max(ratings),
        "min_interactions_per_user": min(users.values()), "max_interactions_per_user": max(users.values()),
        "duplicate_user_item_rows": len(data) - len(pairs),
        "density": len(pairs) / (len(users) * len(items)),
        "sparsity": 1 - len(pairs) / (len(users) * len(items)),
    }
    save_json(out / "dataset.json", stats)
    digest = hashlib.sha256()
    for u, i, r in data:
        digest.update((json.dumps([str(u), str(i), float(r)], ensure_ascii=False) + "\n").encode())
    save_json(out / "config.json", {
        "smoke_test_only": smoke, "configs": configs, "seeds": seeds,
        "test_size": 0.2, "rating_threshold": 4.0, "cutoff": 10,
        "learning_rate": LEARNING_RATE, "lambda_reg": LAMBDA_REG,
        "ordered_data_sha256": digest.hexdigest(),
        "evaluation": "Shared internal evaluator; full candidate ranking; macro average",
        "train_timing": "fit including Cornac Dataset conversion",
        "evaluation_timing": "ranking_eval including candidate construction and metric computation",
    })
    split_rows, checks, rows = [], [], []
    for seed in seeds:
        split = StratifiedSplit(data=data, seed=seed, fmt="UIR", test_size=0.2, rating_threshold=4.0)
        split_rows.append(split_stats(split, data, seed))
        checks.append(check_mapping(split.train_set, seed))
        save_csv(out / "splits.csv", split_rows)
        save_json(out / "mapping_checks.json", checks)
    total = 2 * len(configs) * len(seeds)
    for config in configs:
        for seed in seeds:
            split = StratifiedSplit(data=data, seed=seed, fmt="UIR", test_size=0.2, rating_threshold=4.0)
            models = (
                ("Self MF", MF(learning_rate=LEARNING_RATE, lambda_reg=LAMBDA_REG, seed=seed, **config)),
                ("Cornac MF", CornacModel(seed=seed, **config)),
            )
            for name, model in models:
                print(f"[{len(rows) + 1}/{total}] {name}, k={config['k']}, seed={seed}: running...", flush=True)
                scores, train_time, eval_time = evaluate(model, split)
                row = {"model": name, "k": config["k"], "seed": seed, "recall_at_10": float(scores[0]), "ndcg_at_10": float(scores[1]), "train_seconds": train_time, "evaluation_seconds": eval_time}
                rows.append(row)
                save_csv(out / "details.csv", rows)
                print(row, flush=True)
    summary = summarize(rows)
    save_csv(out / "summary.csv", summary)
    save_json(out / "status.json", {"completed": True, "runs": len(rows), "smoke_test_only": smoke})
    print("\nSUMMARY", flush=True)
    for row in summary:
        print(row, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="Kiểm tra nhanh bằng dữ liệu giả, không dùng cho report")
    args = parser.parse_args()
    prefix = "smoke" if args.smoke else "baseline"
    out = Path("experiment_outputs") / (prefix + "_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    out.mkdir(parents=True)
    try:
        run(out, args.smoke)
    except Exception:
        (out / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        save_json(out / "status.json", {"completed": False, "smoke_test_only": args.smoke})
        raise
    finally:
        archive = out.with_suffix(".zip")
        with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as file:
            for path in sorted(out.iterdir()):
                file.write(path, path.name)
        print(f"\nGui lai file: {archive.resolve()}", flush=True)


if __name__ == "__main__":
    main()
