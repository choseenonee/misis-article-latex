# coding: utf-8
"""Run with Python 3 and NumPy 2.0.2."""
import csv
from pathlib import Path
import numpy as np


def read(name):
    with Path(__file__).with_name(name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def metrics(row):
    ranks = list(map(int, row["liked_ranks"].split()))
    total = int(row["liked_total"])
    dcg = sum(1 / np.log2(i + 1) for i in ranks if i <= 10)
    ideal = sum(1 / np.log2(i + 1) for i in range(1, min(10, total) + 1))
    hits = sum(i <= 10 for i in ranks)
    return len(ranks) / total, dcg / ideal, hits, int(row["disliked_top10"]), hits > 0, bool(ranks)


rows = read("ranks.csv")
scores = {}
for method in "AHBE":
    group = [r for r in rows if r["method"] == method]
    assert [int(r["case"]) for r in group] == list(range(1, 430))
    a = scores[method] = np.array(list(map(metrics, group)))
    print(method, a.mean(0)[:2].round(5), a.sum(0)[2:].astype(int))

rng = np.random.default_rng(42)
# Reproduce the original random stream after three contrasts on 17 examples.
for _ in range(3):
    rng.integers(17, size=(10000, 17))
for method in "ABE":
    diff = (scores[method] - scores["H"])[:, :2]
    draws = rng.integers(len(diff), size=(10000, len(diff)))
    bounds = np.quantile(diff[draws].mean(1), [.025, .975], axis=0)
    print(method, "minus H", diff.mean(0).round(5), bounds.round(5))
    print("better, worse", (diff > 0).sum(0), (diff < 0).sum(0))

rows = read("constraints.csv")
for method in ["H", "TF-IDF", "rule", "Qwen"]:
    a = np.zeros((24, 2, 4), dtype=bool)
    for r in rows:
        if r["method"] == method:
            idx = int(r["pool"]) - 1, int(r["direction"]), int(r["template"]) - 1
            a[idx] = r["wanted"] == "1" and r["forbidden"] == "0"
    print(method, a.sum((0, 1)), a.all(1).sum(0), a.all((1, 2)).sum())
