"""Independent check of pair-level scores and content-aware identity splits."""
from collections import defaultdict
from pathlib import Path
import argparse
import csv
import hashlib
import json

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "ketqua/benchmark"
MODELS = ("dlib_strict", "dlib_roi", "elasticface_arc", "kd_maskinv_hg", "focusface")


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def verify_raw(ds, base, rows):
    """Reconstruct the ordered pairs without importing benchmark.py."""
    if ds == "MFR2":
        labels = {}
        for line in (base / "mfr2_labels.txt").read_text(encoding="utf8").splitlines():
            name, index, kind = map(str.strip, line.split(","))
            labels[f"{name}/{name}_{int(index):04}.png"] = "U" if kind == "no-mask" else "M"
        expected = []
        for line in (base / "pairs.txt").read_text(encoding="utf8").splitlines():
            fields = line.split()
            if len(fields) == 3:
                fields.insert(2, fields[0])
            a, i, b, j = fields
            expected.append((f"{a}/{a}_{int(i):04}.png", f"{b}/{b}_{int(j):04}.png"))
    else:
        manifest = read_csv(base / "manifest.csv")
        labels = {r["rel_path"]: {"masked": "M", "unmasked": "U"}[r["mask_status"]]
                  for r in manifest}
        expected = [(r["path1"], r["path2"]) for r in read_csv(base / "pairs.csv")]
    if expected != [(r["path1"], r["path2"]) for r in rows]:
        raise ValueError("Pair order does not match original files")
    for row, pair in zip(rows, expected):
        if row["pair_type"] != "+".join(sorted(labels[p] for p in pair)):
            raise ValueError("Mask labels disagree")
    digests = defaultdict(list)
    for p in sorted(set(x for pair in expected for x in pair)):
        digests[hashlib.sha256((base / p).read_bytes()).digest()].append(p)
    return sorted(group for group in digests.values() if len(group) > 1)


def check_ids(ds, rows):
    for r in rows:
        for side in ("1", "2"):
            parts = r["path" + side].split("/")
            if parts[0 if ds == "MFR2" else 1] != r["id" + side]:
                raise ValueError("Identity disagrees with path")
        if int(r["is_same"]) != int(r["id1"] == r["id2"]) or r["path1"] == r["path2"]:
            raise ValueError("Inconsistent label or self-pair")


def split(rows, protocol, groups):
    indices = np.arange(len(rows))
    if protocol == "Pair10":
        for test in np.array_split(indices, 10):
            yield np.setdiff1d(indices, test), test
        return
    people = sorted({r[k] for r in rows for k in ("id1", "id2")})
    order = np.random.RandomState(42).permutation(people)
    ambiguous = set(p for group in groups for p in group)
    seen, keep = set(), []
    for i, r in enumerate(rows):
        key = frozenset([r["path1"], r["path2"]])
        if protocol == "Clean5" and (key in seen or key & ambiguous):
            continue
        keep.append(i)
        seen.add(key)
    for subset in np.array_split(order, 5):
        g = set(subset)
        train = [i for i in keep if rows[i]["id1"] not in g and rows[i]["id2"] not in g]
        test = [i for i in keep if rows[i]["id1"] in g and rows[i]["id2"] in g]
        yield np.array(train, dtype=int), np.array(test, dtype=int)


def calibrate(scores, y):
    if set(y) != {0, 1} or not np.isfinite(scores).all():
        raise ValueError("Calibration requires finite scores and both classes")
    valid = scores[scores > -50]
    if not len(valid):
        raise ValueError("No valid calibration scores")
    # Evaluate all 400 grid points simultaneously. First optimum breaks ties.
    grid = np.linspace(valid.min(), valid.max(), 400)
    correct = ((scores[:, None] >= grid) == y[:, None]).sum(axis=0)
    return grid[correct.argmax()]


def metrics(y, pred, scores):
    if set(y) != {0, 1}:
        raise ValueError("Both classes required to calculate TPR, TNR and AUC")
    pos, neg = scores[y == 1], scores[y == 0]
    wins = pos[:, None] - neg
    auc = ((wins > 0).sum() + (wins == 0).sum() / 2) / wins.size
    tp = int(pred[y == 1].sum())
    fp = int(pred[y == 0].sum())
    tn, fn = len(neg) - fp, len(pos) - tp
    tpr, tnr = tp / len(pos), tn / len(neg)
    return dict(TP=tp, FP=fp, TN=tn, FN=fn, Acc=100 * (tp + tn) / len(y),
                Precision=100 * tp / max(tp + fp, 1), Recall=100 * tpr,
                F1=200 * tp / (2 * tp + fp + fn), AUC=auc, TPR=100 * tpr,
                TNR=100 * tnr, BA=50 * (tpr + tnr))


def overlap(rows, tr, te, groups):
    alias = {p: g[0] for g in groups for p in g}

    def sets(idx):
        ids = {rows[i][k] for i in idx for k in ("id1", "id2")}
        paths = {rows[i][k] for i in idx for k in ("path1", "path2")}
        return ids, paths, {alias.get(p, p) for p in paths}

    a, b = sets(tr), sets(te)
    return dict(Cal=len(tr), Test=len(te), CalIDs=len(a[0]), TestIDs=len(b[0]),
                CalPaths=len(a[1]), TestPaths=len(b[1]), IDs=len(a[0] & b[0]),
                Paths=len(a[1] & b[1]), Content=len(a[2] & b[2]))


def audit(output, datasets=None, data=DATA):
    summary, folds, manifest = [], [], {}
    if not datasets:
        manifest = json.loads((data / "content_groups.json").read_text(encoding="utf8"))
    for ds, directory in [("MFR2", "mfr2/mfr2"), ("RMFRD_eval", "rmfrd_eval")]:
        reference = None
        for model in MODELS:
            rows = read_csv(data / f"predictions_{ds}_{model}.csv")
            check_ids(ds, rows)
            pairs = [(r["path1"], r["path2"], r["pair_type"], r["is_same"]) for r in rows]
            if reference is None:
                reference = pairs
                if datasets:
                    manifest[ds] = verify_raw(ds, datasets / directory, rows)
            elif pairs != reference:
                raise ValueError("Different pair lists across models")
            y = np.array([int(r["is_same"]) for r in rows])
            scores = np.array([float(r["score"]) for r in rows])
            if not np.isfinite(scores).all():
                raise ValueError("Non-finite scores")
            for protocol in ("Pair10", "Strict5", "Clean5"):
                records, indices, predictions = [], [], []
                base = dict(Dataset=ds, Model=model, Protocol=protocol)
                for n, (tr, te) in enumerate(split(rows, protocol, manifest[ds]), 1):
                    stats = overlap(rows, tr, te, manifest[ds])
                    if protocol != "Pair10" and (stats["IDs"] or stats["Paths"]):
                        raise ValueError("Identity or path shared across sets")
                    if protocol == "Clean5" and stats["Content"]:
                        raise ValueError("File content shared across sets")
                    thr = calibrate(scores[tr], y[tr])
                    pred = scores[te] >= thr
                    stats.update(metrics(y[te], pred, scores[te]))
                    records.append(dict(**base, Fold=n, Threshold=thr, **stats))
                    indices.extend(te)
                    predictions.extend(pred)
                if len(indices) != len(set(indices)):
                    raise ValueError("Test row used twice")
                pooled = metrics(y[indices], np.array(predictions), scores[indices])
                folds.extend(records)
                summary.append(dict(**base, Pairs=len(indices), **pooled,
                                    MeanAcc=np.mean([x["Acc"] for x in records]),
                                    MeanBA=np.mean([x["BA"] for x in records])))
    output.mkdir(exist_ok=True, parents=True)
    if datasets:
        (output / "content_groups.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf8")
    for name, table in [("audit_metrics.csv", summary), ("audit_folds.csv", folds)]:
        with (output / name).open("w", encoding="utf8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=table[0])
            writer.writeheader()
            writer.writerows(table)
    print(f"Computed {len(summary)} summaries and {len(folds)} folds")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", type=Path, help="Verify pairs and derive groups from files")
    parser.add_argument("--output", type=Path, default=HERE / "runs/audit")
    args = parser.parse_args()
    audit(args.output, args.datasets)
