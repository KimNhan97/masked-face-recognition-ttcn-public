from __future__ import annotations

import builtins
import csv
import importlib.util
import json
import math
import os
import platform
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import cv2
import face_recognition
import numpy as np
import psutil
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import KFold

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "ketqua" / "benchmark"
OUT_DIR.mkdir(parents=True, exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_mfr2_pairs(mfr2_root: Path) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Load MFR2 labels and official verification pairs."""
    labels: dict[tuple[str, int], str] = {}
    labels_file = mfr2_root / "mfr2_labels.txt"
    for line in labels_file.read_text(encoding="utf-8").splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) >= 3:
            labels[(parts[0], int(parts[1]))] = parts[2]

    def resolve_img(ident: str, idx: int) -> Path:
        matches = list((mfr2_root / ident).glob(f"{ident}_{idx:04d}.*"))
        if not matches:
            raise FileNotFoundError(f"Missing MFR2 image for {ident}_{idx:04d}")
        return matches[0]

    pairs: list[dict[str, Any]] = []
    unique_imgs: dict[str, str] = {}
    for line in (mfr2_root / "pairs.txt").read_text(encoding="utf-8").splitlines():
        tokens = line.split()
        if len(tokens) == 3:
            id1, i1, i2 = tokens[0], int(tokens[1]), int(tokens[2])
            id2 = id1
            is_same = 1
        elif len(tokens) == 4:
            id1, i1, id2, i2 = tokens[0], int(tokens[1]), tokens[2], int(tokens[3])
            is_same = 0
        else:
            continue

        p1 = resolve_img(id1, i1)
        p2 = resolve_img(id2, i2)
        m1 = "U" if labels.get((id1, i1), "") == "no-mask" else "M"
        m2 = "U" if labels.get((id2, i2), "") == "no-mask" else "M"
        pair_type = "+".join(sorted([m1, m2]))
        k1 = p1.relative_to(mfr2_root).as_posix()
        k2 = p2.relative_to(mfr2_root).as_posix()
        unique_imgs[k1] = str(p1)
        unique_imgs[k2] = str(p2)
        pairs.append({
            "id1": id1,
            "path1": k1,
            "id2": id2,
            "path2": k2,
            "is_same": is_same,
            "pair_type": pair_type,
        })
    return pairs, unique_imgs


def load_rmfrd_pairs(rmfrd_root: Path) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Load curated RMFRD subset pairs."""
    pairs: list[dict[str, Any]] = []
    unique_imgs: dict[str, str] = {}
    with (rmfrd_root / "pairs.csv").open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            k1 = row["path1"]
            k2 = row["path2"]
            unique_imgs[k1] = str(rmfrd_root / k1)
            unique_imgs[k2] = str(rmfrd_root / k2)
            pairs.append({
                "id1": row["id1"],
                "path1": k1,
                "id2": row["id2"],
                "path2": k2,
                "is_same": int(row["is_same"]),
                "pair_type": row["pair_type"],
            })
    return pairs, unique_imgs


def preprocess_112_rgb(bgr: np.ndarray) -> torch.Tensor:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (112, 112), interpolation=cv2.INTER_LINEAR)
    arr = (resized.astype(np.float32) / 255.0 - 0.5) / 0.5
    return torch.from_numpy(np.transpose(arr, (2, 0, 1))).unsqueeze(0).to(DEVICE)


def build_models() -> list[dict[str, Any]]:
    models: list[dict[str, Any]] = []

    # 1a. Baseline dlib (strict face detector)
    def dlib_strict(bgr: np.ndarray) -> np.ndarray | None:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        encs = face_recognition.face_encodings(rgb, num_jitters=1)
        if not encs:
            return None
        v = np.asarray(encs[0], dtype=np.float32)
        return v

    # 1b. Baseline dlib (forced full-crop fallback when HOG detector fails)
    def dlib_roi_fallback(bgr: np.ndarray) -> np.ndarray | None:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        encs = face_recognition.face_encodings(rgb, num_jitters=1)
        if not encs:
            h, w, _ = rgb.shape
            encs = face_recognition.face_encodings(rgb, known_face_locations=[(0, w, h, 0)])
        if not encs:
            return None
        return np.asarray(encs[0], dtype=np.float32)

    models.append({
        "name": "Baseline: dlib (strict)",
        "key": "dlib_strict",
        "dim": "128-D",
        "metric": "neg_l2",
        "extract": dlib_strict,
        "params_m": None,
        "ckpt_mb": None,
    })
    models.append({
        "name": "Baseline: dlib (ROI fallback)",
        "key": "dlib_roi",
        "dim": "128-D",
        "metric": "neg_l2",
        "extract": dlib_roi_fallback,
        "params_m": None,
        "ckpt_mb": None,
    })

    # 2. ElasticFace-Arc (ResNet-100 from ElasticFace/) & KD-MaskInv-HG (from masked-face-recognition-kd/)
    def load_iresnet_from(repo_dir: Path, alias: str) -> Any:
        saved_path = list(sys.path)
        saved_utils = sys.modules.pop("utils", None)
        try:
            sys.path.insert(0, str(repo_dir))
            spec = importlib.util.spec_from_file_location(alias, repo_dir / "backbones" / "iresnet.py")
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod.iresnet100
        finally:
            sys.path = saved_path
            if saved_utils is not None:
                sys.modules["utils"] = saved_utils
            else:
                sys.modules.pop("utils", None)

    ef_dir = ROOT / "ElasticFace"
    ef_iresnet = load_iresnet_from(ef_dir, "ef_iresnet_bench")
    kd_dir = ROOT / "masked-face-recognition-kd"
    kd_iresnet = load_iresnet_from(kd_dir, "kd_iresnet_bench")

    for label, key, net_builder, ckpt_path in [
        ("ElasticFace-Arc (iResNet100)", "elasticface_arc", ef_iresnet, ef_dir / "weights" / "ElasticFaceArcAug_backbone.pth"),
        ("Repo 1: KD-MaskInv (iResNet100)", "kd_maskinv_hg", kd_iresnet, kd_dir / "weights" / "MaskInvHG_backbone.pth"),
    ]:
        net = net_builder(num_features=512)
        net.load_state_dict(torch.load(ckpt_path, map_location=DEVICE))
        net.to(DEVICE).eval()
        params_m = sum(p.numel() for p in net.parameters()) / 1e6
        ckpt_mb = ckpt_path.stat().st_size / (1024 * 1024)

        def make_kd_fn(m: nn.Module) -> Callable[[np.ndarray], np.ndarray | None]:
            def _fn(bgr: np.ndarray) -> np.ndarray | None:
                t = preprocess_112_rgb(bgr)
                with torch.no_grad():
                    v = m(t).detach().cpu().numpy().flatten().astype(np.float32)
                n = float(np.linalg.norm(v))
                return v / n if n > 1e-12 else None
            return _fn

        models.append({
            "name": label,
            "key": key,
            "dim": "512-D",
            "metric": "cosine",
            "extract": make_kd_fn(net),
            "params_m": round(params_m, 2),
            "ckpt_mb": round(ckpt_mb, 2),
        })

    # 3. Repo 2: FocusFace (iResNet100 + Multi-task Contrastive Head)
    ff_dir = ROOT / "FocusFace"
    builtins.math = math
    builtins.torch = torch
    builtins.nn = nn
    builtins.Parameter = nn.Parameter
    if str(ff_dir) not in sys.path:
        sys.path.insert(0, str(ff_dir))
    spec = importlib.util.spec_from_file_location("focusface_model_bench", ff_dir / "model.py")
    ff_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ff_mod)

    ff_ckpt = ff_dir / "weights" / "focus_face_w_pretrained.mdl"
    ff_net = ff_mod.FocusFace(identities=85742)
    ff_net.load_state_dict(torch.load(ff_ckpt, map_location=DEVICE))
    ff_net.to(DEVICE).eval()
    # Note: FocusFace checkpoint stores fc classifier head (85742 x 512); backbone+head inference params exclude training-only ArcFace fc
    ff_infer_params = (
        sum(p.numel() for p in ff_net.model.parameters())
        + sum(p.numel() for p in ff_net.fc2.parameters())
    ) / 1e6
    ff_ckpt_mb = ff_ckpt.stat().st_size / (1024 * 1024)

    def ff_extract(bgr: np.ndarray) -> np.ndarray | None:
        t = preprocess_112_rgb(bgr)
        with torch.no_grad():
            _, e1, _, _ = ff_net(t, inference=True)
        v = e1.detach().cpu().numpy().flatten().astype(np.float32)
        n = float(np.linalg.norm(v))
        return v / n if n > 1e-12 else None

    models.append({
        "name": "Repo 2: FocusFace (iResNet100)",
        "key": "focusface",
        "dim": "512-D",
        "metric": "cosine",
        "extract": ff_extract,
        "params_m": round(ff_infer_params, 2),
        "ckpt_mb": round(ff_ckpt_mb, 2),
    })

    return models


def pair_score(e1: np.ndarray | None, e2: np.ndarray | None, metric: str) -> float:
    if e1 is None or e2 is None:
        return -99.0 if metric == "neg_l2" else -1.0
    if metric == "neg_l2":
        return -float(np.linalg.norm(e1 - e2))
    return float(np.dot(e1, e2))


def best_accuracy_threshold(scores: np.ndarray, labels: np.ndarray) -> float:
    valid_scores = scores[scores > -50.0]
    if len(valid_scores) == 0:
        return 0.0
    lo, hi = float(np.min(valid_scores)), float(np.max(valid_scores))
    grid = np.linspace(lo, hi, 400)
    best_thr = float(grid[0])
    best_acc = -1.0
    for thr in grid:
        acc = float(np.mean((scores >= thr).astype(int) == labels))
        if acc > best_acc:
            best_acc = acc
            best_thr = float(thr)
    return best_thr


def evaluate_pairs_10fold(
    pairs: list[dict[str, Any]],
    embeddings: dict[str, np.ndarray | None],
    metric: str,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    scores = np.array([pair_score(embeddings[p["path1"]], embeddings[p["path2"]], metric) for p in pairs], dtype=np.float64)
    labels = np.array([p["is_same"] for p in pairs], dtype=int)
    valid_mask = np.array(
        [(embeddings[p["path1"]] is not None) and (embeddings[p["path2"]] is not None) for p in pairs],
        dtype=bool,
    )

    kf = KFold(n_splits=10, shuffle=False)
    oof_preds = np.zeros_like(labels)
    fold_thrs: list[float] = []
    pair_thrs = np.zeros_like(scores)

    for train_idx, test_idx in kf.split(scores):
        thr = best_accuracy_threshold(scores[train_idx], labels[train_idx])
        fold_thrs.append(thr)
        oof_preds[test_idx] = (scores[test_idx] >= thr).astype(int)
        pair_thrs[test_idx] = thr

    acc = accuracy_score(labels, oof_preds) * 100.0
    prec = precision_score(labels, oof_preds, zero_division=0) * 100.0
    rec = recall_score(labels, oof_preds, zero_division=0) * 100.0
    f1 = f1_score(labels, oof_preds, zero_division=0) * 100.0
    tn, fp, fn, tp = confusion_matrix(labels, oof_preds, labels=[0, 1]).ravel()
    auc = roc_auc_score(labels, scores)

    # Subgroup accuracy (M+U, M+M)
    ptypes = np.array([p["pair_type"] for p in pairs])
    mu_mask = ptypes == "M+U"
    mm_mask = ptypes == "M+M"
    mu_acc = float(np.mean(oof_preds[mu_mask] == labels[mu_mask]) * 100.0) if np.any(mu_mask) else None
    mm_acc = float(np.mean(oof_preds[mm_mask] == labels[mm_mask]) * 100.0) if np.any(mm_mask) else None

    pred_rows = []
    for i, p in enumerate(pairs):
        pred_rows.append({
            "id1": p["id1"],
            "path1": p["path1"],
            "id2": p["id2"],
            "path2": p["path2"],
            "pair_type": p["pair_type"],
            "is_same": int(labels[i]),
            "valid_embeddings": int(valid_mask[i]),
            "score": round(float(scores[i]), 6),
            "fold_threshold": round(float(pair_thrs[i]), 6),
            "y_pred": int(oof_preds[i]),
        })

    summary = {
        "Accuracy (%)": round(acc, 2),
        "Precision (%)": round(prec, 2),
        "Recall (%)": round(rec, 2),
        "F1-score (%)": round(f1, 2),
        "ROC-AUC": round(float(auc), 4),
        "TP": int(tp),
        "FP": int(fp),
        "TN": int(tn),
        "FN": int(fn),
        "M+U Acc (%)": round(mu_acc, 2) if mu_acc is not None else None,
        "M+M Acc (%)": round(mm_acc, 2) if mm_acc is not None else None,
        "Mean CV Threshold": round(float(np.mean(fold_thrs)), 4),
        "Failed Pairs": int(np.sum(~valid_mask)),
    }
    return summary, pred_rows


def benchmark_speed_and_resources(
    extract_fn: Callable[[np.ndarray], np.ndarray | None],
    sample_bgrs: list[np.ndarray],
) -> dict[str, Any]:
    proc = psutil.Process(os.getpid())
    # Warmup on 10 real images
    for img in sample_bgrs[:10]:
        _ = extract_fn(img)

    ram_before_mb = proc.memory_info().rss / (1024 * 1024)
    proc.cpu_percent(interval=None)
    t0 = time.perf_counter()
    ram_peak_mb = ram_before_mb

    for i, img in enumerate(sample_bgrs):
        _ = extract_fn(img)
        if i % 10 == 0:
            cur_rss = proc.memory_info().rss / (1024 * 1024)
            if cur_rss > ram_peak_mb:
                ram_peak_mb = cur_rss

    elapsed = time.perf_counter() - t0
    cpu_pct = proc.cpu_percent(interval=None)
    avg_ms = (elapsed / len(sample_bgrs)) * 1000.0
    fps = len(sample_bgrs) / elapsed if elapsed > 0 else 0.0
    return {
        "Latency (ms)": round(avg_ms, 2),
        "FPS": round(fps, 2),
        "Process RSS Peak (MB)": round(ram_peak_mb, 1),
        "CPU (%)": round(cpu_pct, 1),
    }


def main() -> None:
    print("=" * 80)
    print("  CHUONG TRINH THUC NGHIEM & DANH GIA CHUAN HOA (MFR2 + RMFRD_EVAL)")
    print("=" * 80)
    print(f"Device: {DEVICE} | CPU: {platform.processor()} | PyTorch: {torch.__version__}")

    mfr2_root = ROOT / "datasets" / "mfr2" / "mfr2"
    rmfrd_root = ROOT / "datasets" / "rmfrd_eval"
    mfr2_pairs, mfr2_imgs = load_mfr2_pairs(mfr2_root)
    rmfrd_pairs, rmfrd_imgs = load_rmfrd_pairs(rmfrd_root)
    print(f"MFR2: {len(mfr2_imgs)} unique images, {len(mfr2_pairs)} pairs")
    print(f"RMFRD_eval: {len(rmfrd_imgs)} unique images, {len(rmfrd_pairs)} pairs")

    datasets = [
        ("MFR2", mfr2_pairs, mfr2_imgs),
        ("RMFRD_eval", rmfrd_pairs, rmfrd_imgs),
    ]

    # Preload 100 real images for speed/resource benchmarking
    speed_paths = sorted(mfr2_imgs.values())[:100]
    speed_bgrs = [cv2.imread(p) for p in speed_paths]
    speed_bgrs = [im for im in speed_bgrs if im is not None]

    models = build_models()
    detailed_rows: list[dict[str, Any]] = []
    cross_thresholds: dict[str, float] = {}

    for m in models:
        print(f"\n--- Evaluating: {m['name']} ---")
        speed_stats = benchmark_speed_and_resources(m["extract"], speed_bgrs)
        print("  Speed/Resource:", speed_stats)

        ds_embs: dict[str, dict[str, np.ndarray | None]] = {}
        for ds_name, pairs, unique_imgs in datasets:
            embs: dict[str, np.ndarray | None] = {}
            failed_imgs = 0
            for rel_k, full_p in unique_imgs.items():
                bgr = cv2.imread(full_p)
                vec = m["extract"](bgr) if bgr is not None else None
                if vec is None:
                    failed_imgs += 1
                embs[rel_k] = vec
            ds_embs[ds_name] = embs

            summary, pred_rows = evaluate_pairs_10fold(pairs, embs, m["metric"])
            pred_csv = OUT_DIR / f"predictions_{ds_name}_{m['key']}.csv"
            with pred_csv.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(pred_rows[0].keys()))
                writer.writeheader()
                writer.writerows(pred_rows)

            if ds_name == "MFR2":
                cross_thresholds[m["key"]] = summary["Mean CV Threshold"]

            # Also compute zero-shot cross-dataset accuracy on RMFRD using MFR2 threshold
            cross_acc = None
            if ds_name == "RMFRD_eval" and m["key"] in cross_thresholds:
                thr_mfr2 = cross_thresholds[m["key"]]
                scores_rm = np.array([pair_score(embs[p["path1"]], embs[p["path2"]], m["metric"]) for p in pairs])
                labels_rm = np.array([p["is_same"] for p in pairs])
                cross_acc = round(float(np.mean((scores_rm >= thr_mfr2).astype(int) == labels_rm) * 100.0), 2)

            row = {
                "Dataset": ds_name,
                "Pairs": len(pairs),
                "Model": m["name"],
                "Vector Dim": m["dim"],
                "Failed Images": failed_imgs,
                **summary,
                "Cross-Eval Acc from MFR2 thr (%)": cross_acc,
                **speed_stats,
                "Params (M)": m["params_m"],
                "Checkpoint (MB)": m["ckpt_mb"],
            }
            detailed_rows.append(row)
            print(
                f"  [{ds_name}] Acc={row['Accuracy (%)']}% | Prec={row['Precision (%)']}% | "
                f"Rec={row['Recall (%)']}% | F1={row['F1-score (%)']}% | AUC={row['ROC-AUC']} | "
                f"CM(TP={row['TP']},FP={row['FP']},TN={row['TN']},FN={row['FN']}) | FailedImgs={failed_imgs}"
            )

    # Save detailed CSV
    detailed_csv = OUT_DIR / "benchmark_detailed.csv"
    with detailed_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(detailed_rows[0].keys()))
        writer.writeheader()
        writer.writerows(detailed_rows)

    # Save root benchmark_results.csv (synced with detailed metrics)
    root_csv = ROOT / "benchmark_results.csv"
    root_fields = [
        "Dataset", "Model", "Vector Dim", "Accuracy (%)", "Precision (%)",
        "Recall (%)", "F1-score (%)", "ROC-AUC", "TP", "FP", "TN", "FN",
        "Latency (ms)", "FPS", "Process RSS Peak (MB)", "CPU (%)",
    ]
    with root_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=root_fields)
        writer.writeheader()
        for r in detailed_rows:
            writer.writerow({k: r[k] for k in root_fields})

    env_info = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "os": platform.platform(),
        "processor": platform.processor(),
        "cpu_count_logical": os.cpu_count(),
        "ram_total_gb": round(psutil.virtual_memory().total / (1024**3), 2),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "opencv": cv2.__version__,
        "device": str(DEVICE),
        "note_srt": (
            "Self-restrained-Triplet-Loss (SRT) repository only provides downstream SingleLayerModel EUM heads "
            "trained on InsightFace MXNet (model-r100-ii / model-mobilefacenet) embeddings. Because MXNet "
            "is unsupported on Python 3.12 Windows and upstream MXNet checkpoints are not included, SRT is not "
            "evaluated numerically in this benchmark rather than substituting synthetic delays or mismatched backbones."
        ),
    }
    (OUT_DIR / "environment_info.json").write_text(json.dumps(env_info, ensure_ascii=False, indent=2), encoding="utf-8")
    evaluate_identity_disjoint_from_predictions()
    print(f"\n[OK] Saved: {root_csv}")
    print(f"[OK] Saved: {detailed_csv}")
    print(f"[OK] Saved: {OUT_DIR / 'environment_info.json'}")


def _extract_ident(dataset_name: str, rel_path: str) -> str:
    parts = Path(rel_path).parts
    return parts[0] if dataset_name == "MFR2" else parts[1]


def evaluate_identity_disjoint_from_predictions() -> Path:
    """Evaluate strict 5-fold identity-disjoint CV (both ends in G_test vs G_train, 0 overlap) and export fold audit."""
    model_specs = [
        ("dlib_strict", "Baseline: dlib (strict)"),
        ("dlib_roi", "Baseline: dlib (ROI fallback)"),
        ("elasticface_arc", "ElasticFace-Arc (iResNet100)"),
        ("kd_maskinv_hg", "Repo 1: KD-MaskInv (iResNet100)"),
        ("focusface", "Repo 2: FocusFace (iResNet100)"),
    ]
    out_rows: list[dict[str, Any]] = []
    fold_audit_rows: list[dict[str, Any]] = []

    for ds_name in ("MFR2", "RMFRD_eval"):
        for mkey, mname in model_specs:
            pred_path = OUT_DIR / f"predictions_{ds_name}_{mkey}.csv"
            if not pred_path.exists():
                continue
            with pred_path.open("r", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            scores = np.array([float(r["score"]) for r in rows], dtype=np.float64)
            labels = np.array([int(r["is_same"]) for r in rows], dtype=int)
            id1s = np.array([_extract_ident(ds_name, r["path1"]) for r in rows])
            id2s = np.array([_extract_ident(ds_name, r["path2"]) for r in rows])
            all_ids = np.array(sorted(set(id1s) | set(id2s)))

            # 1) Audit original KFold(10, shuffle=False) overlap once per dataset
            if mkey == "kd_maskinv_hg":
                kf10 = KFold(n_splits=10, shuffle=False)
                for f_idx, (tr, te) in enumerate(kf10.split(rows), start=1):
                    tr_ids = {id1s[i] for i in tr} | {id2s[i] for i in tr}
                    te_ids = {id1s[i] for i in te} | {id2s[i] for i in te}
                    tr_imgs = {rows[i]["path1"] for i in tr} | {rows[i]["path2"] for i in tr}
                    te_imgs = {rows[i]["path1"] for i in te} | {rows[i]["path2"] for i in te}
                    fold_audit_rows.append({
                        "Protocol": "KFold(10, shuffle=False)",
                        "Dataset": ds_name,
                        "Fold": f_idx,
                        "Train_Pairs": len(tr),
                        "Train_Idents": len(tr_ids),
                        "Train_Images": len(tr_imgs),
                        "Test_Pairs": len(te),
                        "Test_Idents": len(te_ids),
                        "Test_Images": len(te_imgs),
                        "Overlap_Idents": len(tr_ids & te_ids),
                        "Overlap_Images": len(tr_imgs & te_imgs),
                    })

            # 2) Strict 5-fold identity-disjoint: test pairs must have BOTH id1, id2 in G_test;
            #    train pairs must have BOTH id1, id2 in G_train (guaranteed 0 identity & 0 image overlap).
            kf_id = KFold(n_splits=5, shuffle=True, random_state=42)
            all_preds: list[int] = []
            all_true: list[int] = []
            fold_thrs: list[float] = []
            for f_idx, (tr_id_idx, te_id_idx) in enumerate(kf_id.split(all_ids), start=1):
                g_tr = set(all_ids[tr_id_idx])
                g_te = set(all_ids[te_id_idx])
                tr_mask = np.isin(id1s, list(g_tr)) & np.isin(id2s, list(g_tr))
                te_mask = np.isin(id1s, list(g_te)) & np.isin(id2s, list(g_te))
                thr = best_accuracy_threshold(scores[tr_mask], labels[tr_mask])
                fold_thrs.append(thr)
                preds_f = (scores[te_mask] >= thr).astype(int)
                all_preds.extend(preds_f.tolist())
                all_true.extend(labels[te_mask].tolist())

                if mkey == "kd_maskinv_hg":
                    tr_i = np.where(tr_mask)[0]
                    te_i = np.where(te_mask)[0]
                    tr_ids = {id1s[i] for i in tr_i} | {id2s[i] for i in tr_i}
                    te_ids = {id1s[i] for i in te_i} | {id2s[i] for i in te_i}
                    tr_imgs = {rows[i]["path1"] for i in tr_i} | {rows[i]["path2"] for i in tr_i}
                    te_imgs = {rows[i]["path1"] for i in te_i} | {rows[i]["path2"] for i in te_i}
                    fold_audit_rows.append({
                        "Protocol": "Strict_5Fold_IdentityDisjoint",
                        "Dataset": ds_name,
                        "Fold": f_idx,
                        "Train_Pairs": int(np.sum(tr_mask)),
                        "Train_Idents": len(tr_ids),
                        "Train_Images": len(tr_imgs),
                        "Test_Pairs": int(np.sum(te_mask)),
                        "Test_Idents": len(te_ids),
                        "Test_Images": len(te_imgs),
                        "Overlap_Idents": len(tr_ids & te_ids),
                        "Overlap_Images": len(tr_imgs & te_imgs),
                    })

            y_true = np.array(all_true, dtype=int)
            y_pred = np.array(all_preds, dtype=int)
            tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
            tpr = (tp / (tp + fn) * 100.0) if (tp + fn) > 0 else 0.0
            tnr = (tn / (tn + fp) * 100.0) if (tn + fp) > 0 else 0.0
            bal_acc = (tpr + tnr) / 2.0
            out_rows.append({
                "Dataset": ds_name,
                "Model": mname,
                "Unique Identities": len(all_ids),
                "Evaluated Disjoint Pairs": len(y_true),
                "Accuracy (%)": round(accuracy_score(y_true, y_pred) * 100.0, 2),
                "Balanced Accuracy (%)": round(bal_acc, 2),
                "TPR / Recall (%)": round(tpr, 2),
                "TNR / Specificity (%)": round(tnr, 2),
                "Precision (%)": round(precision_score(y_true, y_pred, zero_division=0) * 100.0, 2),
                "F1-score (%)": round(f1_score(y_true, y_pred, zero_division=0) * 100.0, 2),
                "TP": int(tp),
                "FP": int(fp),
                "TN": int(tn),
                "FN": int(fn),
                "Mean ID-Disjoint Threshold": round(float(np.mean(fold_thrs)), 4),
            })

    out_csv = OUT_DIR / "benchmark_identity_disjoint.csv"
    if out_rows:
        with out_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
            writer.writeheader()
            writer.writerows(out_rows)
        print(f"[OK] Saved identity-disjoint CV summary: {out_csv}")

    audit_csv = OUT_DIR / "fold_overlap_audit.csv"
    if fold_audit_rows:
        with audit_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(fold_audit_rows[0].keys()))
            writer.writeheader()
            writer.writerows(fold_audit_rows)
        print(f"[OK] Saved fold overlap audit: {audit_csv}")
    return out_csv


if __name__ == "__main__":
    if "--identity-disjoint-only" in sys.argv:
        evaluate_identity_disjoint_from_predictions()
    else:
        main()
