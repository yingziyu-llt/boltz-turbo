#!/usr/bin/env python3
"""Evaluate Two-Stage Molecular-Level Funnel Screening (Scout -> Top-k% -> Precision Scorer) on HSP90."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "analysis"))

from eval_hsp90 import load_hsp90_labels, pearson, spearman  # noqa: E402


def auroc(y_true: np.ndarray, scores: np.ndarray) -> float:
    pos = scores[y_true == 1]
    neg = scores[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    diffs = pos[:, None] - neg[None, :]
    return float((np.sum(diffs > 0) + 0.5 * np.sum(diffs == 0)) / (len(pos) * len(neg)))


def average_precision(y_true: np.ndarray, scores: np.ndarray) -> float:
    n_pos = int(y_true.sum())
    if n_pos == 0:
        return float("nan")
    order = np.argsort(-scores, kind="mergesort")
    y_sorted = y_true[order]
    tp = np.cumsum(y_sorted)
    ranks = np.arange(1, len(y_sorted) + 1)
    return float(np.sum((tp / ranks) * y_sorted) / n_pos)


def ef_and_recall_at_frac(y_true: np.ndarray, scores: np.ndarray, frac: float) -> tuple[float, float, int]:
    n = len(y_true)
    k = max(1, int(round(n * frac)))
    n_pos = int(y_true.sum())
    if n_pos == 0:
        return float("nan"), float("nan"), 0
    order = np.argsort(-scores, kind="mergesort")
    hits = int(y_true[order[:k]].sum())
    recall = hits / n_pos
    ef = (hits / k) / (n_pos / n)
    return float(ef), float(recall), hits


def get_score_vec(scores_dict: dict, ligs: list[str], score_key: str) -> np.ndarray:
    if score_key == "prob":
        return np.array([float(scores_dict[k]["affinity_probability_binary"]) for k in ligs], dtype=float)
    if score_key == "neg_val":
        return np.array([-float(scores_dict[k]["affinity_pred_value"]) for k in ligs], dtype=float)
    raise ValueError(f"Unknown score_key: {score_key}")


def evaluate_funnel(
    ligs: list[str],
    y_true: np.ndarray,
    s1_scores: np.ndarray,
    s2_scores: np.ndarray,
    s1_time: float,
    s2_time: float,
    promote_frac: float,
    stock_ref_time: float,
) -> dict:
    n = len(ligs)
    k_prom = max(1, int(round(n * promote_frac)))
    s1_order = np.argsort(-s1_scores, kind="mergesort")
    promoted_idx = s1_order[:k_prom]
    rejected_idx = s1_order[k_prom:]

    # Promoted molecules are ranked at the top using Stage-2 score;
    # rejected molecules sit below them ordered by Stage-1 score.
    s2_prom_scores = s2_scores[promoted_idx]
    s1_rej_scores = s1_scores[rejected_idx]
    offset = float(np.max(s1_rej_scores) - np.min(s2_prom_scores) + 1.0) if len(rejected_idx) > 0 else 0.0

    combined = np.empty(n, dtype=float)
    combined[promoted_idx] = s2_prom_scores + offset
    combined[rejected_idx] = s1_rej_scores

    ef10, rec10, hits10 = ef_and_recall_at_frac(y_true, combined, 0.10)
    _, rec_prom, hits_prom = ef_and_recall_at_frac(y_true, s1_scores, promote_frac)
    eff_s_mol = s1_time + (k_prom / n) * s2_time

    return {
        "promote_frac": promote_frac,
        "promoted_n": k_prom,
        "stage1_recall_at_promote": round(rec_prom, 4),
        "stage1_hits_at_promote": hits_prom,
        "eff_s_mol": round(eff_s_mol, 4),
        "eff_speedup_vs_stock": round(stock_ref_time / eff_s_mol, 3),
        "eff_speedup_vs_stage2": round(s2_time / eff_s_mol, 3),
        "auroc": round(auroc(y_true, combined), 4),
        "ap": round(average_precision(y_true, combined), 4),
        "ef10": round(ef10, 4),
        "recall10": round(rec10, 4),
        "hits10": hits10,
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate Two-Stage Funnel Screening on HSP90.")
    parser.add_argument("--dir", type=Path, required=True)
    parser.add_argument("--stage2", type=str, default="dpm2m_16_affkern_tc05")
    parser.add_argument(
        "--labels-csv",
        type=Path,
        default=Path("/lustre3/lhlai_pkuhpc/llt/hsp90_affinity/hsp90_labels_primary.csv"),
    )
    parser.add_argument("--stock-ref-s-mol", type=float, default=17.651, help="H800 stock_200 s/mol reference")
    args = parser.parse_args()

    labels = load_hsp90_labels(args.labels_csv)
    summary = json.loads((args.dir / "summary.json").read_text())
    runs = {r["label"]: r for r in summary["runs"]}
    assert args.stage2 in runs, f"Stage-2 '{args.stage2}' not in {list(runs)}"

    s2_run = runs[args.stage2]
    ligs = sorted(k for k in s2_run["scores"] if k in labels)
    y100 = np.array([1 if labels[k]["ic50_uM"] <= 0.1 and labels[k]["relation"] != ">" else 0 for k in ligs])
    y1u = np.array([1 if labels[k]["ic50_uM"] <= 1.0 and labels[k]["relation"] != ">" else 0 for k in ligs])

    s2_time = float(s2_run["gpu_seconds_per_molecule"])
    promote_fracs = [0.15, 0.20, 0.25, 0.30, 0.40, 0.50]

    report = {
        "n_ligands": len(ligs),
        "actives_le_100nM": int(y100.sum()),
        "actives_le_1uM": int(y1u.sum()),
        "stage2_config": args.stage2,
        "stage2_s_mol": round(s2_time, 4),
        "stock_ref_s_mol": args.stock_ref_s_mol,
        "standalone": {},
        "funnels": {},
    }

    print(f"=== HSP90 Two-Stage Funnel Evaluation (N={len(ligs)}, <=100nM={y100.sum()}, <=1uM={y1u.sum()}) ===")
    for lbl, r in runs.items():
        t = float(r["gpu_seconds_per_molecule"])
        n = r["molecules"]
        s_fwd = r["stages"]["structure"]["model_forward_seconds"] / n
        a_fwd = r["stages"]["affinity"]["model_forward_seconds"] / n
        entry = {
            "s_mol": round(t, 4),
            "speedup_vs_stock": round(args.stock_ref_s_mol / t, 3),
            "struct_fwd_s_mol": round(s_fwd, 4),
            "aff_fwd_s_mol": round(a_fwd, 4),
            "peak_allocated_gib": round(float(r.get("peak_allocated_gib", 0.0)), 3),
            "all_cache_hits": bool(r.get("all_cache_hits", False)),
        }
        for skey in ("prob", "neg_val"):
            sc = get_score_vec(r["scores"], ligs, skey)
            s2_sc = get_score_vec(s2_run["scores"], ligs, skey)
            ef10_100, rec10_100, hits10_100 = ef_and_recall_at_frac(y100, sc, 0.10)
            ef10_1u, rec10_1u, hits10_1u = ef_and_recall_at_frac(y1u, sc, 0.10)
            rec_curve_100 = {f"R@{int(f*100)}": round(ef_and_recall_at_frac(y100, sc, f)[1], 4) for f in promote_fracs}
            entry[skey] = {
                "vs_stage2_spearman": round(spearman(sc, s2_sc), 4),
                "vs_stage2_pearson": round(pearson(sc, s2_sc), 4),
                "100nM_auroc": round(auroc(y100, sc), 4),
                "100nM_ap": round(average_precision(y100, sc), 4),
                "100nM_ef10": round(ef10_100, 4),
                "100nM_hits10": hits10_100,
                "100nM_recall_curve": rec_curve_100,
                "1uM_auroc": round(auroc(y1u, sc), 4),
                "1uM_ap": round(average_precision(y1u, sc), 4),
                "1uM_ef10": round(ef10_1u, 4),
            }
        report["standalone"][lbl] = entry
        p = entry["prob"]
        v = entry["neg_val"]
        print(
            f"[STANDALONE] {lbl:24s} | {t:5.3f}s/mol ({entry['speedup_vs_stock']:.2f}x) "
            f"S_fwd={s_fwd:.2f}s A_fwd={a_fwd:.2f}s | "
            f"prob: 100nM AUROC={p['100nM_auroc']:.3f} AP={p['100nM_ap']:.3f} EF10={p['100nM_ef10']:.2f}x (R@25={p['100nM_recall_curve']['R@25']:.2f}, R@30={p['100nM_recall_curve']['R@30']:.2f}) | "
            f"-val: AUROC={v['100nM_auroc']:.3f} EF10={v['100nM_ef10']:.2f}x"
        )

    for lbl, r in runs.items():
        if lbl == args.stage2:
            continue
        s1_time = float(r["gpu_seconds_per_molecule"])
        report["funnels"][lbl] = {}
        for skey in ("prob", "neg_val"):
            s1_sc = get_score_vec(r["scores"], ligs, skey)
            s2_sc = get_score_vec(s2_run["scores"], ligs, skey)
            rows_100 = [
                evaluate_funnel(ligs, y100, s1_sc, s2_sc, s1_time, s2_time, f, args.stock_ref_s_mol)
                for f in promote_fracs
            ]
            rows_1u = [
                evaluate_funnel(ligs, y1u, s1_sc, s2_sc, s1_time, s2_time, f, args.stock_ref_s_mol)
                for f in promote_fracs
            ]
            report["funnels"][lbl][skey] = {"100nM": rows_100, "1uM": rows_1u}
            print(f"\n[FUNNEL {lbl} -> {args.stage2} | score={skey} | <=100nM]")
            for row in rows_100:
                print(
                    f"  Top {int(row['promote_frac']*100):2d}% (n={row['promoted_n']:3d}) | "
                    f"eff={row['eff_s_mol']:5.3f}s/mol ({row['eff_speedup_vs_stock']:.2f}x vs stock, {row['eff_speedup_vs_stage2']:.2f}x vs S2) | "
                    f"S1_Rec={row['stage1_recall_at_promote']:.3f} | "
                    f"EF10={row['ef10']:.2f}x (hits={row['hits10']}) AP={row['ap']:.3f} AUROC={row['auroc']:.3f}"
                )

    out_path = args.dir / "funnel_eval.json"
    out_path.write_text(json.dumps(report, indent=2))
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
