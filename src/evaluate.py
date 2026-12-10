"""Fase 5: Evaluasi kuantitatif peta perubahan terhadap ground truth (labels/L1_labels.csv).

Menghitung:
1. Metrik utama sesuai Zhao et al. (2020, Section 2.3, Eq. 17):
   FA (%), TE (%), OA (%), Kappa (serta TP, TN, FP, FN) — gabungan 5 kota dan per kota.
2. Estimasi berbobot stratum (area-weighted) sesuai Olofsson et al. (2014):
   OA berbobot, SE(OA), dan 95% CI untuk memperhitungkan oversampling stratum top-5% DI.

Output:
- PR/fase5-evaluasi.txt
- output/L1/evaluation/metrics_overall.csv
- output/L1/evaluation/metrics_by_city.csv
- output/L1/evaluation/comparison_metrics.png
"""

import argparse
import csv
import math
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from config import LABELS_DIR, OUTPUT_DIR, PR_DIR
from preprocess import city_slug, output_tile_dir

METHODS = [
    ("logratio_ki_gaussian", "Log-ratio + K&I Gaussian"),
    ("signif_0.05",          "Omnibus + Signifikansi 5%"),
    ("signif_0.01",          "Omnibus + Signifikansi 1%"),
    ("cfar_pfa1e-2",         "Omnibus + CFAR (pfa=1e-2)"),
    ("gaussian_ki",          "Omnibus + K&I Gaussian"),
    ("weibull_ki",           "Omnibus + K&I Weibull"),
    ("gamma_ki",             "Omnibus + K&I Gamma"),
]


def load_samples_stratum(city):
    """Baca mapping id -> stratum dari output/L1/<slug>/samples/samples.csv."""
    p = output_tile_dir(city) / "samples" / "samples.csv"
    if not p.exists():
        return {}
    out = {}
    with open(p, newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            out[r["id"]] = r.get("stratum", "")
    return out


def load_labels(labels_csv):
    """Baca labels/L1_labels.csv dan lengkapi kolom stratum."""
    with open(labels_csv, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))

    strata_by_city = {}
    for r in rows:
        c = r["city"]
        if c not in strata_by_city:
            strata_by_city[c] = load_samples_stratum(c)
        r["stratum"] = strata_by_city[c].get(r["id"], "")
        r["row"] = int(r["row"])
        r["col"] = int(r["col"])
        r["label"] = (r.get("label") or "").strip().lower()
    return rows


def load_change_map(city, method_key):
    """Muat peta perubahan biner (0/1) untuk satu kota dan metode."""
    slug = city_slug(city)
    p = output_tile_dir(city) / "change_map" / f"{slug}_{method_key}.npz"
    if not p.exists():
        return None
    z = np.load(p)
    return (z["change"] != 0).astype(np.uint8)


def compute_metrics(y_true, y_pred):
    """Hitung metrik Zhao et al. (2020, Eq. 17) dari array biner 0/1."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    tp = int(np.sum((yt == 1) & (yp == 1)))
    tn = int(np.sum((yt == 0) & (yp == 0)))
    fp = int(np.sum((yt == 0) & (yp == 1)))
    fn = int(np.sum((yt == 1) & (yp == 0)))
    nc = tp + fn
    nu = tn + fp
    n = nc + nu
    if n == 0:
        return None

    fa = (fp / nu) if nu > 0 else float("nan")
    te = (fp + fn) / n
    oa = (tp + tn) / n
    pe = ((tp + fn) * (tp + fp) + (fp + tn) * (fn + tn)) / (n * n)
    kappa = ((oa - pe) / (1.0 - pe)) if (1.0 - pe) > 1e-12 else float("nan")
    prec = (tp / (tp + fp)) if (tp + fp) > 0 else float("nan")
    rec = (tp / nc) if nc > 0 else float("nan")
    f1 = (2 * prec * rec / (prec + rec)) if (np.isfinite(prec) and np.isfinite(rec) and (prec + rec) > 0) else float("nan")

    return {
        "N": n, "Nc": nc, "Nu": nu,
        "TP": tp, "TN": tn, "FP": fp, "FN": fn,
        "FA_pct": 100.0 * fa,
        "TE_pct": 100.0 * te,
        "OA_pct": 100.0 * oa,
        "Kappa": kappa,
        "Precision_pct": 100.0 * prec,
        "Recall_pct": 100.0 * rec,
        "F1_pct": 100.0 * f1,
    }


def compute_stratified_oa(records, top_weight=0.05):
    """Estimasi OA berbobot stratum (Olofsson et al., 2014) untuk stratum top5 vs non-top5."""
    s_top = [r for r in records if r["stratum"] == "top5"]
    s_bg = [r for r in records if r["stratum"] != "top5"]
    if len(s_top) < 2 or len(s_bg) < 2:
        return None

    weights = [(1.0 - top_weight, s_bg), (top_weight, s_top)]
    oa_w = 0.0
    var_oa = 0.0
    for w_h, group in weights:
        nh = len(group)
        p_h = sum(1 for r in group if r["y_true"] == r["y_pred"]) / nh
        oa_w += w_h * p_h
        var_oa += (w_h ** 2) * (p_h * (1.0 - p_h)) / (nh - 1)

    se_oa = math.sqrt(var_oa)
    return {
        "OA_weighted_pct": 100.0 * oa_w,
        "SE_OA_pct": 100.0 * se_oa,
        "CI95_pct": 100.0 * 1.96 * se_oa,
        "n_bg": len(s_bg),
        "n_top5": len(s_top),
    }


def write_csv(path, rows, fieldnames):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fieldnames})


def plot_comparison(overall_rows, out_path):
    """Buat grafik 2x2 perbandingan FA, TE, OA, dan Kappa antar 7 metode."""
    labels = [r["method_name"] for r in overall_rows]
    x = np.arange(len(labels))
    colors = ["#7f8c8d", "#95a5a6", "#7f8c8d", "#e67e22", "#3498db", "#2ecc71", "#c0392b"]

    specs = [
        ("FA_pct", "False Alarm Rate — FA (%)\n(lebih rendah lebih baik)"),
        ("TE_pct", "Total Error — TE (%)\n(lebih rendah lebih baik)"),
        ("OA_pct", "Overall Accuracy — OA (%)\n(lebih tinggi lebih baik)"),
        ("Kappa",  "Kappa Coefficient\n(lebih tinggi lebih baik)"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5))
    for ax, (key, title) in zip(axes.flat, specs):
        vals = [float(r[key]) if np.isfinite(r[key]) else 0.0 for r in overall_rows]
        bars = ax.barh(x, vals, color=colors[:len(vals)], edgecolor="black", linewidth=0.5)
        ax.set_yticks(x)
        ax.set_yticklabels(labels, fontsize=9)
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.grid(axis="x", linestyle="--", alpha=0.4)
        for bar, v in zip(bars, vals):
            fmt = f"{v:.4f}" if key == "Kappa" else f"{v:.2f}%"
            ax.text(v + (max(vals) * 0.015 if max(vals) > 0 else 0.01),
                    bar.get_y() + bar.get_height() / 2, fmt,
                    va="center", fontsize=8)
        if key != "Kappa":
            ax.set_xlim(0, max(vals) * 1.18 if max(vals) > 0 else 1.0)
        else:
            lo = min(0.0, min(vals) * 1.15)
            hi = max(vals) * 1.2 if max(vals) > 0 else 1.0
            ax.set_xlim(lo, hi)

    fig.suptitle("Evaluasi Kuantitatif Change Detection (Gabungan 5 Kota — Eel River)",
                 fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="Fase 5: Evaluasi hasil change detection terhadap ground truth.")
    ap.add_argument("--labels", default=str(LABELS_DIR / "L1_labels.csv"))
    ap.add_argument("--out-dir", default=str(OUTPUT_DIR / "L1" / "evaluation"))
    ap.add_argument("--report", default=str(PR_DIR / "fase5-evaluasi.txt"))
    a = ap.parse_args()

    labels_path = Path(a.labels)
    if not labels_path.exists():
        raise SystemExit(f"File label tidak ditemukan: {labels_path}")

    rows = load_labels(labels_path)
    counts_all = Counter(r["label"] for r in rows)
    valid_rows = [r for r in rows if r["label"] in ("0", "1")]
    cities = sorted({r["city"] for r in rows})

    # Muat peta perubahan untuk tiap kota dan metode
    maps = {}
    for c in cities:
        maps[c] = {}
        for mkey, _ in METHODS:
            maps[c][mkey] = load_change_map(c, mkey)

    overall_rows = []
    by_city_rows = []

    for mkey, mname in METHODS:
        all_recs = []
        for c in cities:
            cmap = maps[c][mkey]
            if cmap is None:
                continue
            c_rows = [r for r in valid_rows if r["city"] == c]
            c_recs = []
            for r in c_rows:
                yt = int(r["label"])
                yp = int(cmap[r["row"], r["col"]])
                rec = {"city": c, "y_true": yt, "y_pred": yp, "stratum": r["stratum"]}
                c_recs.append(rec)
                all_recs.append(rec)

            m_city = compute_metrics([x["y_true"] for x in c_recs],
                                     [x["y_pred"] for x in c_recs])
            if m_city:
                by_city_rows.append({"city": c, "method": mkey, "method_name": mname, **m_city})

        m_all = compute_metrics([x["y_true"] for x in all_recs],
                                [x["y_pred"] for x in all_recs])
        sw = compute_stratified_oa(all_recs) or {}
        if m_all:
            overall_rows.append({"method": mkey, "method_name": mname, **m_all, **sw})

    # Simpan CSV & Grafik
    out_dir = Path(a.out_dir)
    overall_fields = [
        "method", "method_name", "N", "Nc", "Nu", "TP", "TN", "FP", "FN",
        "FA_pct", "TE_pct", "OA_pct", "Kappa", "Precision_pct", "Recall_pct", "F1_pct",
        "OA_weighted_pct", "SE_OA_pct", "CI95_pct", "n_bg", "n_top5",
    ]
    city_fields = [
        "city", "method", "method_name", "N", "Nc", "Nu", "TP", "TN", "FP", "FN",
        "FA_pct", "TE_pct", "OA_pct", "Kappa", "Precision_pct", "Recall_pct", "F1_pct",
    ]
    write_csv(out_dir / "metrics_overall.csv", overall_rows, overall_fields)
    write_csv(out_dir / "metrics_by_city.csv", by_city_rows, city_fields)
    fig_path = out_dir / "comparison_metrics.png"
    plot_comparison(overall_rows, fig_path)

    # Susun laporan teks rapi
    lines = []
    lines.append("LAPORAN FASE 5 - EVALUASI KUANTITATIF TERHADAP GROUND TRUTH")
    lines.append("=" * 84)
    lines.append(f"Sumber label : {labels_path}")
    lines.append(f"Total sampel : {len(rows)}  "
                 f"(berubah[1]={counts_all['1']}, tidak[0]={counts_all['0']}, "
                 f"ragu[u]={counts_all['u']}, kosong={counts_all['']})")
    lines.append(f"Sampel valid : {len(valid_rows)} (label 'u' dan kosong dikecualikan dari OA/Kappa)")
    lines.append("")

    lines.append("DISTRIBUSI LABEL PER KOTA")
    lines.append("-" * 84)
    lines.append(f"{'Kota':18s} {'Total':>6s} {'Berubah(1)':>11s} {'Tidak(0)':>10s} {'Ragu(u)':>9s} {'Valid':>7s}")
    for c in cities:
        cc = Counter(r["label"] for r in rows if r["city"] == c)
        val = cc["1"] + cc["0"]
        lines.append(f"{c:18s} {sum(cc.values()):6d} {cc['1']:11d} {cc['0']:10d} {cc['u']:9d} {val:7d}")
    lines.append("")

    lines.append("A. EVALUASI GABUNGAN 5 KOTA (Eq. 17 — Zhao et al., 2020)")
    lines.append("-" * 84)
    lines.append(f"{'Metode':28s} {'TP':>4s} {'TN':>4s} {'FP':>4s} {'FN':>4s} "
                 f"{'FA(%)':>7s} {'TE(%)':>7s} {'OA(%)':>7s} {'Kappa':>8s}")
    for r in overall_rows:
        lines.append(f"{r['method_name']:28s} {r['TP']:4d} {r['TN']:4d} {r['FP']:4d} {r['FN']:4d} "
                     f"{r['FA_pct']:7.2f} {r['TE_pct']:7.2f} {r['OA_pct']:7.2f} {r['Kappa']:8.4f}")
    lines.append("")

    lines.append("B. ESTIMASI OA BERBOBOT STRATUM (Olofsson et al., 2014; W_bg=0.95, W_top5=0.05)")
    lines.append("-" * 84)
    lines.append(f"{'Metode':28s} {'OA_w(%)':>9s} {'SE(%)':>8s} {'±95%CI':>8s} {'n_bg':>6s} {'n_top5':>7s}")
    for r in overall_rows:
        if "OA_weighted_pct" in r:
            lines.append(f"{r['method_name']:28s} {r['OA_weighted_pct']:9.2f} "
                         f"{r['SE_OA_pct']:8.2f} {r['CI95_pct']:8.2f} "
                         f"{r['n_bg']:6d} {r['n_top5']:7d}")
    lines.append("")

    lines.append("C. EVALUASI PER KOTA (Eq. 17 — Zhao et al., 2020)")
    lines.append("-" * 84)
    for c in cities:
        c_sub = [r for r in by_city_rows if r["city"] == c]
        if not c_sub:
            continue
        lines.append(f"Kota: {c} (N={c_sub[0]['N']}, Nc={c_sub[0]['Nc']}, Nu={c_sub[0]['Nu']})")
        lines.append(f"  {'Metode':28s} {'TP':>3s} {'TN':>3s} {'FP':>3s} {'FN':>3s} "
                     f"{'FA(%)':>7s} {'TE(%)':>7s} {'OA(%)':>7s} {'Kappa':>8s}")
        for r in c_sub:
            k_str = f"{r['Kappa']:8.4f}" if np.isfinite(r["Kappa"]) else "     NaN"
            lines.append(f"  {r['method_name']:28s} {r['TP']:3d} {r['TN']:3d} {r['FP']:3d} {r['FN']:3d} "
                         f"{r['FA_pct']:7.2f} {r['TE_pct']:7.2f} {r['OA_pct']:7.2f} {k_str}")
        lines.append("")

    report_text = "\n".join(lines) + "\n"
    report_path = Path(a.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report_text, encoding="utf-8")

    print(report_text)
    print(f"Laporan disimpan : {report_path}")
    print(f"CSV overall      : {out_dir / 'metrics_overall.csv'}")
    print(f"CSV per kota     : {out_dir / 'metrics_by_city.csv'}")
    print(f"Grafik           : {fig_path}")


if __name__ == "__main__":
    main()
