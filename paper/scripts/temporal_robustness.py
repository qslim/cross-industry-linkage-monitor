#!/usr/bin/env python3
"""多时段滚动稳健性检验(生成 tables/temporal_robustness.tex)。

固定校准起点(2014 年初),滚动验证窗口;每个窗口都按主协议重新估计联动图/谱基/残差模型,
并以该窗口校准期分数 0.99 分位为阈值,风险标签不参与调参。对比图 Laplacian 多尺度方法
相对无图、随机图(3 种子均值)、置乱图的 AUPRC 差值,以及各窗口主方法的 AUPRC/AUROC。

只读 paper/data 缓存,产出仅写入 paper/tables/temporal_robustness.tex,不改其他论文产物。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
import sys
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "paper" / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "paper" / "scripts"))
import finance_case_graphspecad as fc

SPLITS = [
    ("2017-12-31", "2018-01-01", "2020-12-31", "2018--2020"),
    ("2018-12-31", "2019-01-01", "2021-12-31", "2019--2021"),
    ("2019-12-31", "2020-01-01", "2022-12-31", "2020--2022"),
    ("2020-12-31", "2021-01-01", "2023-12-31", "2021--2023"),
    ("2021-12-31", "2022-01-01", "2024-12-31", "2022--2024"),
    ("2022-12-31", "2023-01-01", "2026-04-30", "2023--2026"),
]
RANDOM_SEEDS = (0, 1, 2)


def _ap(tr, te, labels, graph_mode, basis_method, rs=7):
    bundle = fc.multiscale_hbos(
        "x", tr, te, patch_sizes=fc.PATCH_SIZES, top_k=5,
        graph_mode=graph_mode, basis_method=basis_method,
        random_state=rs, threshold_quantile=0.99,
    )
    mask = np.asarray(bundle.test_mask, bool) & np.isfinite(bundle.test_score)
    ap = average_precision_score(labels[mask], bundle.test_score[mask])
    au = roc_auc_score(labels[mask], bundle.test_score[mask])
    return ap, au


def main() -> None:
    data_dir = ROOT / "paper" / "data"
    prices = pd.read_csv(data_dir / "ths_industry_close.csv", index_col=0, parse_dates=True)
    csi = pd.read_csv(data_dir / "csi300_close.csv", index_col=0, parse_dates=True)
    prices.index.name = "日期"; csi.index.name = "日期"

    lines = [
        r"\begin{tabular}{lrrrrr}", r"\toprule",
        r"验证窗口 & AUPRC & AUROC & 较无图 & 较随机 & 较置乱 \\", r"\midrule",
    ]
    for cal_end, vs, ve, label in SPLITS:
        returns, csi_ret = fc.make_returns(prices, csi, cal_end, min_train_days=220)
        train = returns.loc[:cal_end]; test = returns.loc[vs:ve]
        labels = (csi_ret.loc[test.index].abs() >= 3.0).to_numpy()
        tr = train.to_numpy(np.float64); te = test.to_numpy(np.float64)
        m_ap, m_au = _ap(tr, te, labels, "correlation", "exact")
        n_ap, _ = _ap(tr, te, labels, "correlation", "identity")
        r_ap = float(np.mean([_ap(tr, te, labels, "random", "exact", rs=s)[0] for s in RANDOM_SEEDS]))
        p_ap, _ = _ap(tr, te, labels, "permuted", "exact")
        lines.append(
            f"{label} & {m_ap:.4f} & {m_au:.4f} & {m_ap-n_ap:+.4f} & {m_ap-r_ap:+.4f} & {m_ap-p_ap:+.4f} \\\\"
        )
        print(f"{label}: AUPRC={m_ap:.4f} AUROC={m_au:.4f} dNoGraph={m_ap-n_ap:+.4f} dRandom={m_ap-r_ap:+.4f} dPermuted={m_ap-p_ap:+.4f}")
    lines += [r"\bottomrule", r"\end{tabular}"]
    out = ROOT / "paper" / "tables" / "temporal_robustness.tex"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[temporal] wrote {out}")


if __name__ == "__main__":
    main()
