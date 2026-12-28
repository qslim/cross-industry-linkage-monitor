#!/usr/bin/env python3
"""把 finance_revision_experiments.py 的结果整理为论文表格, 并重绘图 2 与附录图 A2、A3.

读取 paper/results/*.csv 与 paper/data 缓存, 写入 paper/tables/*_paper.tex 与 paper/figures/*.pdf.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT, ROOT / "paper" / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import finance_case_graphspecad as fc  # noqa: E402
import finance_revision_experiments as rv  # noqa: E402

TABLES = ROOT / "paper" / "tables"
DATA = ROOT / "paper" / "data"
FIGURES = ROOT / "paper" / "figures"
RESULTS = ROOT / "paper" / "results"


# 事件简称: 正文 §5.2、表6 与附录表 A11 统一使用. 只规范名称, 锚定日与窗口仍以 data/external_events.csv 为准.
EVENT_SHORT_NAMES = {
    "X1": "武汉封城", "X2": "海外疫情扩散", "X3": "2020年7月急涨", "X4": "核心资产回调", "X5": "双减政策",
    "X6": "俄乌冲突", "X7": "上海封控", "X8": "2022年10月急跌", "X9": "防疫政策优化预期", "X10": "印花税减半",
    "X11": "微盘股流动性冲击", "X12": "政策组合拳", "X13": "对等关税",
}


def match_events(external: pd.DataFrame, library: pd.DataFrame) -> list:
    """外部事件与规则事件的对应: 外部事件窗口 [锚定日-5, 锚定日+10] 与规则事件窗口有重叠."""
    pre = int(rv.EVENT_RULES["pre_days"])
    union = library[library["规则"] == "U"]
    return [(x["事件编号"], u["事件编号"]) for _, x in external.iterrows() for _, u in union.iterrows()
            if int(x["起点位置"]) - pre <= int(u["终点位置"]) and int(x["终点位置"]) >= int(u["起点位置"])]


def read(name: str) -> pd.DataFrame:
    return pd.read_csv(RESULTS / f"{name}.csv", encoding="utf-8-sig")


def fmt(x, d=4):
    if isinstance(x, str):
        return fc.latex_escape(x)
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "--"
    return f"{x:.{d}f}"


def escape_outside_math(text: str) -> str:
    """转义 LaTeX 特殊字符, 但保留 $...$ 内的数学排版."""
    parts = str(text).split("$")
    return "$".join(p if i % 2 else fc.latex_escape(p) for i, p in enumerate(parts))


def write_rows(path: Path, header: list, rows: list, align: str) -> None:
    lines = [r"\begin{tabular}{%s}" % align, r"\toprule", " & ".join(header) + r" \\", r"\midrule"]
    lines += [" & ".join(r) + r" \\" for r in rows]
    lines += [r"\bottomrule", r"\end{tabular}"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def make_event_heatmap_paper(path: Path, bundle, case: dict, events, plt) -> None:
    dates = case["test"].index
    score = pd.Series(bundle.test_score, index=dates)
    cols = {}
    for code, start, end in events:
        win = score.loc[pd.Timestamp(start): pd.Timestamp(end)]
        peak = win.idxmax()
        cols[f"{code}\n{peak.strftime('%Y-%m-%d')}"] = fc.channel_tv_contribution(bundle.detector, case["test"].loc[peak].to_numpy(), case["test"].columns)
    frame = pd.DataFrame(cols).fillna(0.0)
    selected = frame.max(axis=1).sort_values(ascending=False).head(10).index
    matrix = frame.loc[selected]
    fig, ax = plt.subplots(figsize=(7.1, 3.9))
    # pcolormesh 以矢量色块输出 (imshow 在 PDF 中为位图)
    image = ax.pcolormesh(matrix.to_numpy(), cmap="Greys", edgecolors="none")
    ax.invert_yaxis()
    ax.set_xticks(np.arange(matrix.shape[1]) + 0.5)
    ax.set_xticklabels(matrix.columns, rotation=35, ha="right", rotation_mode="anchor")
    ax.set_yticks(np.arange(matrix.shape[0]) + 0.5)
    ax.set_yticklabels(matrix.index)
    ax.set_xlabel("规则事件峰值日")
    ax.set_ylabel("贡献行业")
    cbar = fig.colorbar(image, ax=ax, fraction=0.035, pad=0.02)
    cbar.set_label("图总变差贡献")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def make_figures():
    """重绘图2与图A2、A3 (图1与图A1由 finance_case_graphspecad.py 绘制)."""
    import matplotlib
    matplotlib.use("Agg")
    plt = fc.configure_matplotlib()
    plt.rcParams.update({"font.size": 10, "axes.labelsize": 11, "legend.fontsize": 10, "xtick.labelsize": 10, "ytick.labelsize": 10})
    case = rv.load_case()
    lib = pd.read_csv(DATA / "event_library.csv", encoding="utf-8-sig")
    union = [(row["事件编号"], row["起点"], row["终点"]) for _, row in lib[lib["规则"] == "U"].iterrows()]
    fc.EVENTS = tuple(union)
    train_np = case["train"].to_numpy(dtype=np.float64)
    test_np = case["test"].to_numpy(dtype=np.float64)
    main_b = rv._ms("图Laplacian多尺度", train_np, test_np)
    fc.make_score_figure(FIGURES / "risk_score_case.pdf", case["test"].index, main_b.test_score, main_b.threshold, case["csi_close"])
    make_event_heatmap_paper(FIGURES / "event_contribution_heatmap.pdf", main_b, case, union, plt)
    peak = fc.make_contribution_figure(FIGURES / "industry_contribution.pdf", main_b.detector, case["test"], case["test"].index, main_b.test_score)
    print("figures regenerated; peak", peak.date())
    return case, union, main_b


def main() -> None:
    # 1. 主结果表: 图结构对照 + 文献指标
    ext = read("finance_results_extended").set_index("方法")
    order = ["图Laplacian多尺度", "无图结构版本", "随机图版本", "置乱相关图", "仅时间残差规则", "市场波动基准",
             "GARCH(1,1)条件波动", "20日已实现波动", "吸收率标准化偏移(ΔAR)", "20日平均相关", "DY总溢出指数(15板块)", "金融湍流指数"]
    short = {"吸收率标准化偏移(ΔAR)": "吸收率偏移($\\Delta$AR)", "DY总溢出指数(15板块)": "DY总溢出指数", "GARCH(1,1)条件波动": "GARCH(1,1)条件波动率",
             "20日已实现波动": "20日已实现波动率", "金融湍流指数": "金融湍流指数"}
    literature = {"GARCH(1,1)条件波动", "20日已实现波动", "吸收率标准化偏移(ΔAR)", "20日平均相关", "DY总溢出指数(15板块)", "金融湍流指数"}
    rows = []
    for name in order:
        r = ext.loc[name]
        if name in literature:
            rows.append([short.get(name, fc.latex_escape(name)), fmt(r["AUPRC"]), fmt(r["AUROC"]), "--", "--"])
        else:
            rows.append([short.get(name, fc.latex_escape(name)), fmt(r["AUPRC"]), fmt(r["AUROC"]), fmt(r["F1"]), fmt(r["预警日占比"])])
    write_rows(TABLES / "finance_results_paper.tex", ["方法", "AUPRC", "AUROC", "F1", "预警日占比"], rows, "lrrrr")

    # 2. 配对 bootstrap 差值表
    pb = read("paired_bootstrap").set_index("对照方法")
    order2 = ["无图结构版本", "随机图版本", "置乱相关图", "仅时间残差规则", "联动结构残差单项",
              "联动结构残差+分量能量(去时间残差)", "市场波动基准", "GARCH(1,1)条件波动", "20日已实现波动",
              "吸收率标准化偏移(ΔAR)", "20日平均相关", "DY总溢出指数(15板块)", "金融湍流指数"]
    short2 = dict(short)
    short2["联动结构残差+分量能量(去时间残差)"] = "去时间残差变体"
    rows = []
    for name in order2:
        r = pb.loc[name]
        f1_cells = ["--", "--", "--"] if name in literature else [f"{r['ΔF1']:+.3f}", fc.latex_escape(r["F1 95%CI"]), fmt(r["F1单侧p"], 3)]
        rows.append([short2.get(name, fc.latex_escape(name)), f"{r['ΔAUPRC']:+.3f}", fc.latex_escape(r["AUPRC 95%CI"]), fmt(r["AUPRC单侧p"], 3),
                     f"{r['ΔAUROC']:+.3f}", fc.latex_escape(r["AUROC 95%CI"]), fmt(r["AUROC单侧p"], 3)] + f1_cells)
    write_rows(TABLES / "paired_bootstrap_paper.tex",
               ["对照方法", "$\\Delta$AUPRC", "95\\%置信区间", "$p$", "$\\Delta$AUROC", "95\\%置信区间", "$p$", "$\\Delta$F1", "95\\%置信区间", "$p$"], rows, "lrlrrlrrlr")

    # 3. 事件库汇总表
    ev = read("event_library_summary").set_index("方法")
    order3 = ["图Laplacian多尺度", "无图结构版本", "随机图版本", "置乱相关图", "市场波动基准"]
    rows = []
    for name in order3:
        r = ev.loc[name]
        lead_u = fmt(r["中位提前期U"], 1) if np.isfinite(r["中位提前期U"]) else "--"
        rows.append([short.get(name, fc.latex_escape(name)), f"{100 * r['预警日占比']:.1f}\\%", fc.latex_escape(r["命中U"]), f"{100 * r['随机命中率U']:.0f}\\%", fmt(r["命中p值U"], 3), lead_u,
                     fc.latex_escape(r["命中X"]), f"{100 * r['随机命中率X']:.0f}\\%", fmt(r["命中p值X"], 3)])
    write_rows(TABLES / "event_library_paper.tex",
               ["方法", "预警日占比", "规则事件命中", "随机基线", "$p$", "中位提前期", "外部事件命中", "随机基线", "$p$"], rows, "lrrrrrrrr")

    # 4. 主方法逐事件表 (规则事件 U + 能量占比)
    ex = pd.read_csv(DATA / "external_events.csv", encoding="utf-8-sig")
    pairs = match_events(ex, pd.read_csv(DATA / "event_library.csv", encoding="utf-8-sig"))
    det = read("event_library_detail")
    mech = read("event_mechanism").set_index("事件")
    rows = []
    for _, r in det[det["事件"].str.startswith("U")].iterrows():
        m = mech.loc[r["事件"]]
        names = "、".join(EVENT_SHORT_NAMES[x] for x, u in pairs if u == r["事件"]) or "--"
        rows.append([fc.latex_escape(r["事件"]), names, fc.latex_escape(r["窗口"]), fc.latex_escape(r["首次触发日"]),
                     (f"{int(r['提前期'])}" if np.isfinite(r["提前期"]) else "--"), fc.latex_escape(r["峰值日"]), fmt(r["峰值分数"], 2),
                     fmt(m["低频能量占比"], 2), fmt(m["最大同向行业占比"], 2), fc.latex_escape(r["主要贡献行业"])])
    write_rows(TABLES / "event_detail_paper.tex",
               ["编号", "事件简称", "窗口", "首次触发日", "提前期", "峰值日", "峰值分数", "\\makecell{低频能\\\\量占比}", "\\makecell{最大同向\\\\行业占比}", "主要贡献行业"], rows, "lllllrrrrl")

    # 5. 外部事件表
    det_x = det[det["事件"].str.startswith("X")].copy()
    det_x["编号"] = det_x["事件"].str.split(" ").str[0]
    det_x = det_x.set_index("编号")
    rows = []
    for _, r in ex.iterrows():
        d = det_x.loc[r["事件编号"]]
        matched = "、".join(u for x, u in pairs if x == r["事件编号"]) or "--"
        rows.append([fc.latex_escape(r["事件编号"]), EVENT_SHORT_NAMES[r["事件编号"]], matched, fc.latex_escape(r["锚定日"]), fc.latex_escape(d["首次触发日"]),
                     (f"{int(d['提前期'])}" if np.isfinite(d["提前期"]) else "--"), fmt(d["峰值分数"], 2)])
    write_rows(TABLES / "external_events_paper.tex", ["编号", "事件简称", "对应规则事件", "锚定日", "首次触发日", "提前期", "窗口峰值分数"], rows, "llllllr")

    # 6. 机制验证表 (论文行)
    mv = read("mechanism_validation")
    keep = [("低频共同风险", "同向行业广度"), ("低频共同风险", "等权均值收益平方"), ("低频能量占比", "同向行业广度"),
            ("高频局部背离", "横截面离散度"), ("高频局部背离", "板块内离散度"), ("高频局部背离", "邻居相对偏离"),
            ("图总变差", "横截面离散度")]
    rows = []
    for comp, prox in keep:
        r = mv[(mv["分量"] == comp) & (mv["代理变量"] == prox)].iloc[0]
        rows.append([fc.latex_escape(comp), fc.latex_escape(prox), fmt(r["Spearman(校准期)"], 3), fmt(r["Spearman(验证期)"], 3), fmt(r["标准化系数(验证期)"], 3), fmt(r["NW t值"], 2)])
    write_rows(TABLES / "mechanism_validation_paper.tex", ["分量", "代理变量", "Spearman(校准期)", "Spearman(验证期)", "标准化系数", "NW $t$值"], rows, "llrrrr")

    # 7. NW 回归表
    hac = read("mechanism_regression_hac")
    rows = []
    for _, r in hac.iterrows():
        rows.append([fc.latex_escape(r["未来风险变量"]), fmt(r["预警组均值"]), fmt(r["非预警组均值"]), fmt(r["均值差"]), fmt(r["差异t(NW)"], 2), fmt(r["差异Holm-p"], 3),
                     fmt(r["控制回归系数"]), fmt(r["回归t(NW)"], 2), fmt(r["回归Holm-p"], 3), str(int(r["样本数"]))])
    write_rows(TABLES / "mechanism_regression_paper.tex",
               ["未来风险变量", "预警组均值", "非预警组均值", "均值差", "NW $t$", "Holm $p$", "控制回归系数", "NW $t$", "Holm $p$", "样本数"], rows, "lrrrrrrrrr")

    # 8. 替代标签表
    alt = read("alt_label_comparison").set_index("方法")
    order8 = ["图Laplacian多尺度", "无图结构版本", "市场波动基准", "GARCH(1,1)条件波动", "20日平均相关", "金融湍流指数"]
    rows = []
    for name in order8:
        r = alt.loc[name]
        rows.append([short.get(name, fc.latex_escape(name))] + [fmt(r[f"{lab} {m}"], 3) for lab in ("L0", "L1", "L3") for m in ("AUPRC", "AUROC")])
    write_rows(TABLES / "alt_label_paper.tex", ["方法", "L0 AUPRC", "L0 AUROC", "L1 AUPRC", "L1 AUROC", "L3 AUPRC", "L3 AUROC"], rows, "lrrrrrr")

    # 9. 图结构对照表
    g = read("graph_comparison")
    rows = []
    for _, r in g.iterrows():
        d1 = fc.latex_escape(r["ΔAUPRC 95%CI"]) if isinstance(r["ΔAUPRC 95%CI"], str) else "--"
        d2 = fc.latex_escape(r["ΔAUROC 95%CI"]) if isinstance(r["ΔAUROC 95%CI"], str) else "--"
        d3 = fc.latex_escape(r["ΔF1 95%CI"]) if isinstance(r["ΔF1 95%CI"], str) else "--"
        rows.append([fc.latex_escape(r["图结构"]), fmt(r["AUPRC"]), fmt(r["AUROC"]), fmt(r["F1"]), fmt(r["预警日占比"]), d1, d2, d3])
    write_rows(TABLES / "graph_comparison_paper.tex", ["图结构", "AUPRC", "AUROC", "F1", "预警日占比", "\\makecell{$\\Delta$AUPRC\\\\95\\%置信区间}", "\\makecell{$\\Delta$AUROC\\\\95\\%置信区间}", "\\makecell{$\\Delta$F1\\\\95\\%置信区间}"], rows, "lrrrrlll")

    # 10. 图: 放大字号, 事件库阴影
    case, union, main_b = make_figures()

    # 11. 分层表按事件库重算 (典型风险窗口 = 规则事件 U)
    strata = fc.stratification_rows(case["test"].index, case["csi_train"], case["csi_test"], case["labels"], main_b)
    strata["市场状态"] = strata["市场状态"].replace({"典型风险窗口": "规则事件窗口", "非事件窗口": "非事件窗口"})
    strata = strata.rename(columns={"风险日": "极端波动日", "风险日命中率": "极端波动日命中率"})
    fc.write_latex_table(TABLES / "state_stratification_paper.tex", ["市场状态", "交易日", "极端波动日", "预警日占比", "极端波动日命中率", "误报率", "平均分数"], strata.to_dict("records"), digits=4)

    # 12. 可复现细节表: 说明列换行
    rep = read("repro_details")
    lines = [r"\begin{tabular}{p{0.19\textwidth}>{\raggedright\arraybackslash}p{0.75\textwidth}}", r"\toprule", r"项目 & 说明 \\", r"\midrule"]
    for _, r in rep.iterrows():
        lines.append(f"{fc.latex_escape(r['项目'])} & {escape_outside_math(r['说明'])} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TABLES / "repro_details_paper.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("tables written:", sorted(p.name for p in TABLES.glob("*_paper.tex")))


if __name__ == "__main__":
    main()
