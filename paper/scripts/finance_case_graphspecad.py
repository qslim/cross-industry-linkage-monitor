#!/usr/bin/env python3
"""A 股行业指数案例: 主方法的校准、评分与论文中的部分表图.

以同花顺行业指数为通道, 仅用 2014--2019 年校准期拟合联动图、谱基、残差模型与 HBOS 密度, 阈值取校准期
分数的 0.99 分位. 写出主方法的区块 bootstrap 置信区间 (§6.1)、分量消融 (附录表A10)、联动图统计与主要边
(附录表A2、A3)、标签稳健性 (附录表A5)、参数稳健性 (附录表A9), 以及图1与附录图A1.
"""

from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

from graphspecad import GraphSpecAD, GraphSpecADConfig


START_DATE, END_DATE = "20140101", "20260504"
TRAIN_END, TEST_START = "2019-12-31", "2020-01-01"
TOP_K, THRESHOLD_QUANTILE = 5, 0.99
PATCH_SIZES = (5, 10, 20)
# 预警分数图与分层表使用的事件窗口 (名称, 起点, 终点); make_revision_paper_tables.py 设为预先定义的规则事件
EVENTS: Tuple[Tuple[str, str, str], ...] = ()


@dataclass
class ScoreBundle:
    name: str
    train_score: np.ndarray
    train_mask: np.ndarray
    test_score: np.ndarray
    test_mask: np.ndarray
    threshold: float
    meta: Dict[str, object]
    detector: Optional[GraphSpecAD] = None
    result: Optional[object] = None
    band_components: Optional[Dict[str, np.ndarray]] = None


def configure_matplotlib():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    # 期刊要求: 图中中文用宋体, 英文与数字用 Times New Roman.
    available = {font.name for font in font_manager.fontManager.ttflist}
    cjk = next((f for f in ("Songti SC", "STSong", "SimSun", "Noto Serif CJK SC", "PingFang SC", "STHeiti") if f in available), None)
    latin = "Times New Roman" if "Times New Roman" in available else None
    # matplotlib>=3.6 支持按字形回退: 西文取 Times New Roman, 汉字回退到宋体; 低版本只用宋体.
    fallback = tuple(int(v) for v in matplotlib.__version__.split(".")[:2]) >= (3, 6)
    family = [f for f in ((latin, cjk) if fallback else (cjk,)) if f]
    if family:
        plt.rcParams["font.family"] = family
    plt.rcParams["mathtext.fontset"] = "stix"
    plt.rcParams["axes.unicode_minus"] = False
    return plt


def fetch_industry_prices(cache_path: Path, start_date: str, end_date: str, refresh: bool) -> pd.DataFrame:
    if cache_path.exists() and not refresh:
        return pd.read_csv(cache_path, index_col=0, parse_dates=True)

    import akshare as ak

    boards = ak.stock_board_industry_name_ths()
    frames = []
    failed = []
    for idx, row in boards.iterrows():
        name = str(row["name"])
        try:
            hist = ak.stock_board_industry_index_ths(
                symbol=name,
                start_date=start_date,
                end_date=end_date,
            )
            if hist.empty:
                failed.append(name)
                continue
            date_col = "日期"
            close_col = "收盘价"
            part = hist[[date_col, close_col]].copy()
            part[date_col] = pd.to_datetime(part[date_col])
            part = part.drop_duplicates(date_col).set_index(date_col).sort_index()
            part = part.rename(columns={close_col: name})
            frames.append(part)
            print(f"[industry] {idx + 1:02d}/{len(boards)} {name}: {len(part)} rows")
        except Exception as exc:  # pragma: no cover - public data endpoints are unstable
            failed.append(name)
            print(f"[industry] failed {name}: {exc}")

    if not frames:
        raise RuntimeError("No industry index data could be fetched.")
    prices = pd.concat(frames, axis=1).sort_index()
    prices = prices.apply(pd.to_numeric, errors="coerce")
    prices.to_csv(cache_path)
    if failed:
        print(f"[industry] failed boards: {', '.join(failed)}")
    return prices


def fetch_csi300(cache_path: Path, start_date: str, end_date: str, refresh: bool) -> pd.DataFrame:
    if cache_path.exists() and not refresh:
        return pd.read_csv(cache_path, index_col=0, parse_dates=True)

    import akshare as ak

    index = ak.index_zh_a_hist(
        symbol="000300",
        period="daily",
        start_date=start_date,
        end_date=end_date,
    )
    index = index[["日期", "收盘"]].copy()
    index["日期"] = pd.to_datetime(index["日期"])
    index = index.drop_duplicates("日期").set_index("日期").sort_index()
    index = index.rename(columns={"收盘": "沪深300"})
    index.to_csv(cache_path)
    return index


def make_returns(
    prices: pd.DataFrame,
    index: pd.DataFrame,
    train_end: str,
    min_train_days: int,
) -> Tuple[pd.DataFrame, pd.Series]:
    prices = prices.replace([np.inf, -np.inf], np.nan)
    prices = prices.loc[:, prices.notna().sum(axis=0) > 0]
    prices = prices.ffill()
    train_prices = prices.loc[:train_end]
    keep = train_prices.notna().sum(axis=0) >= min_train_days
    prices = prices.loc[:, keep]
    prices = prices.dropna(axis=1)
    returns = np.log(prices).diff().dropna() * 100.0

    csi = index["沪深300"].astype(float)
    csi_ret = np.log(csi).diff().dropna() * 100.0
    common = returns.index.intersection(csi_ret.index)
    returns = returns.loc[common]
    csi_ret = csi_ret.loc[common]
    return returns, csi_ret


def clean_scores(score: np.ndarray) -> np.ndarray:
    score = np.asarray(score, dtype=np.float64).reshape(-1)
    if not np.isfinite(score).all():
        finite = score[np.isfinite(score)]
        fill = float(np.nanmedian(finite)) if finite.size else 0.0
        score = np.nan_to_num(score, nan=fill, posinf=fill, neginf=fill)
    return score


def feature_matrix(result) -> np.ndarray:
    columns = [
        result.components["time_residual"],
        result.components["spectral_residual"],
        result.band_contribution["low_band"],
        result.band_contribution["high_band"],
        result.band_contribution["graph_tv"],
    ]
    return np.stack(columns, axis=1).astype(np.float64)


def hbos_fit_score(
    train_features: np.ndarray,
    test_features: np.ndarray,
    columns: Optional[Sequence[int]] = None,
    bins: int = 32,
    eps: float = 1e-12,
) -> Tuple[np.ndarray, np.ndarray]:
    if columns is not None:
        train_features = train_features[:, columns]
        test_features = test_features[:, columns]

    train_score = np.zeros(train_features.shape[0], dtype=np.float64)
    test_score = np.zeros(test_features.shape[0], dtype=np.float64)
    bins = max(4, int(bins))

    for col in range(train_features.shape[1]):
        train_col = train_features[:, col]
        test_col = test_features[:, col]
        lo, hi = np.quantile(train_col, [0.001, 0.999])
        if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
            lo = float(np.min(train_col))
            hi = float(np.max(train_col))
        if hi <= lo:
            continue

        edges = np.linspace(lo, hi, bins + 1)
        hist, _ = np.histogram(train_col, bins=edges, density=True)
        hist = np.maximum(hist, eps)
        hist = hist / np.max(hist)
        penalties = -np.log(hist)
        outlier_penalty = float(np.max(penalties) + np.log(bins + 1.0))

        for values, target in ((train_col, train_score), (test_col, test_score)):
            idx = np.searchsorted(edges, values, side="right") - 1
            idx[(idx == bins) & (values <= edges[-1])] = bins - 1
            in_range = (idx >= 0) & (idx < bins)
            part = np.full(values.shape[0], outlier_penalty, dtype=np.float64)
            part[in_range] = penalties[idx[in_range]]
            target += part

    return clean_scores(train_score), clean_scores(test_score)


def robust_positive_zscore(
    train_score: np.ndarray,
    test_score: np.ndarray,
    train_mask: np.ndarray,
    eps: float = 1e-12,
) -> Tuple[np.ndarray, np.ndarray]:
    train_values = clean_scores(train_score[train_mask])
    center = float(np.median(train_values))
    mad = float(np.median(np.abs(train_values - center)))
    scale = 1.4826 * mad
    if scale <= eps:
        scale = float(np.std(train_values))
    scale = max(scale, eps)
    train_norm = np.maximum((clean_scores(train_score) - center) / scale, 0.0)
    test_norm = np.maximum((clean_scores(test_score) - center) / scale, 0.0)
    return train_norm, test_norm


def masked_average(scores: Sequence[np.ndarray], masks: Sequence[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    score_stack = np.stack([clean_scores(score) for score in scores], axis=0)
    mask_stack = np.stack([np.asarray(mask, dtype=bool) for mask in masks], axis=0)
    counts = mask_stack.sum(axis=0)
    out = np.zeros(score_stack.shape[1], dtype=np.float64)
    valid = counts > 0
    out[valid] = (score_stack * mask_stack).sum(axis=0)[valid] / counts[valid]
    return out, valid


def one_scale_hbos(
    train: np.ndarray,
    test: np.ndarray,
    *,
    patch_size: int,
    top_k: int,
    graph_mode: str,
    basis_method: str,
    random_state: int,
    columns: Optional[Sequence[int]] = None,
    adjacency: Optional[np.ndarray] = None,
    n_low: Optional[int] = None,
    n_high: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, GraphSpecAD, object]:
    detector = GraphSpecAD(
        GraphSpecADConfig(
            patch_size=patch_size,
            top_k=top_k,
            n_low=n_low,
            n_high=n_high,
            threshold_quantile=0.99,
            basis_method=basis_method,
            graph_mode=graph_mode,
            random_state=random_state,
        )
    ).fit(train, adjacency=adjacency)
    train_result = detector.score_samples(train)
    test_result = detector.score_samples(test)
    train_features = feature_matrix(train_result)[train_result.valid_mask]
    test_features = feature_matrix(test_result)
    train_score_valid, test_score = hbos_fit_score(train_features, test_features, columns=columns)

    train_score = np.zeros(train.shape[0], dtype=np.float64)
    train_score[train_result.valid_mask] = train_score_valid
    test_mask = np.zeros(test.shape[0], dtype=bool)
    test_mask[patch_size:] = True
    test_score[~test_mask] = 0.0
    return clean_scores(train_score), train_result.valid_mask, clean_scores(test_score), test_mask, detector, test_result


def multiscale_hbos(
    name: str,
    train: np.ndarray,
    test: np.ndarray,
    *,
    patch_sizes: Sequence[int],
    top_k: int,
    graph_mode: str,
    basis_method: str,
    random_state: int,
    threshold_quantile: float,
    columns: Optional[Sequence[int]] = None,
    adjacency: Optional[np.ndarray] = None,
    n_low: Optional[int] = None,
    n_high: Optional[int] = None,
) -> ScoreBundle:
    train_parts = []
    test_parts = []
    train_masks = []
    test_masks = []
    last_detector = None
    last_result = None
    edges = []
    band_parts: Dict[str, List[np.ndarray]] = {"low_band": [], "high_band": [], "graph_tv": []}
    band_masks: List[np.ndarray] = []

    for patch_size in patch_sizes:
        train_score, train_mask, test_score, test_mask, detector, result = one_scale_hbos(
            train,
            test,
            patch_size=patch_size,
            top_k=top_k,
            graph_mode=graph_mode,
            basis_method=basis_method,
            random_state=random_state,
            columns=columns,
            adjacency=adjacency,
            n_low=n_low,
            n_high=n_high,
        )
        train_norm, test_norm = robust_positive_zscore(train_score, test_score, train_mask)
        train_parts.append(train_norm)
        test_parts.append(test_norm)
        train_masks.append(train_mask)
        test_masks.append(test_mask)
        last_detector = detector
        last_result = result
        edges.append(int(np.count_nonzero(detector.basis_.adjacency) // 2))
        band_masks.append(test_mask)
        for band_name in band_parts:
            values = clean_scores(result.band_contribution[band_name])
            band_parts[band_name].append(values)

    train_score, train_mask = masked_average(train_parts, train_masks)
    test_score, test_mask = masked_average(test_parts, test_masks)
    threshold = float(np.quantile(train_score[train_mask], threshold_quantile))

    band_components = {}
    for band_name, parts in band_parts.items():
        averaged, _ = masked_average(parts, band_masks)
        band_components[band_name] = clean_scores(averaged)

    return ScoreBundle(
        name=name,
        train_score=clean_scores(train_score),
        train_mask=train_mask,
        test_score=clean_scores(test_score),
        test_mask=test_mask,
        threshold=threshold,
        meta={
            "graph_mode": graph_mode,
            "basis_method": basis_method,
            "patch_sizes": ",".join(map(str, patch_sizes)),
            "edges": float(np.mean(edges)),
        },
        detector=last_detector,
        result=last_result,
        band_components=band_components,
    )


def market_baseline(
    train_market: pd.Series,
    test_market: pd.Series,
    threshold_quantile: float,
    window: int = 5,
) -> ScoreBundle:
    train_score = train_market.abs().rolling(window, min_periods=1).mean().to_numpy()
    test_score = test_market.abs().rolling(window, min_periods=1).mean().to_numpy()
    train_mask = np.ones_like(train_score, dtype=bool)
    test_mask = np.ones_like(test_score, dtype=bool)
    threshold = float(np.quantile(train_score[train_mask], threshold_quantile))
    return ScoreBundle(
        name="市场波动基准",
        train_score=clean_scores(train_score),
        train_mask=train_mask,
        test_score=clean_scores(test_score),
        test_mask=test_mask,
        threshold=threshold,
        meta={"window": window},
    )


def metric_row(bundle: ScoreBundle, labels: np.ndarray) -> Dict[str, object]:
    scores = clean_scores(bundle.test_score)
    mask = np.asarray(bundle.test_mask, dtype=bool)
    y = np.asarray(labels, dtype=bool)
    valid = mask & np.isfinite(scores)
    pred = scores > bundle.threshold
    row = {
        "方法": bundle.name,
        "AUPRC": average_precision_score(y[valid], scores[valid]) if y[valid].any() else math.nan,
        "AUROC": roc_auc_score(y[valid], scores[valid]) if y[valid].any() and (~y[valid]).any() else math.nan,
        "F1": f1_score(y[valid], pred[valid], zero_division=0),
        "预警日占比": float(pred[valid].mean()),
        "误报率": float((pred[valid] & ~y[valid]).sum() / max(1, (~y[valid]).sum())),
    }
    return row


def channel_tv_contribution(detector: GraphSpecAD, x_row: np.ndarray, columns: Sequence[str]) -> pd.Series:
    x = ((x_row - detector.mean_) / detector.scale_).reshape(-1)
    adjacency = detector.basis_.adjacency
    degree = adjacency.sum(axis=1)
    connected = degree > detector.config.eps
    y = np.zeros_like(x)
    y[connected] = x[connected] / np.sqrt(degree[connected])
    diff = (y[:, None] - y[None, :]) ** 2
    contrib = 0.5 * (adjacency * diff).sum(axis=1)
    return pd.Series(contrib, index=list(columns)).sort_values(ascending=False)


def stratification_rows(
    dates: pd.DatetimeIndex,
    market_train: pd.Series,
    market_test: pd.Series,
    labels: np.ndarray,
    bundle: ScoreBundle,
) -> pd.DataFrame:
    scores = pd.Series(clean_scores(bundle.test_score), index=dates)
    valid = pd.Series(np.asarray(bundle.test_mask, dtype=bool), index=dates)
    pred = (scores > bundle.threshold) & valid
    y = pd.Series(np.asarray(labels, dtype=bool), index=dates)

    train_vol = market_train.rolling(20, min_periods=5).std().dropna()
    vol_cut = float(train_vol.quantile(0.75)) if not train_vol.empty else float(market_test.rolling(20).std().median())
    test_vol = market_test.rolling(20, min_periods=5).std()
    high_vol = test_vol >= vol_cut
    high_vol = high_vol.fillna(False)
    down_state = market_test.rolling(60, min_periods=20).sum() <= -5.0
    down_state = down_state.fillna(False)

    event_mask = pd.Series(False, index=dates)
    for _, start, end in EVENTS:
        start_ts = pd.Timestamp(start)
        end_ts = pd.Timestamp(end)
        event_mask |= (dates >= start_ts) & (dates <= end_ts)

    strata = [
        ("全验证期", pd.Series(True, index=dates)),
        ("高波动阶段", high_vol),
        ("常态波动阶段", ~high_vol),
        ("市场下行阶段", down_state),
        ("市场非下行阶段", ~down_state),
        ("典型风险窗口", event_mask),
        ("非事件窗口", ~event_mask),
    ]

    rows = []
    for name, mask in strata:
        mask = pd.Series(mask, index=dates).astype(bool) & valid
        n_days = int(mask.sum())
        risk_days = int((mask & y).sum())
        warning_days = int((mask & pred).sum())
        non_risk_days = int((mask & ~y).sum())
        hit_rate = float((mask & y & pred).sum() / max(1, risk_days))
        false_alarm = float((mask & ~y & pred).sum() / max(1, non_risk_days))
        rows.append(
            {
                "市场状态": name,
                "交易日": n_days,
                "风险日": risk_days,
                "预警日占比": warning_days / max(1, n_days),
                "风险日命中率": hit_rate,
                "误报率": false_alarm,
                "平均分数": float(scores[mask].mean()) if n_days else math.nan,
            }
        )
    return pd.DataFrame(rows)


def make_robustness_rows(train_np: np.ndarray, test_np: np.ndarray, labels: np.ndarray, main_bundle: ScoreBundle) -> pd.DataFrame:
    """主方法与邻居数、阈值分位、单尺度三组敏感性 (附录表A9)."""
    rows = [{**metric_row(main_bundle, labels), "检验项": "图Laplacian多尺度(主方法)"}]
    for k in (3, 8):
        bundle = multiscale_hbos(f"top-k={k}", train_np, test_np, patch_sizes=PATCH_SIZES, top_k=k, graph_mode="correlation",
                                 basis_method="exact", random_state=7, threshold_quantile=THRESHOLD_QUANTILE)
        rows.append({**metric_row(bundle, labels), "检验项": f"相关图(邻居数{k})"})
    for q in (0.975, 0.995):
        threshold = float(np.quantile(main_bundle.train_score[main_bundle.train_mask], q))
        rows.append({**metric_row(replace(main_bundle, threshold=threshold), labels), "检验项": f"阈值分位{q:.3f}"})
    single_patch = PATCH_SIZES[len(PATCH_SIZES) // 2]
    train_score, train_mask, test_score, test_mask, _, _ = one_scale_hbos(
        train_np, test_np, patch_size=single_patch, top_k=TOP_K, graph_mode="correlation", basis_method="exact", random_state=7)
    single_bundle = ScoreBundle(f"单尺度p={single_patch}", train_score, train_mask, test_score, test_mask,
                                float(np.quantile(train_score[train_mask], THRESHOLD_QUANTILE)), {"patch_size": single_patch})
    rows.append({**metric_row(single_bundle, labels), "检验项": f"单尺度(窗口{single_patch}日)"})
    return pd.DataFrame(rows)


def graph_stat_rows(detector: GraphSpecAD, returns: pd.DataFrame) -> List[Dict[str, object]]:
    adjacency = detector.basis_.adjacency
    upper = adjacency[np.triu_indices_from(adjacency, k=1)]
    weights = upper[upper > 0]
    eigenvalues = detector.basis_.eigenvalues
    return [
        {"项目": "行业通道数", "数值": returns.shape[1]},
        {"项目": "保留边数", "数值": int(weights.size)},
        {"项目": "平均度", "数值": 2 * weights.size / max(1, returns.shape[1])},
        {"项目": "边权均值", "数值": float(np.mean(weights)) if weights.size else 0.0},
        {"项目": "边权标准差", "数值": float(np.std(weights)) if weights.size else 0.0},
        {"项目": "最大边权", "数值": float(np.max(weights)) if weights.size else 0.0},
        {"项目": "低频基维度", "数值": detector.basis_.low_basis.shape[1]},
        {"项目": "高频基维度", "数值": detector.basis_.high_basis.shape[1]},
        {"项目": "第二小特征值", "数值": float(eigenvalues[1]) if eigenvalues.size > 1 else 0.0},
        {"项目": "最大特征值", "数值": float(np.max(eigenvalues)) if eigenvalues.size else 0.0},
    ]


def top_edge_rows(detector: GraphSpecAD, columns: Sequence[str], n_rows: int = 10) -> List[Dict[str, object]]:
    adjacency = detector.basis_.adjacency
    rows = []
    for i, j in zip(*np.triu_indices_from(adjacency, k=1)):
        weight = float(adjacency[i, j])
        if weight > 0:
            rows.append({"行业1": columns[i], "行业2": columns[j], "边权重": weight})
    rows.sort(key=lambda row: row["边权重"], reverse=True)
    return rows[:n_rows]


def _hit_and_false_alarm(labels: np.ndarray, pred: np.ndarray, valid: np.ndarray) -> Tuple[float, float]:
    y = np.asarray(labels, dtype=bool)
    pred = np.asarray(pred, dtype=bool)
    valid = np.asarray(valid, dtype=bool)
    positives = valid & y
    negatives = valid & ~y
    hit_rate = float((positives & pred).sum() / max(1, positives.sum()))
    false_alarm = float((negatives & pred).sum() / max(1, negatives.sum()))
    return hit_rate, false_alarm


def label_metric_row(name: str, labels: np.ndarray, bundle: ScoreBundle) -> Dict[str, object]:
    scores = clean_scores(bundle.test_score)
    valid = np.asarray(bundle.test_mask, dtype=bool) & np.isfinite(scores)
    labels = np.asarray(labels, dtype=bool)
    pred = scores > bundle.threshold
    hit_rate, false_alarm = _hit_and_false_alarm(labels, pred, valid)
    return {
        "风险标签": name,
        "风险日占比": float(labels[valid].mean()) if valid.any() else math.nan,
        "AUPRC": average_precision_score(labels[valid], scores[valid]) if labels[valid].any() else math.nan,
        "AUROC": roc_auc_score(labels[valid], scores[valid]) if labels[valid].any() and (~labels[valid]).any() else math.nan,
        "F1": f1_score(labels[valid], pred[valid], zero_division=0),
        "命中率": hit_rate,
        "误报率": false_alarm,
    }


def future_max_drawdown(returns: pd.Series, horizon: int) -> pd.Series:
    values = returns.astype(float).to_numpy()
    out = np.full(values.shape[0], np.nan, dtype=np.float64)
    for idx in range(values.shape[0]):
        stop = min(values.shape[0], idx + horizon + 1)
        future = values[idx + 1 : stop]
        if future.size == 0:
            continue
        cumulative = np.cumsum(future)
        out[idx] = max(0.0, -float(np.min(cumulative)))
    return pd.Series(out, index=returns.index)


def label_robustness_rows(
    train_market: pd.Series,
    test_market: pd.Series,
    bundle: ScoreBundle,
) -> pd.DataFrame:
    train_vol20 = train_market.rolling(20, min_periods=10).std()
    test_vol20 = test_market.rolling(20, min_periods=10).std()
    train_drawdown5 = future_max_drawdown(train_market, 5)
    test_drawdown5 = future_max_drawdown(test_market, 5)
    vol_threshold = float(train_vol20.dropna().quantile(0.95))
    drawdown_threshold = float(train_drawdown5.dropna().quantile(0.95))

    label_specs = [
        ("绝对收益不低于2.5%", test_market.abs() >= 2.5),
        ("绝对收益不低于3.0%", test_market.abs() >= 3.0),
        ("绝对收益不低于3.5%", test_market.abs() >= 3.5),
        ("20日波动超过校准期0.95分位", test_vol20 >= vol_threshold),
        ("未来5日回撤超过校准期0.95分位", test_drawdown5 >= drawdown_threshold),
    ]
    rows = [label_metric_row(name, labels.to_numpy(dtype=bool), bundle) for name, labels in label_specs]
    return pd.DataFrame(rows)


def future_abs_cumulative_return(returns: pd.Series, horizon: int) -> pd.Series:
    values = returns.astype(float).to_numpy()
    out = np.full(values.shape[0], np.nan, dtype=np.float64)
    for idx in range(values.shape[0]):
        stop = min(values.shape[0], idx + horizon + 1)
        future = values[idx + 1 : stop]
        if future.size == horizon:
            out[idx] = abs(float(np.sum(future)))
    return pd.Series(out, index=returns.index)


def future_realized_volatility(returns: pd.Series, horizon: int) -> pd.Series:
    values = returns.astype(float).to_numpy()
    out = np.full(values.shape[0], np.nan, dtype=np.float64)
    for idx in range(values.shape[0]):
        stop = min(values.shape[0], idx + horizon + 1)
        future = values[idx + 1 : stop]
        if future.size == horizon:
            out[idx] = float(np.std(future, ddof=1))
    return pd.Series(out, index=returns.index)


def block_bootstrap_ci(
    bundle: ScoreBundle,
    labels: np.ndarray,
    *,
    block_size: int = 20,
    n_boot: int = 1000,
    seed: int = 7,
    alpha: float = 0.05,
) -> Dict[str, Tuple[float, float]]:
    scores = clean_scores(bundle.test_score)
    mask = np.asarray(bundle.test_mask, dtype=bool) & np.isfinite(scores)
    y = np.asarray(labels, dtype=bool)
    pred = scores > bundle.threshold
    n = scores.shape[0]
    if n == 0 or block_size <= 0:
        return {"AUPRC": (math.nan, math.nan), "AUROC": (math.nan, math.nan), "F1": (math.nan, math.nan)}

    rng = np.random.default_rng(seed)
    n_blocks = int(math.ceil(n / block_size))
    auprc_vals, auroc_vals, f1_vals = [], [], []
    for _ in range(n_boot):
        starts = rng.integers(0, n, size=n_blocks)
        idx = np.concatenate([np.arange(s, s + block_size) % n for s in starts])[:n]
        sample_valid = mask[idx]
        if not sample_valid.any():
            continue
        sample_y = y[idx][sample_valid]
        sample_score = scores[idx][sample_valid]
        sample_pred = pred[idx][sample_valid]
        if sample_y.any() and (~sample_y).any():
            auroc_vals.append(roc_auc_score(sample_y, sample_score))
        if sample_y.any():
            auprc_vals.append(average_precision_score(sample_y, sample_score))
        f1_vals.append(f1_score(sample_y, sample_pred, zero_division=0))

    def _ci(values: List[float]) -> Tuple[float, float]:
        if not values:
            return math.nan, math.nan
        lower = float(np.quantile(values, alpha / 2.0))
        upper = float(np.quantile(values, 1.0 - alpha / 2.0))
        return lower, upper

    return {
        "AUPRC": _ci(auprc_vals),
        "AUROC": _ci(auroc_vals),
        "F1": _ci(f1_vals),
    }


def latex_escape(value: object) -> str:
    text = str(value)
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    for old, new in replacements.items():
        text = text.replace(old, new)
    return text


def format_number(value: object, digits: int = 4) -> str:
    if isinstance(value, (float, np.floating)):
        if not np.isfinite(value):
            return "--"
        return f"{value:.{digits}f}"
    return latex_escape(value)


def write_latex_table(path: Path, columns: Sequence[str], rows: Iterable[Dict[str, object]], digits: int = 4) -> None:
    lines = [
        r"\begin{tabular}{%s}" % ("l" + "r" * (len(columns) - 1)),
        r"\toprule",
        " & ".join(latex_escape(col) for col in columns) + r" \\",
        r"\midrule",
    ]
    for row in rows:
        vals = [format_number(row.get(col, ""), digits=digits) for col in columns]
        lines.append(" & ".join(vals) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def make_method_diagram(path: Path) -> None:
    plt = configure_matplotlib()
    # 正文按 0.7 倍版心宽插入: 画布 5.0 英寸宽、字号 9pt, 印刷后约 8pt; 宽高比与原图相同, 版面高度不变.
    fig, ax = plt.subplots(figsize=(5.0, 2.254))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    import matplotlib
    # \mathbfit 自 matplotlib 3.8 起可用, 低版本改用直立粗体
    bold = "mathbfit" if tuple(int(v) for v in matplotlib.__version__.split(".")[:2]) >= (3, 8) else "mathbf"
    boxes = [
        (0.005, 0.60, 0.210, 0.30, "行业收益率状态\n$x_{t,c}$"),
        (0.263, 0.60, 0.210, 0.30, "校准期相关图\n$" + ",".join(f"\\{bold}{{{m}}}" for m in "ADL") + "$"),
        (0.522, 0.60, 0.210, 0.30, "图Laplacian谱基\n低频/高频"),
        (0.780, 0.60, 0.210, 0.30, "联动结构残差与\n分量能量"),
        (0.350, 0.08, 0.230, 0.30, "校准期密度估计\n预警分数"),
        (0.700, 0.08, 0.230, 0.30, "联动异常预警\n行业贡献解释"),
    ]
    for x, y, w, h, text in boxes:
        rect = plt.Rectangle((x, y), w, h, fill=False, linewidth=1.0, edgecolor="black")
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8.8, linespacing=1.4)
    arrows = [
        ((0.215, 0.75), (0.263, 0.75)),
        ((0.473, 0.75), (0.522, 0.75)),
        ((0.732, 0.75), (0.780, 0.75)),
        ((0.885, 0.60), (0.520, 0.38)),
        ((0.110, 0.60), (0.420, 0.38)),
        ((0.580, 0.23), (0.700, 0.23)),
    ]
    for start, end in arrows:
        ax.annotate("", xy=end, xytext=start, arrowprops=dict(arrowstyle="->", lw=0.9, color="black"))
    fig.tight_layout(pad=0.1)
    fig.savefig(path)
    plt.close(fig)


def make_mechanism_diagram(path: Path) -> None:
    plt = configure_matplotlib()
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.8))
    titles = ["共同冲击", "局部背离", "结构失衡"]
    subtitles = ["低频共同风险抬升", "高频局部背离抬升", "图总变差抬升"]
    node_sets = [
        np.array([[0.18, 0.65], [0.45, 0.78], [0.70, 0.62], [0.33, 0.35], [0.68, 0.30]]),
        np.array([[0.18, 0.60], [0.42, 0.76], [0.68, 0.62], [0.35, 0.32], [0.70, 0.28]]),
        np.array([[0.16, 0.72], [0.40, 0.80], [0.72, 0.68], [0.25, 0.32], [0.68, 0.30]]),
    ]
    node_values = [
        np.array([0.82, 0.78, 0.80, 0.76, 0.81]),
        np.array([0.20, 0.25, 0.92, 0.18, 0.22]),
        np.array([0.75, 0.30, 0.84, 0.22, 0.88]),
    ]
    edges = [(0, 1), (1, 2), (0, 3), (3, 4), (2, 4), (1, 3)]
    for ax, title, subtitle, nodes, values in zip(axes, titles, subtitles, node_sets, node_values):
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")
        for i, j in edges:
            ax.plot([nodes[i, 0], nodes[j, 0]], [nodes[i, 1], nodes[j, 1]], color="0.55", lw=1.0)
        ax.scatter(nodes[:, 0], nodes[:, 1], s=280, c=values, cmap="Greys", vmin=0, vmax=1, edgecolors="black", linewidths=0.7, zorder=3)
        ax.text(0.5, 0.12, title, ha="center", va="center", fontsize=11)
        ax.text(0.5, 0.01, subtitle, ha="center", va="center", fontsize=9.5)
    fig.tight_layout(pad=0.3)
    fig.savefig(path)
    plt.close(fig)


def make_score_figure(path: Path, dates: pd.DatetimeIndex, score: np.ndarray, threshold: float, csi_close: pd.Series) -> None:
    plt = configure_matplotlib()
    fig, ax1 = plt.subplots(figsize=(7.1, 3.4))
    score_series = pd.Series(score, index=dates)
    csi = csi_close.reindex(dates).ffill()
    # 黑白印刷: 三条线以线型区分(预警分数实线、沪深300长虚线、阈值点线), 不只靠灰度.
    ax2 = ax1.twinx()
    ax2.plot(dates, score_series, color="0.55", linewidth=0.6, linestyle="-", label="预警分数(右轴)")
    ax2.axhline(threshold, color="black", linewidth=1.1, linestyle=(0, (1.2, 1.6)), label="校准期阈值(右轴)")
    ax2.set_ylabel("预警分数")
    ax1.plot(dates, csi / csi.iloc[0], color="black", linewidth=1.1, linestyle=(0, (6, 2)), label="沪深300指数(左轴)")
    ax1.set_ylabel("沪深300指数(验证期首日=1)")
    ax1.set_zorder(ax2.get_zorder() + 1)
    ax1.patch.set_visible(False)
    start_bound = dates.min()
    end_bound = dates.max()
    for _, start, end in EVENTS:
        start_ts = max(pd.Timestamp(start), start_bound)
        end_ts = min(pd.Timestamp(end), end_bound)
        if start_ts <= end_ts:
            ax2.axvspan(start_ts, end_ts, color="0.85", alpha=0.55, linewidth=0, zorder=0)
    ax1.set_xlim(start_bound, end_bound)
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.set_xlabel("日期")
    # 图例置于坐标区下方, 不遮挡曲线.
    fig.legend(lines1 + lines2, labels1 + labels2, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(path)
    plt.close(fig)


def make_contribution_figure(
    path: Path,
    detector: GraphSpecAD,
    returns_test: pd.DataFrame,
    score_dates: pd.DatetimeIndex,
    score: np.ndarray,
) -> pd.Timestamp:
    plt = configure_matplotlib()
    score_series = pd.Series(score, index=score_dates)
    peak_date = score_series.idxmax()
    contrib = channel_tv_contribution(detector, returns_test.loc[peak_date].to_numpy(), returns_test.columns).head(12)
    fig, ax = plt.subplots(figsize=(7.1, 3.2))
    contrib.iloc[::-1].plot(kind="barh", ax=ax, color="0.35", edgecolor="black", linewidth=0.4)
    ax.set_xlabel("图总变差贡献")
    ax.set_ylabel("行业")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return peak_date


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh-data", action="store_true", help="通过 AKShare 重新抓取数据 (首次运行需要)")
    args = parser.parse_args()

    paper_dir = Path(__file__).resolve().parents[1]
    data_dir = paper_dir / "data"
    figure_dir = paper_dir / "figures"
    table_dir = paper_dir / "tables"
    for path in (data_dir, figure_dir, table_dir):
        path.mkdir(parents=True, exist_ok=True)

    prices = fetch_industry_prices(data_dir / "ths_industry_close.csv", START_DATE, END_DATE, args.refresh_data)
    csi_close = fetch_csi300(data_dir / "csi300_close.csv", START_DATE, END_DATE, args.refresh_data)
    returns, csi_ret = make_returns(prices, csi_close, TRAIN_END, min_train_days=220)
    train = returns.loc[:TRAIN_END]
    test = returns.loc[TEST_START:]
    csi_train = csi_ret.loc[train.index]
    csi_test = csi_ret.loc[test.index]
    labels = (csi_test.abs() >= 3.0).to_numpy()
    print(f"[case] channels={returns.shape[1]} train={train.shape} test={test.shape} label_rate={labels.mean():.4f}")

    train_np = train.to_numpy(dtype=np.float64)
    test_np = test.to_numpy(dtype=np.float64)
    main_bundle = multiscale_hbos("图Laplacian多尺度", train_np, test_np, patch_sizes=PATCH_SIZES, top_k=TOP_K, graph_mode="correlation",
                                  basis_method="exact", random_state=7, threshold_quantile=THRESHOLD_QUANTILE)

    # 主方法的 20 日区块 bootstrap 95% 置信区间 (§6.1)
    ci = block_bootstrap_ci(main_bundle, labels)
    pd.DataFrame({"指标": list(ci), "下界": [v[0] for v in ci.values()], "上界": [v[1] for v in ci.values()]}).to_csv(
        table_dir / "main_bootstrap_ci.csv", index=False)
    print("[case] 95% CI " + "; ".join(f"{k}=[{lo:.4f}, {hi:.4f}]" for k, (lo, hi) in ci.items()))

    # 分量消融 (附录表A10)
    component_specs = [
        ("时间残差单项", [0]),
        ("联动结构残差单项", [1]),
        ("低频共同风险单项", [2]),
        ("高频局部背离单项", [3]),
        ("图总变差单项", [4]),
        ("联动结构残差+分量能量(去时间残差)", [1, 2, 3, 4]),
    ]
    component_rows = [
        metric_row(multiscale_hbos(name, train_np, test_np, patch_sizes=PATCH_SIZES, top_k=TOP_K, graph_mode="correlation",
                                   basis_method="exact", random_state=7, threshold_quantile=THRESHOLD_QUANTILE, columns=columns), labels)
        for name, columns in component_specs
    ]
    write_latex_table(table_dir / "component_ablation.tex", ["方法", "AUPRC", "AUROC", "F1", "预警日占比", "误报率"], component_rows)
    # 联动图统计与主要边 (附录表A2、A3)
    write_latex_table(table_dir / "graph_statistics.tex", ["项目", "数值"], graph_stat_rows(main_bundle.detector, returns))
    write_latex_table(table_dir / "top_edges.tex", ["行业1", "行业2", "边权重"], top_edge_rows(main_bundle.detector, returns.columns))
    # 标签稳健性 (附录表A5) 与参数稳健性 (附录表A9)
    write_latex_table(table_dir / "label_robustness.tex", ["风险标签", "风险日占比", "AUPRC", "AUROC", "F1", "命中率", "误报率"],
                      label_robustness_rows(csi_train, csi_test, main_bundle).to_dict("records"))
    write_latex_table(table_dir / "robustness.tex", ["检验项", "AUPRC", "AUROC", "F1", "预警日占比", "误报率"],
                      make_robustness_rows(train_np, test_np, labels, main_bundle).to_dict("records"))
    # 图1 与附录图A1
    make_method_diagram(figure_dir / "method_diagram.pdf")
    make_mechanism_diagram(figure_dir / "mechanism_diagram.pdf")


if __name__ == "__main__":
    main()
