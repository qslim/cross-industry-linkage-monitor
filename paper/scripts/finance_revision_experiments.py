#!/usr/bin/env python3
"""论文的对照方法、统计检验与案例.

文献指标对照、配对区块 bootstrap、Newey-West 回归、预先定义的事件库与随机基线、图结构对照与超参数网格、
三类分量的机制验证、行业口径标签、案例与可复现细节. 只读 ``paper/data`` 缓存; 中间结果写入
``paper/results/``, 论文用表由 ``make_revision_paper_tables.py`` 生成到 ``paper/tables/``.

协议 (与主实验一致):
* 主配置: k=5, C_l=C_h=8, q=0.99, p in {5,10,20}.
* 所有方法 (含文献指标) 的阈值 = 各自校准期分数的 0.99 分位, 验证期不再估计.
* 所有分数只使用 t 及之前的数据; 验证期标签不参与任何拟合、规则或参数选择.
* 事件库规则、外部事件锚定日、板块映射、HAC 滞后与超参数网格均在评估前写定, 之后不再修改.
"""
from __future__ import annotations

import hashlib
import math
import platform
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import optimize, stats
from sklearn.covariance import LedoitWolf
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT, ROOT / "paper" / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import finance_case_graphspecad as fc  # noqa: E402
from graphspecad import GraphSpecAD  # noqa: E402

PAPER = ROOT / "paper"
DATA = PAPER / "data"
TABLES = PAPER / "tables"
FIGURES = PAPER / "figures"
RESULTS = PAPER / "results"

START_DATE, END_DATE = "20140101", "20260504"
TRAIN_END, TEST_START = "2019-12-31", "2020-01-01"
TOP_K, Q, PATCH_SIZES = 5, 0.99, fc.PATCH_SIZES
SEED, BLOCK, N_BOOT = 7, 20, 1000
LABEL_THRESHOLD = 3.0
RANDOM_SEEDS = tuple(range(10))

# ---------------------------------------------------------------------------
# 预先定义的常数 (评估前写定, 评估后不再修改)
# ---------------------------------------------------------------------------
EVENT_RULES = dict(
    dd_window=60,      # 规则D: 60 日滚动高点
    dd_enter=-0.10,    # 规则D: 回撤首次 <= -10% 为起点
    dd_exit=-0.05,     # 规则D: 回撤回升 > -5% 为终点
    shock=5.0,         # 规则S: 单日 |r| >= 5%
    shock_gap=10,      # 规则S: 10 个交易日内合并
    cluster_gap=10,    # 规则C: 10 个交易日内 >= 2 个标签日
    cluster_min=2,
    merge_gap=5,       # 并集/同规则事件间隔 <= 5 个交易日合并
    pre_days=5,        # 起点窗口向前扩展 5 日
    onset_days=10,     # 起点窗口 = [起点-5, min(终点, 起点+10)]
    run_gap=2,         # 预警串: 间隔 <= 2 日的预警合并为一次
    n_shift=1000,      # 循环平移零分布次数
)
# 外部事件库: (名称, 锚定交易日, 公开来源说明). 窗口固定为 [锚点-5, 锚点+10] 个交易日.
EXTERNAL_EVENTS = (
    ("武汉封城与春节后首个交易日", "2020-01-23", "2020-01-23 武汉封城; 2020-02-03 为春节后首个交易日"),
    ("海外疫情扩散与美股熔断", "2020-03-09", "2020-03-09 美股首次触发熔断"),
    ("快速上涨行情", "2020-07-06", "2020-07-06 沪深300 单日上涨约 5.5%"),
    ("春节后核心资产回调", "2021-02-18", "2021-02-18 春节后首个交易日, 抱团股开始回调"),
    ("双减与平台监管冲击", "2021-07-26", "2021-07-24 双减政策公布后的首个交易日"),
    ("俄乌冲突与中概股退市风险", "2022-03-07", "2022-02-24 俄乌冲突升级; 2022-03-16 国务院金融委会议"),
    ("上海封控与人民币贬值", "2022-04-25", "2022-03-28 上海分区封控; 2022-04-25 沪深300 下跌约 5.1%"),
    ("二十大后急跌", "2022-10-24", "2022-10-24 港股与 A 股大幅下跌"),
    ("防疫政策优化预期", "2022-11-01", "2022-11 月初防疫政策优化预期升温"),
    ("印花税减半", "2023-08-28", "2023-08-27 财政部宣布证券交易印花税减半"),
    ("微盘股流动性冲击与雪球敲入", "2024-01-22", "2024-01-22 起微盘股连续下跌; 2024-02-05 雪球产品集中敲入"),
    ("政策组合拳与国庆后回落", "2024-09-24", "2024-09-24 国新办发布会; 2024-10-09 沪深300 下跌约 7.3%"),
    ("美国对等关税冲击", "2025-04-07", "2025-04-02 美国宣布对等关税; 2025-04-07 沪深300 下跌约 7.3%"),
)
HAC_LAGS = {"未来1日绝对收益": 5, "未来5日绝对累计收益": 5, "未来20日实现波动": 20, "未来5日最大回撤": 5}
GRID_KS = (3, 5, 8, 10)
GRID_BANDS = (4, 8, 12, 16)
BASELINE_WINDOWS = dict(absorption=250, absorption_components=16, ar_short=15, ar_long=250, mean_corr=20, dy_window=250, dy_horizon=10, rv_window=20)
SECTOR_PRIOR = dict(w_within=1.0, w_between=0.1)
ALT_LABELS = dict(breadth_share=0.5, breadth_threshold=3.0, ew_threshold=3.0)


# ---------------------------------------------------------------------------
# 数据与核心 bundle
# ---------------------------------------------------------------------------
def load_case():
    prices = fc.fetch_industry_prices(DATA / "ths_industry_close.csv", START_DATE, END_DATE, False)
    csi_close = fc.fetch_csi300(DATA / "csi300_close.csv", START_DATE, END_DATE, False)
    returns, csi_ret = fc.make_returns(prices, csi_close, TRAIN_END, min_train_days=220)
    train = returns.loc[:TRAIN_END]
    test = returns.loc[TEST_START:]
    csi_train = csi_ret.loc[train.index]
    csi_test = csi_ret.loc[test.index]
    labels = (csi_test.abs() >= LABEL_THRESHOLD).to_numpy()
    return dict(prices=prices, csi_close=csi_close["沪深300"].astype(float), returns=returns, csi_ret=csi_ret,
                train=train, test=test, csi_train=csi_train, csi_test=csi_test, labels=labels)


def _ms(name: str, train_np, test_np, **kw) -> fc.ScoreBundle:
    base = dict(patch_sizes=PATCH_SIZES, top_k=TOP_K, graph_mode="correlation", basis_method="exact",
                random_state=SEED, threshold_quantile=Q)
    base.update(kw)
    return fc.multiscale_hbos(name, train_np, test_np, **base)


def build_core_bundles(train_np: np.ndarray, test_np: np.ndarray, csi_train: pd.Series, csi_test: pd.Series):
    bundles: Dict[str, fc.ScoreBundle] = {}
    bundles["main"] = _ms("图Laplacian多尺度", train_np, test_np)
    bundles["nograph"] = _ms("无图结构版本", train_np, test_np, basis_method="identity")
    seed_bundles = [_ms(f"随机图#{s}", train_np, test_np, graph_mode="random", random_state=int(s)) for s in RANDOM_SEEDS]
    tr, trm = fc.masked_average([b.train_score for b in seed_bundles], [b.train_mask for b in seed_bundles])
    te, tem = fc.masked_average([b.test_score for b in seed_bundles], [b.test_mask for b in seed_bundles])
    bundles["random"] = fc.ScoreBundle("随机图版本", fc.clean_scores(tr), trm, fc.clean_scores(te), tem,
                                       float(np.quantile(tr[trm], Q)), {"graph_mode": "random_multi_seed"},
                                       detector=seed_bundles[-1].detector, result=seed_bundles[-1].result,
                                       band_components=seed_bundles[-1].band_components)
    bundles["permuted"] = _ms("置乱相关图", train_np, test_np, graph_mode="permuted")
    bundles["time_only"] = _ms("仅时间残差规则", train_np, test_np, columns=[0])
    bundles["spec_only"] = _ms("联动结构残差单项", train_np, test_np, columns=[1])
    bundles["no_time"] = _ms("联动结构残差+分量能量(去时间残差)", train_np, test_np, columns=[1, 2, 3, 4])
    bundles["market"] = fc.market_baseline(csi_train, csi_test, Q)
    return bundles, seed_bundles


def series_bundle(name: str, train_score: pd.Series, test_score: pd.Series, q: float = Q, meta: Optional[dict] = None) -> fc.ScoreBundle:
    tr = train_score.to_numpy(dtype=np.float64)
    te = test_score.to_numpy(dtype=np.float64)
    train_mask = np.isfinite(tr)
    test_mask = np.isfinite(te)
    threshold = float(np.quantile(tr[train_mask], q))
    return fc.ScoreBundle(name, np.where(train_mask, tr, 0.0), train_mask, np.where(test_mask, te, 0.0), test_mask,
                          threshold, dict(meta or {}))


# ---------------------------------------------------------------------------
# 文献基线 (单体风险 / 网络关联 / 多变量湍流)
# ---------------------------------------------------------------------------
def garch11_fit(r: np.ndarray) -> Tuple[float, float, float, float]:
    """Gaussian QMLE for GARCH(1,1) via an unconstrained reparametrization + Nelder-Mead.

    omega = exp(w); alpha = 0.5*sigmoid(a); beta = (0.999 - alpha)*sigmoid(b), so that
    omega > 0, 0 < alpha < 0.5 and alpha + beta < 0.999 hold by construction.
    """
    r = np.asarray(r, dtype=np.float64)
    var = float(np.var(r))
    mu0 = float(np.mean(r))

    def unpack(theta):
        mu, w, a, b = theta
        omega = math.exp(w)
        alpha = 0.5 / (1.0 + math.exp(-a))
        beta = (0.999 - alpha) / (1.0 + math.exp(-b))
        return mu, omega, alpha, beta

    def nll(theta):
        mu, omega, alpha, beta = unpack(theta)
        eps = r - mu
        s2 = np.empty_like(r)
        s2[0] = var
        for t in range(1, r.size):
            s2[t] = omega + alpha * eps[t - 1] ** 2 + beta * s2[t - 1]
        s2 = np.maximum(s2, 1e-10)
        return 0.5 * float(np.sum(np.log(2.0 * np.pi * s2) + eps ** 2 / s2))

    best = None
    for a0, b0 in ((math.log(0.05 / 0.45), math.log(0.90 / (0.949 - 0.90))), (math.log(0.10 / 0.40), math.log(0.80 / (0.899 - 0.80)))):
        x0 = np.array([mu0, math.log(max(0.05 * var, 1e-6)), a0, b0])
        res = optimize.minimize(nll, x0, method="Nelder-Mead", options={"maxiter": 4000, "xatol": 1e-6, "fatol": 1e-8})
        if best is None or res.fun < best.fun:
            best = res
    return tuple(float(v) for v in unpack(best.x))


def garch11_next_sigma(r_all: pd.Series, params, var0: float) -> pd.Series:
    """sigma_{t+1|t}: 使用 t 及之前的收益 (与主方法信息集一致)."""
    mu, omega, alpha, beta = params
    r = r_all.to_numpy(dtype=np.float64)
    eps = r - mu
    s2 = np.empty_like(r)
    s2[0] = var0
    for t in range(1, r.size):
        s2[t] = omega + alpha * eps[t - 1] ** 2 + beta * s2[t - 1]
    next_s2 = omega + alpha * eps ** 2 + beta * s2
    return pd.Series(np.sqrt(np.maximum(next_s2, 1e-10)), index=r_all.index)


def rolling_mean_corr(returns_all: pd.DataFrame, window: int) -> pd.Series:
    """滚动窗口内行业两两相关系数的均值."""
    X = returns_all.to_numpy(dtype=np.float64)
    iu = np.triu_indices(X.shape[1], k=1)
    out = np.full(X.shape[0], np.nan)
    for t in range(window - 1, X.shape[0]):
        R = np.nan_to_num(np.corrcoef(X[t - window + 1: t + 1], rowvar=False))
        out[t] = float(np.mean(R[iu]))
    return pd.Series(out, index=returns_all.index)


def absorption_ratio(returns_all: pd.DataFrame, window: int, n_components: int) -> pd.Series:
    X = returns_all.to_numpy(dtype=np.float64)
    n = X.shape[0]
    out = np.full(n, np.nan)
    for t in range(window - 1, n):
        W = X[t - window + 1: t + 1]
        W = W - W.mean(axis=0)
        cov = W.T @ W / (window - 1)
        ev = np.linalg.eigvalsh(cov)
        out[t] = float(ev[-n_components:].sum() / max(ev.sum(), 1e-12))
    return pd.Series(out, index=returns_all.index)


def standardized_shift(series: pd.Series, short: int, long: int) -> pd.Series:
    return (series.rolling(short).mean() - series.rolling(long).mean()) / series.rolling(long).std()


def dy_total_connectedness(Y: np.ndarray, window: int, horizon: int, ridge: float = 0.0) -> np.ndarray:
    """Diebold-Yilmaz 总溢出指数: 滚动 VAR(1) + 广义方差分解 (Pesaran-Shin), 行归一化."""
    n, k = Y.shape
    out = np.full(n, np.nan)
    for t in range(window - 1, n):
        W = Y[t - window + 1: t + 1]
        X = np.column_stack([np.ones(window - 1), W[:-1]])
        Yt = W[1:]
        if ridge > 0:
            P = ridge * np.eye(k + 1)
            P[0, 0] = 0.0
            coef = np.linalg.solve(X.T @ X + P, X.T @ Yt)
        else:
            coef, *_ = np.linalg.lstsq(X, Yt, rcond=None)
        A = coef[1:].T
        U = Yt - X @ coef
        Sigma = U.T @ U / max(window - 1 - k - 1, 1)
        sig = np.maximum(np.diag(Sigma), 1e-12)
        num = np.zeros((k, k))
        den = np.zeros(k)
        Ph = np.eye(k)
        for _ in range(horizon):
            PS = Ph @ Sigma
            num += PS ** 2 / sig[None, :]
            den += np.einsum("ij,ij->i", PS, Ph)
            Ph = Ph @ A
        theta = num / np.maximum(den, 1e-12)[:, None]
        theta = theta / theta.sum(axis=1, keepdims=True)
        out[t] = 100.0 * (1.0 - float(np.trace(theta)) / k)
    return out


def turbulence_index(train_np: np.ndarray, all_np: np.ndarray) -> np.ndarray:
    lw = LedoitWolf().fit(train_np)
    mu = lw.location_
    P = lw.precision_
    D = all_np - mu
    return np.einsum("ti,ij,tj->t", D, P, D)


def build_literature_baselines(case: dict, sector_map: pd.Series) -> Tuple[Dict[str, fc.ScoreBundle], Dict[str, float]]:
    """返回 {key: bundle} 与校准期 GARCH(1,1) 参数 (表A1)."""
    returns_all = case["returns"]
    csi_all = case["csi_ret"]
    train_idx, test_idx = case["train"].index, case["test"].index

    # 单体风险
    params = garch11_fit(csi_all.loc[train_idx].to_numpy())
    garch_params = dict(zip(["mu", "omega", "alpha", "beta"], params))
    garch = garch11_next_sigma(csi_all, params, float(np.var(csi_all.loc[train_idx])))
    rv20 = csi_all.rolling(BASELINE_WINDOWS["rv_window"]).std()

    # 网络关联
    ar = absorption_ratio(returns_all, BASELINE_WINDOWS["absorption"], BASELINE_WINDOWS["absorption_components"])
    d_ar = standardized_shift(ar, BASELINE_WINDOWS["ar_short"], BASELINE_WINDOWS["ar_long"])
    mean_corr20 = rolling_mean_corr(returns_all, BASELINE_WINDOWS["mean_corr"])
    sector_returns = returns_all.T.groupby(sector_map.reindex(returns_all.columns).to_numpy()).mean().T
    tci = pd.Series(dy_total_connectedness(sector_returns.to_numpy(dtype=np.float64), BASELINE_WINDOWS["dy_window"], BASELINE_WINDOWS["dy_horizon"]), index=returns_all.index)
    turb = pd.Series(turbulence_index(case["train"].to_numpy(dtype=np.float64), returns_all.to_numpy(dtype=np.float64)), index=returns_all.index)

    def mk(key, name, s, meta):
        return key, series_bundle(name, s.loc[train_idx], s.loc[test_idx], meta=meta)

    bundles = dict([
        mk("garch", "GARCH(1,1)条件波动", garch, {"family": "单体风险"}),
        mk("rv20", "20日已实现波动", rv20, {"family": "单体风险"}),
        mk("absorption", "吸收率标准化偏移(ΔAR)", d_ar, {"family": "网络关联", "window": BASELINE_WINDOWS["absorption"]}),
        mk("mean_corr20", "20日平均相关", mean_corr20, {"family": "网络关联"}),
        mk("dy", "DY总溢出指数(15板块)", tci, {"family": "网络关联", "window": BASELINE_WINDOWS["dy_window"]}),
        mk("turbulence", "金融湍流指数", turb, {"family": "多变量异常"}),
    ])
    return bundles, garch_params


# ---------------------------------------------------------------------------
# 配对区块 bootstrap 与 HAC 回归
# ---------------------------------------------------------------------------
def block_indices(n: int, block: int, n_boot: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n_blocks = int(math.ceil(n / block))
    starts = rng.integers(0, n, size=(n_boot, n_blocks))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]) % n
    return idx.reshape(n_boot, -1)[:, :n]


def metric_triplet(y: np.ndarray, score: np.ndarray, pred: np.ndarray) -> np.ndarray:
    ap = average_precision_score(y, score) if y.any() else np.nan
    au = roc_auc_score(y, score) if y.any() and (~y).any() else np.nan
    f1 = f1_score(y, pred, zero_division=0)
    return np.array([ap, au, f1], dtype=np.float64)


def _prep(bundle: fc.ScoreBundle) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    score = fc.clean_scores(bundle.test_score)
    mask = np.asarray(bundle.test_mask, dtype=bool) & np.isfinite(score)
    return score, mask, score > bundle.threshold


def _pred_of(bundle: fc.ScoreBundle) -> np.ndarray:
    _, mask, pred = _prep(bundle)
    return pred & mask


def paired_block_bootstrap(ref: fc.ScoreBundle, other: fc.ScoreBundle, labels: np.ndarray, idx_matrix: np.ndarray) -> Dict[str, object]:
    sa, ma, pa = _prep(ref)
    sb, mb, pb = _prep(other)
    common = ma & mb
    y = np.asarray(labels, dtype=bool)
    point = metric_triplet(y[common], sa[common], pa[common]) - metric_triplet(y[common], sb[common], pb[common])
    deltas = []
    for idx in idx_matrix:
        v = common[idx]
        if not v.any():
            continue
        yy = y[idx][v]
        if not yy.any() or yy.all():
            continue
        deltas.append(metric_triplet(yy, sa[idx][v], pa[idx][v]) - metric_triplet(yy, sb[idx][v], pb[idx][v]))
    D = np.asarray(deltas)
    lo = np.nanquantile(D, 0.025, axis=0)
    hi = np.nanquantile(D, 0.975, axis=0)
    p_one = (1 + np.sum(D <= 0, axis=0)) / (D.shape[0] + 1)
    return dict(point=point, lo=lo, hi=hi, p_one=p_one)


def paired_bootstrap_rows(ref: fc.ScoreBundle, others: Sequence[fc.ScoreBundle], labels: np.ndarray, idx_matrix: np.ndarray) -> pd.DataFrame:
    rows = []
    for other in others:
        r = paired_block_bootstrap(ref, other, labels, idx_matrix)
        row: Dict[str, object] = {"对照方法": other.name}
        for i, m in enumerate(("AUPRC", "AUROC", "F1")):
            row[f"Δ{m}"] = float(r["point"][i])
            row[f"{m} 95%CI"] = f"[{r['lo'][i]:+.3f}, {r['hi'][i]:+.3f}]"
            row[f"{m}单侧p"] = float(r["p_one"][i])
        rows.append(row)
    return pd.DataFrame(rows)


def ols_hac(y: np.ndarray, X: np.ndarray, lags: int):
    """OLS 系数与 Newey-West (Bartlett) 标准误. 返回 beta, t_nw, p_nw."""
    y = np.asarray(y, dtype=np.float64)
    X = np.asarray(X, dtype=np.float64)
    n, k = X.shape
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ X.T @ y
    u = y - X @ beta
    Xu = X * u[:, None]
    S = Xu.T @ Xu / n
    for lag in range(1, lags + 1):
        w = 1.0 - lag / (lags + 1.0)
        G = Xu[lag:].T @ Xu[:-lag] / n
        S += w * (G + G.T)
    V = n * XtX_inv @ S @ XtX_inv
    se = np.sqrt(np.maximum(np.diag(V), 0.0))
    t_nw = np.divide(beta, se, out=np.full_like(beta, np.nan), where=se > 0)
    p_nw = 2.0 * stats.t.sf(np.abs(t_nw), df=max(n - k, 1))
    return beta, t_nw, p_nw


def holm_adjust(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=np.float64)
    m = p.size
    order = np.argsort(p)
    adjusted = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * p[idx])
        running = max(running, val)
        adjusted[idx] = running
    return adjusted


def mechanism_regression_hac_rows(test_market: pd.Series, bundle: fc.ScoreBundle) -> pd.DataFrame:
    dates = test_market.index
    score = pd.Series(fc.clean_scores(bundle.test_score), index=dates)
    valid = pd.Series(np.asarray(bundle.test_mask, dtype=bool), index=dates)
    warning = ((score > bundle.threshold) & valid).astype(float)
    controls = pd.DataFrame({
        "当日收益": test_market.astype(float),
        "当日绝对收益": test_market.abs(),
        "历史20日波动": test_market.rolling(20, min_periods=10).std(),
    }, index=dates)
    targets = [
        ("未来1日绝对收益", test_market.shift(-1).abs()),
        ("未来5日绝对累计收益", fc.future_abs_cumulative_return(test_market, 5)),
        ("未来20日实现波动", fc.future_realized_volatility(test_market, 20)),
        ("未来5日最大回撤", fc.future_max_drawdown(test_market, 5)),
    ]
    rows, p_diff, p_reg = [], [], []
    for name, target in targets:
        lag = HAC_LAGS[name]
        frame = pd.concat([target.rename("y"), score.rename("score"), warning.rename("w"), controls, valid.rename("valid")], axis=1)
        frame = frame.replace([np.inf, -np.inf], np.nan).dropna()
        frame = frame[frame["valid"].astype(bool)]
        y = frame["y"].to_numpy(dtype=np.float64)
        w = frame["w"].to_numpy(dtype=np.float64)
        bd, td, pdiff = ols_hac(y, np.column_stack([np.ones(len(frame)), w]), lag)
        Z = frame[["score"] + list(controls.columns)].to_numpy(dtype=np.float64)
        sd = Z.std(axis=0)
        Z = (Z - Z.mean(axis=0)) / np.where(sd > 1e-12, sd, 1.0)
        bc, tc, pc = ols_hac(y, np.column_stack([np.ones(len(frame)), Z]), lag)
        rows.append({
            "未来风险变量": name,
            "预警组均值": float(y[w == 1].mean()) if (w == 1).any() else np.nan,
            "非预警组均值": float(y[w == 0].mean()) if (w == 0).any() else np.nan,
            "均值差": float(bd[1]), "差异t(NW)": float(td[1]), "控制回归系数": float(bc[1]), "回归t(NW)": float(tc[1]),
            "样本数": int(len(frame)),
        })
        p_diff.append(float(pdiff[1]))
        p_reg.append(float(pc[1]))
    df = pd.DataFrame(rows)
    df["差异Holm-p"] = holm_adjust(np.array(p_diff))
    df["回归Holm-p"] = holm_adjust(np.array(p_reg))
    return df


# ---------------------------------------------------------------------------
# 预先定义的事件库与事件级评价
# ---------------------------------------------------------------------------
def _episodes_from_flags(flags: np.ndarray, gap: int) -> List[Tuple[int, int]]:
    pos = np.flatnonzero(np.asarray(flags, dtype=bool))
    if pos.size == 0:
        return []
    episodes = []
    start = end = int(pos[0])
    for p in pos[1:]:
        p = int(p)
        if p - end <= gap:
            end = p
        else:
            episodes.append((start, end))
            start = end = p
    episodes.append((start, end))
    return episodes


def _merge_windows(windows: Sequence[Tuple[int, int]], gap: int) -> List[Tuple[int, int]]:
    out: List[Tuple[int, int]] = []
    for s, e in sorted(windows):
        if out and s - out[-1][1] <= gap:
            out[-1] = (out[-1][0], max(out[-1][1], e))
        else:
            out.append((s, e))
    return out


def build_event_library(csi_close: pd.Series, csi_ret: pd.Series, test_index: pd.DatetimeIndex, rules: Dict[str, object] = EVENT_RULES) -> pd.DataFrame:
    """仅依赖沪深300 收盘价/收益率的规则化事件库 (不看任何模型分数)."""
    drawdown = csi_close / csi_close.rolling(int(rules["dd_window"]), min_periods=1).max() - 1.0
    dd = drawdown.reindex(test_index).to_numpy(dtype=np.float64)
    r = csi_ret.reindex(test_index).to_numpy(dtype=np.float64)
    n = len(test_index)

    rule_d: List[Tuple[int, int]] = []
    in_episode, start = False, 0
    for i in range(n):
        if not in_episode and dd[i] <= rules["dd_enter"]:
            in_episode, start = True, i
        elif in_episode and dd[i] > rules["dd_exit"]:
            rule_d.append((start, i))
            in_episode = False
    if in_episode:
        rule_d.append((start, n - 1))
    rule_d = _merge_windows(rule_d, int(rules["merge_gap"]))

    rule_s = _episodes_from_flags(np.abs(r) >= rules["shock"], int(rules["shock_gap"]))
    label = np.abs(r) >= LABEL_THRESHOLD
    rule_c = [(s, e) for s, e in _episodes_from_flags(label, int(rules["cluster_gap"])) if int(label[s:e + 1].sum()) >= int(rules["cluster_min"])]
    union = _merge_windows(list(rule_d) + list(rule_s) + list(rule_c), int(rules["merge_gap"]))

    rows = []
    for rule, wins in (("D", rule_d), ("S", rule_s), ("C", rule_c), ("U", union)):
        for j, (s, e) in enumerate(wins, 1):
            rows.append({"规则": rule, "事件编号": f"{rule}{j}", "起点": test_index[s].strftime("%Y-%m-%d"),
                         "终点": test_index[e].strftime("%Y-%m-%d"), "交易日数": e - s + 1, "起点位置": s, "终点位置": e,
                         "起点回撤": float(dd[s]), "窗口内最大绝对收益": float(np.max(np.abs(r[s:e + 1])))})
    return pd.DataFrame(rows)


def external_event_windows(test_index: pd.DatetimeIndex, rules: Dict[str, object] = EVENT_RULES) -> pd.DataFrame:
    rows = []
    for j, (name, anchor, source) in enumerate(EXTERNAL_EVENTS, 1):
        a = int(np.searchsorted(test_index.values, pd.Timestamp(anchor).to_datetime64(), side="left"))
        if a >= len(test_index):
            continue
        s = a
        e = min(len(test_index) - 1, a + int(rules["onset_days"]))
        rows.append({"规则": "X", "事件编号": f"X{j}", "事件": name, "锚定日": test_index[a].strftime("%Y-%m-%d"), "起点": test_index[s].strftime("%Y-%m-%d"),
                     "终点": test_index[e].strftime("%Y-%m-%d"), "交易日数": e - s + 1, "起点位置": s, "终点位置": e, "来源说明": source})
    return pd.DataFrame(rows)


def _windows(df: pd.DataFrame, rule: str) -> List[Tuple[int, int]]:
    sub = df[df["规则"] == rule]
    return [(int(s), int(e)) for s, e in zip(sub["起点位置"], sub["终点位置"])]


def event_metrics_for_windows(pred: np.ndarray, windows: Sequence[Tuple[int, int]], rules: Dict[str, object] = EVENT_RULES) -> Tuple[List[dict], dict]:
    details = []
    for s, e in windows:
        a = max(0, s - int(rules["pre_days"]))
        b = min(e, s + int(rules["onset_days"]))
        seg = pred[a:b + 1]
        hit = bool(seg.any())
        first = a + int(np.argmax(seg)) if hit else None
        details.append(dict(hit=hit, first=first, lead=(s - first) if hit else np.nan))
    hits = np.array([d["hit"] for d in details], dtype=bool)
    leads = np.array([d["lead"] for d in details], dtype=np.float64)
    summary = dict(
        n_events=len(windows),
        n_hits=int(hits.sum()),
        hit_rate=float(hits.mean()) if len(windows) else np.nan,
        median_lead=float(np.nanmedian(leads)) if hits.any() else np.nan,
    )
    return details, summary


def event_null_distribution(pred: np.ndarray, windows_by_rule: Dict[str, Sequence[Tuple[int, int]]], rules=EVENT_RULES, seed: int = SEED):
    """预警序列循环平移 n_shift 次, 得到同预警率下各类事件命中率的零分布."""
    rng = np.random.default_rng(seed)
    n = len(pred)
    shifts = rng.integers(1, n, size=int(rules["n_shift"]))
    hit = {k: [] for k in windows_by_rule}
    for sh in shifts:
        p = np.roll(pred, int(sh))
        for k, wins in windows_by_rule.items():
            hit[k].append(event_metrics_for_windows(p, wins, rules)[1]["hit_rate"])
    return {k: np.asarray(v) for k, v in hit.items()}


def event_summary_rows(bundles: Dict[str, fc.ScoreBundle], library: pd.DataFrame, external: pd.DataFrame, rules=EVENT_RULES) -> pd.DataFrame:
    windows = {"U": _windows(library, "U"), "X": _windows(external, "X")}
    rows = []
    for key, bundle in bundles.items():
        pred = _pred_of(bundle)
        null_hit = event_null_distribution(pred, windows, rules)
        row: Dict[str, object] = {"方法": bundle.name, "预警日占比": float(pred.mean())}
        for rule in ("U", "X"):
            _, summ = event_metrics_for_windows(pred, windows[rule], rules)
            row[f"命中{rule}"] = f"{summ['n_hits']}/{summ['n_events']}"
            row[f"随机命中率{rule}"] = float(np.mean(null_hit[rule]))
            row[f"命中p值{rule}"] = float(np.mean(null_hit[rule] >= summ["hit_rate"] - 1e-12))
            if rule == "U":
                row["中位提前期U"] = summ["median_lead"]
        rows.append(row)
    return pd.DataFrame(rows)


def event_detail_rows(bundle: fc.ScoreBundle, test: pd.DataFrame, library: pd.DataFrame, external: pd.DataFrame, rules=EVENT_RULES) -> pd.DataFrame:
    dates = test.index
    score = fc.clean_scores(bundle.test_score)
    pred = _pred_of(bundle)
    rows = []
    specs = [(row["事件编号"], row["规则"], int(row["起点位置"]), int(row["终点位置"]), row.get("事件", "")) for _, row in library[library["规则"] == "U"].iterrows()]
    specs += [(row["事件编号"], "X", int(row["起点位置"]), int(row["终点位置"]), row["事件"]) for _, row in external.iterrows()]
    for code, rule, s, e, name in specs:
        details, _ = event_metrics_for_windows(pred, [(s, e)], rules)
        d = details[0]
        # 外部事件的峰值窗口与命中窗口一致 [锚定日-pre_days, 锚定日+onset_days]; 规则事件取整个事件区间
        ps = max(0, s - int(rules["pre_days"])) if rule == "X" else s
        peak = ps + int(np.argmax(score[ps:e + 1]))
        contrib = fc.channel_tv_contribution(bundle.detector, test.iloc[peak].to_numpy(), test.columns)
        rows.append({
            "事件": f"{code} {name}".strip(), "窗口": f"{dates[ps].strftime('%Y-%m-%d')}--{dates[e].strftime('%Y-%m-%d')}",
            "首次触发日": dates[d["first"]].strftime("%Y-%m-%d") if d["hit"] else "--",
            "提前期": int(d["lead"]) if d["hit"] else np.nan,
            "峰值日": dates[peak].strftime("%Y-%m-%d"), "峰值分数": float(score[peak]),
            "主要贡献行业": "、".join(contrib.head(3).index.tolist()),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 图结构对照、超参网格、经济机制验证、替代标签
# ---------------------------------------------------------------------------
def sector_prior_adjacency(columns: Sequence[str], sector_map: pd.Series, w_within: float, w_between: float) -> np.ndarray:
    sec = sector_map.reindex(columns).to_numpy()
    same = sec[:, None] == sec[None, :]
    adjacency = np.where(same, w_within, w_between).astype(np.float64)
    np.fill_diagonal(adjacency, 0.0)
    return adjacency


def graph_comparison_rows(columns: Sequence[str], train_np: np.ndarray, test_np: np.ndarray, labels: np.ndarray, main: fc.ScoreBundle, sector_map: pd.Series, idx_matrix: np.ndarray):
    signed = _ms("有符号相关图", train_np, test_np, graph_mode="signed")
    prior = _ms("板块先验图", train_np, test_np, adjacency=sector_prior_adjacency(columns, sector_map, **SECTOR_PRIOR))
    corr_train = np.corrcoef(train_np, rowvar=False)
    min_corr = float(np.min(corr_train[np.triu_indices_from(corr_train, k=1)]))
    rows = []
    for bundle in (main, signed, prior):
        m = fc.metric_row(bundle, labels)
        row = {"图结构": bundle.name, **{k: m[k] for k in ("AUPRC", "AUROC", "F1", "预警日占比")}}
        if bundle is not main:
            r = paired_block_bootstrap(main, bundle, labels, idx_matrix)
            for i, name in enumerate(("AUPRC", "AUROC", "F1")):
                row[f"Δ{name} 95%CI"] = f"[{r['lo'][i]:+.3f}, {r['hi'][i]:+.3f}]"
        rows.append(row)
    return pd.DataFrame(rows), min_corr


def hyperparameter_grid_rows(train_np: np.ndarray, test_np: np.ndarray, labels: np.ndarray) -> pd.DataFrame:
    rows = []
    for k in GRID_KS:
        for b in GRID_BANDS:
            m = fc.metric_row(_ms(f"k={k},C={b}", train_np, test_np, top_k=k, n_low=b, n_high=b), labels)
            rows.append({"k": k, "C": b, "AUPRC": m["AUPRC"], "AUROC": m["AUROC"], "F1": m["F1"]})
    return pd.DataFrame(rows)


def write_grid_tex(path: Path, grid: pd.DataFrame) -> None:
    lines = [r"\begin{tabular}{l" + "r" * len(GRID_BANDS) + "}", r"\toprule",
             "邻居数$k$ / 频带维数$C_\\ell=C_h$ & " + " & ".join(str(b) for b in GRID_BANDS) + r" \\", r"\midrule"]
    for k in GRID_KS:
        cells = []
        for b in GRID_BANDS:
            r = grid[(grid["k"] == k) & (grid["C"] == b)].iloc[0]
            cells.append(f"{r['AUPRC']:.3f}/{r['AUROC']:.3f}/{r['F1']:.3f}")
        lines.append(f"{k} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def daily_components(detector: GraphSpecAD, returns_all: pd.DataFrame) -> pd.DataFrame:
    X = returns_all.to_numpy(dtype=np.float64)
    xn = (X - detector.mean_) / detector.scale_
    Ql, Qh, L = detector.basis_.low_basis, detector.basis_.high_basis, detector.basis_.laplacian
    low = ((xn @ Ql) ** 2).sum(axis=1) / Ql.shape[1]
    high = ((xn @ Qh) ** 2).sum(axis=1) / Qh.shape[1]
    tv = np.einsum("ti,ij,tj->t", xn, L, xn)
    total = np.maximum((xn ** 2).sum(axis=1), 1e-12)
    return pd.DataFrame({"low_energy": low, "high_energy": high, "graph_tv": tv,
                         "low_share": low * Ql.shape[1] / total}, index=returns_all.index)


def mechanism_proxies(detector: GraphSpecAD, returns_all: pd.DataFrame, sector_map: pd.Series) -> pd.DataFrame:
    X = returns_all.to_numpy(dtype=np.float64)
    xn = (X - detector.mean_) / detector.scale_
    breadth = np.abs(2.0 * np.mean(X > 0, axis=1) - 1.0)
    ew_mean_sq = np.mean(xn, axis=1) ** 2
    dispersion = np.std(xn, axis=1, ddof=1)
    sec = sector_map.reindex(returns_all.columns).to_numpy()
    resid = xn.copy()
    for s in np.unique(sec):
        m = sec == s
        resid[:, m] = xn[:, m] - xn[:, m].mean(axis=1, keepdims=True)
    within = np.std(resid, axis=1, ddof=1)
    A = (detector.basis_.adjacency > 0).astype(np.float64)
    deg = np.maximum(A.sum(axis=1), 1.0)
    neighbor_dev = np.mean(np.abs(xn - (xn @ A) / deg), axis=1)
    return pd.DataFrame({"breadth": breadth, "ew_mean_sq": ew_mean_sq, "dispersion": dispersion,
                         "within_sector_dispersion": within, "neighbor_deviation": neighbor_dev}, index=returns_all.index)


COMPONENT_NAMES = {"low_energy": "低频共同风险", "high_energy": "高频局部背离", "graph_tv": "图总变差", "low_share": "低频能量占比"}
PROXY_NAMES = {"breadth": "同向行业广度", "ew_mean_sq": "等权均值收益平方", "dispersion": "横截面离散度",
               "within_sector_dispersion": "板块内离散度", "neighbor_deviation": "邻居相对偏离"}
MECHANISM_PAIRS = [
    ("low_energy", "breadth"), ("low_energy", "ew_mean_sq"), ("low_share", "breadth"),
    ("high_energy", "dispersion"), ("high_energy", "within_sector_dispersion"), ("high_energy", "neighbor_deviation"),
    ("graph_tv", "dispersion"),
]


def mechanism_validation_rows(components: pd.DataFrame, proxies: pd.DataFrame, train_idx: pd.DatetimeIndex, test_idx: pd.DatetimeIndex, lag: int = 20) -> pd.DataFrame:
    rows = []
    for comp, prox in MECHANISM_PAIRS:
        c = components[comp]
        p = proxies[prox]
        row: Dict[str, object] = {"分量": COMPONENT_NAMES[comp], "代理变量": PROXY_NAMES[prox]}
        for label, idx in (("校准期", train_idx), ("验证期", test_idx)):
            frame = pd.concat([c.loc[idx], p.loc[idx]], axis=1).dropna()
            row[f"Spearman({label})"] = float(stats.spearmanr(frame.iloc[:, 0], frame.iloc[:, 1]).correlation) if len(frame) > 10 else np.nan
        frame = pd.concat([c.loc[test_idx], p.loc[test_idx]], axis=1).dropna()
        z = (frame - frame.mean()) / frame.std(ddof=1)
        beta, t_nw, _ = ols_hac(z.iloc[:, 0].to_numpy(), np.column_stack([np.ones(len(z)), z.iloc[:, 1].to_numpy()]), lag)
        row.update({"标准化系数(验证期)": float(beta[1]), "NW t值": float(t_nw[1])})
        rows.append(row)
    return pd.DataFrame(rows)


def event_mechanism_rows(bundle: fc.ScoreBundle, components: pd.DataFrame, test: pd.DataFrame, library: pd.DataFrame) -> pd.DataFrame:
    """规则事件峰值日的低频能量占比与最大同向行业占比 (表6)."""
    score = fc.clean_scores(bundle.test_score)
    dates = test.index
    same_dir = np.maximum((test > 0).mean(axis=1), (test < 0).mean(axis=1))
    rows = []
    for _, r in library[library["规则"] == "U"].iterrows():
        s, e = int(r["起点位置"]), int(r["终点位置"])
        day = dates[s + int(np.argmax(score[s:e + 1]))]
        rows.append({"事件": r["事件编号"], "低频能量占比": float(components.loc[day, "low_share"]), "最大同向行业占比": float(same_dir.loc[day])})
    return pd.DataFrame(rows)


def alternative_labels(train: pd.DataFrame, test: pd.DataFrame, csi_test: pd.Series) -> Dict[str, np.ndarray]:
    share = (test.abs() >= ALT_LABELS["breadth_threshold"]).mean(axis=1)
    return {
        "L0 沪深300|r|>=3%": (csi_test.abs() >= LABEL_THRESHOLD).to_numpy(),
        "L1 行业广度>=50%": (share >= ALT_LABELS["breadth_share"]).to_numpy(),
        "L3 等权行业|r|>=3%": (test.mean(axis=1).abs() >= ALT_LABELS["ew_threshold"]).to_numpy(),
    }


def alt_label_rows(bundles: Dict[str, fc.ScoreBundle], label_sets: Dict[str, np.ndarray]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for key, bundle in bundles.items():
        row: Dict[str, object] = {"方法": bundle.name}
        for lname, y in label_sets.items():
            m = fc.metric_row(bundle, y)
            short = lname.split(" ")[0]
            row[f"{short} AUPRC"] = m["AUPRC"]
            row[f"{short} AUROC"] = m["AUROC"]
        rows.append(row)
    base = pd.DataFrame([{"标签": k, "风险日数": int(v.sum()), "占比": float(v.mean()),
                          "与L0重合天数": int((v & label_sets["L0 沪深300|r|>=3%"]).sum())} for k, v in label_sets.items()])
    return pd.DataFrame(rows), base


# ---------------------------------------------------------------------------
# 主结果汇总、案例与可复现细节
# ---------------------------------------------------------------------------


def metric_rows(bundles: Dict[str, fc.ScoreBundle], labels: np.ndarray) -> pd.DataFrame:
    rows = []
    for key, bundle in bundles.items():
        m = fc.metric_row(bundle, labels)
        rows.append({"方法": bundle.name, "AUPRC": m["AUPRC"], "AUROC": m["AUROC"], "F1": m["F1"], "预警日占比": m["预警日占比"]})
    return pd.DataFrame(rows)


def market_baseline_without_today(csi_train: pd.Series, csi_test: pd.Series) -> fc.ScoreBundle:
    tr = csi_train.abs().shift(1).rolling(5, min_periods=1).mean()
    te = pd.concat([csi_train.abs(), csi_test.abs()]).shift(1).rolling(5, min_periods=1).mean().loc[csi_test.index]
    return series_bundle("市场波动基准(剔除当日)", tr, te)


def case_rows(case: dict, main: fc.ScoreBundle, components: pd.DataFrame, date: str = "2024-02-05") -> pd.DataFrame:
    """§6.3 案例引用的数值."""
    dates = case["test"].index
    pos = int(dates.get_loc(pd.Timestamp(date)))
    score = fc.clean_scores(main.test_score)
    day = case["test"].iloc[pos]
    rows = [
        {"项目": "日期", "数值": date},
        {"项目": "沪深300当日收益(%)", "数值": float(case["csi_test"].iloc[pos])},
        {"项目": "下跌行业数/行业数", "数值": f"{int((day < 0).sum())}/{len(day)}"},
        {"项目": "行业收益横截面标准差(%)", "数值": float(day.std(ddof=1))},
        {"项目": "预警分数", "数值": float(score[pos])},
        {"项目": "分数在验证期的名次", "数值": int((score > score[pos]).sum() + 1)},
        {"项目": "低频能量占比", "数值": float(components.loc[pd.Timestamp(date), "low_share"])},
        {"项目": "收益最低5行业", "数值": "、".join(day.sort_values().head(5).index.tolist())},
        {"项目": "上涨行业(收益%)", "数值": "、".join(f"{k}({v:.2f})" for k, v in day[day > 0].items())},
        {"项目": "收益最高5行业", "数值": "、".join(day.sort_values().tail(5).index.tolist()[::-1])},
    ]
    return pd.DataFrame(rows)


FORM_EXAMPLE_DATES = ("2024-02-05", "2022-06-30", "2021-09-28")  # 引言示例: 共同冲击、局部背离、结构失衡


def form_example_rows(case: dict, main: fc.ScoreBundle, components: pd.DataFrame) -> pd.DataFrame:
    """引言三个示例交易日的行情与分量在校准期分布中的分位 (§1、§6.3); 仅作概念说明, 不是检验样本."""
    n_high = main.detector.basis_.high_basis.shape[1]
    n_low = main.detector.basis_.low_basis.shape[1]
    components = components.assign(high_share=components["low_share"] * (components["high_energy"] * n_high) / (components["low_energy"] * n_low))
    calib = components.loc[case["train"].index]
    score = pd.Series(fc.clean_scores(main.test_score), index=case["test"].index)
    rows = []
    for date in FORM_EXAMPLE_DATES:
        day = pd.Timestamp(date)
        ret = case["test"].loc[day]
        rows.append({"日期": date, "沪深300收益(%)": float(case["csi_test"].loc[day]), "上涨行业数": int((ret > 0).sum()), "下跌行业数": int((ret < 0).sum()),
                     **{f"{name}校准期分位": float((calib[c] <= components.loc[day, c]).mean())
                        for c, name in (("low_share", "低频能量占比"), ("high_share", "高频能量占比"), ("graph_tv", "图总变差"))},
                     "预警分数": float(score.loc[day]), "是否预警": bool(score.loc[day] > main.threshold),
                     "收益最低3行业": "、".join(f"{k}({v:.1f})" for k, v in ret.nsmallest(3).items()),
                     "收益最高3行业": "、".join(f"{k}({v:.1f})" for k, v in ret.nlargest(3).items())})
    return pd.DataFrame(rows)


GARCH_SYMBOLS = {"mu": r"\mu", "omega": r"\omega", "alpha": r"\alpha", "beta": r"\beta"}


def reproducibility_rows(case: dict, garch_params: Dict[str, float], min_corr: float) -> List[Dict[str, object]]:
    prices = case["prices"]
    kept = list(case["returns"].columns)
    first_valid = prices.apply(lambda s: s.first_valid_index())
    dropped = [c for c in prices.columns if c not in kept]
    dropped_desc = "; ".join(f"{c}({first_valid[c].date()})" for c in sorted(dropped, key=lambda c: first_valid[c]))
    nan_boards = prices[kept].isna().sum()
    nan_desc = "; ".join(f"{c}({int(v)})" for c, v in nan_boards[nan_boards > 0].items())
    sha = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()[:16] for p in (DATA / "ths_industry_close.csv", DATA / "csi300_close.csv")}
    import sklearn, scipy, matplotlib  # noqa: E401
    rows = [
        {"项目": "数据接口", "说明": "AKShare: stock_board_industry_name_ths(); stock_board_industry_index_ths(symbol, start_date=20140101, end_date=20260504); index_zh_a_hist(symbol=000300, period=daily)"},
        {"项目": "抓取日期与数据快照", "说明": f"数据于 2026-05-04 通过上述接口一次性抓取并固化为缓存文件, 全部结果基于该快照; 数据末观测 {case['returns'].index.max().date()}"},
        {"项目": "数据文件哈希(sha256前16位)", "说明": "; ".join(f"{k}: {v}" for k, v in sha.items())},
        {"项目": "行业板块清单", "说明": f"抓取日同花顺行业板块分类共 {prices.shape[1]} 个板块"},
        {"项目": "行业筛选规则", "说明": f"按数据可得性保留自 2014-01-02 (指数首观测日) 起具有完整日度序列的 {len(kept)} 个板块, 筛选不使用任何收益或结果信息; 收益率序列自 {case['returns'].index.min().date()} 起"},
        {"项目": "被剔除板块(首观测日)", "说明": dropped_desc},
        {"项目": "孤立缺失值处理", "说明": f"保留板块中含 1--2 个孤立缺失的板块前向填充: {nan_desc}"},
        {"项目": "复权处理", "说明": "同花顺行业指数与沪深300 均为价格指数(不含股息再投资), 不涉及个股复权"},
        {"项目": "状态变量", "说明": "日对数收益率(%), 校准期均值/标准差标准化"},
        {"项目": "联动图", "说明": "校准期 Pearson 相关, 每个行业保留 $|\\rho_{ij}|$ 最大的 $k=5$ 个邻居后对称化, 边权为 $|\\rho_{ij}|$; 有符号图与之相同 (校准期无负相关行业对, 最小相关 %.3f)" % min_corr},
        {"项目": "谱基", "说明": "归一化 Laplacian 精确特征分解, 低频/高频维数 $C_\\ell=C_h=\\min(8,\\lfloor C/4\\rfloor)=8$, 中频不单独进入打分, 但经由图总变差参与评分"},
        {"项目": "残差模型", "说明": "$p$ 阶向量自回归岭回归闭式解, $\\lambda=10^{-2}$ (标准化输入), 截距不惩罚, 奇异时退化为伪逆; $p\\in\\{5,10,20\\}$"},
        {"项目": "HBOS", "说明": "各维度以校准期 $[0.001, 0.999]$ 分位为界均匀划分 $B=32$ 个箱, 密度除以最大密度, 下限 $10^{-12}$, 越界惩罚 $\\max_m(-\\log\\widetilde p_m)+\\log(B+1)$"},
        {"项目": "缺失窗口规则", "说明": "各尺度前 $p$ 个交易日不评分, 多尺度取可用尺度均值 (验证期 1532 个交易日中前 5 日无分数, 有效 1527 日); 验证期评分不回溯借用校准期尾部"},
        {"项目": "稳健标准化", "说明": "校准期中位数与 $1.4826\\,\\mathrm{MAD}$; MAD 为零时退化为标准差; 残差取正向偏离, 能量取绝对偏离"},
        {"项目": "阈值", "说明": f"所有方法均取各自校准期分数的 {Q} 分位, 验证期不再估计"},
        {"项目": "随机种子", "说明": f"主方法随机种子 {SEED} (仅影响随机图与置乱图); 随机图种子 {list(RANDOM_SEEDS)}; 区块 bootstrap 种子 {SEED}, 块长 {BLOCK} 个交易日; 循环平移种子 {SEED}"},
        {"项目": "GARCH(1,1)参数(校准期QMLE)", "说明": "; ".join(f"${GARCH_SYMBOLS.get(k, k)}={v:.4f}$" for k, v in garch_params.items()) + " (参数在校准期估定后固定)"},
        {"项目": "文献基线窗口", "说明": f"吸收率 250 日/16 主成分, ΔAR=15 日均值相对 250 日均值的标准化偏移; 平均相关 20 日; DY 溢出 250 日窗口 VAR(1) 广义方差分解 10 步 (15 板块均值收益); 已实现波动 20 日; 湍流指数用校准期 Ledoit-Wolf 协方差"},
        {"项目": "软件环境", "说明": f"Python {platform.python_version()}, numpy {np.__version__}, pandas {pd.__version__}, scikit-learn {sklearn.__version__}, scipy {scipy.__version__}, matplotlib {matplotlib.__version__}"},
        {"项目": "代码", "说明": "GitHub 公开仓库 https://github.com/qslim/cross-industry-linkage-monitor, 含 graphspecad.py (核心方法) 与 paper/scripts/ 下的案例、检验与制表脚本, 运行说明见仓库 README"},
    ]
    return rows


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def _write(df: pd.DataFrame, stem: str) -> None:
    df.to_csv(RESULTS / f"{stem}.csv", index=False, encoding="utf-8-sig")


def pre_specify(case: dict) -> Tuple[pd.DataFrame, pd.DataFrame]:
    library = build_event_library(case["csi_close"], case["csi_ret"], case["test"].index)
    external = external_event_windows(case["test"].index)
    library.to_csv(DATA / "event_library.csv", index=False, encoding="utf-8-sig")
    external.to_csv(DATA / "external_events.csv", index=False, encoding="utf-8-sig")
    return library, external


def main() -> None:
    import time
    t0 = time.time()

    for _d in (TABLES, DATA, RESULTS):
        _d.mkdir(parents=True, exist_ok=True)
    case = load_case()
    library, external = pre_specify(case)
    print(f"[rev] event library: U={sum(library['规则']=='U')} X={len(external)}")

    sector_map = pd.read_csv(DATA / "industry_sector_map.csv", encoding="utf-8-sig").set_index("行业")["板块"]
    train_np = case["train"].to_numpy(dtype=np.float64)
    test_np = case["test"].to_numpy(dtype=np.float64)
    labels = case["labels"]
    core, seed_bundles = build_core_bundles(train_np, test_np, case["csi_train"], case["csi_test"])
    main_b = core["main"]
    print(f"[rev] core bundles built ({time.time() - t0:.1f}s); main metrics: {fc.metric_row(main_b, labels)}")

    lit, garch_params = build_literature_baselines(case, sector_map)
    core["market_no_today"] = market_baseline_without_today(case["csi_train"], case["csi_test"])
    print(f"[rev] literature baselines built ({time.time() - t0:.1f}s)")

    all_bundles: Dict[str, fc.ScoreBundle] = {**core, **lit}
    idx_matrix = block_indices(len(test_np), BLOCK, N_BOOT, SEED)

    # (1) 主结果汇总 (表2)
    _write(metric_rows(all_bundles, labels), "finance_results_extended")

    # (2) 配对区块 bootstrap (表3) 与随机图逐种子比较
    others = [core[k] for k in ("nograph", "random", "permuted", "market", "time_only", "spec_only", "no_time")] + list(lit.values())
    paired = paired_bootstrap_rows(main_b, others, labels, idx_matrix)
    _write(paired, "paired_bootstrap")
    metrics = ("AUPRC", "AUROC", "F1")
    seed_df = pd.DataFrame([{"方法": b.name, **{m: fc.metric_row(b, labels)[m] for m in metrics}} for b in seed_bundles])
    main_m = fc.metric_row(main_b, labels)
    seed_df.loc[len(seed_df)] = {"方法": "主方法优于的种子数", **{m: int((seed_df[m] < main_m[m]).sum()) for m in metrics}}
    seed_df.to_csv(RESULTS / "random_graph_members_metrics.csv", index=False, encoding="utf-8-sig")
    print(f"[rev] paired bootstrap done ({time.time() - t0:.1f}s)")

    # (3) 未来风险回归, Newey-West 标准误与 Holm 校正 (表8)
    hac = mechanism_regression_hac_rows(case["csi_test"], main_b)
    _write(hac, "mechanism_regression_hac")

    # (4) 事件库评价 (表5、表6、表A11)
    event_bundles = {k: all_bundles[k] for k in ("main", "nograph", "random", "permuted", "market")}
    summary = event_summary_rows(event_bundles, library, external)
    _write(summary, "event_library_summary")
    detail = event_detail_rows(main_b, case["test"], library, external)
    _write(detail, "event_library_detail")
    print(f"[rev] event library done ({time.time() - t0:.1f}s)")

    # (5) 图结构对照与超参数网格 (表A7、表A8)
    gdf, min_corr = graph_comparison_rows(case["returns"].columns, train_np, test_np, labels, main_b, sector_map, idx_matrix)
    _write(gdf, "graph_comparison")
    grid = hyperparameter_grid_rows(train_np, test_np, labels)
    write_grid_tex(TABLES / "hyperparameter_grid.tex", grid)
    print(f"[rev] graph comparison + grid done ({time.time() - t0:.1f}s)")

    # (6) 三类分量的机制验证 (表7) 与事件峰值日的能量占比 (表6)
    components = daily_components(main_b.detector, case["returns"])
    proxies = mechanism_proxies(main_b.detector, case["returns"], sector_map)
    mv = mechanism_validation_rows(components, proxies, case["train"].index, case["test"].index)
    _write(mv, "mechanism_validation")
    em = event_mechanism_rows(main_b, components, case["test"], library)
    _write(em, "event_mechanism")

    # (7) 行业口径标签 (表4)
    label_sets = alternative_labels(case["train"], case["test"], case["csi_test"])
    alt_bundles = {k: all_bundles[k] for k in ("main", "nograph", "market", "garch", "mean_corr20", "turbulence")}
    alt, base = alt_label_rows(alt_bundles, label_sets)
    _write(alt, "alt_label_comparison")
    base.to_csv(RESULTS / "alt_label_base_rates.csv", index=False, encoding="utf-8-sig")

    # (8) 2024-02-05 案例 (6.3 节)、三类形态的示例交易日 (引言、6.3 节) 与可复现细节 (表A1)
    case_df = case_rows(case, main_b, components)
    _write(case_df, "case_20240205")
    _write(form_example_rows(case, main_b, components), "form_examples")
    repro = pd.DataFrame(reproducibility_rows(case, garch_params, min_corr))
    _write(repro, "repro_details")

    print(f"[rev] all done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
