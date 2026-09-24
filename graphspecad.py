"""Reference implementation for GraphSpecAD.

This module implements the core paper idea in a dependency-light way:

1. Build a channel correlation graph from normal calibration data.
2. Compute low/high graph Laplacian spectral bases.
3. Project multivariate time-series patches into graph-spectral coefficients.
4. Score anomalies with time residual, spectral coefficient residual, and
   graph-band energy drift.

The residual model is a closed-form ridge patch forecaster. It sits behind a
fixed interface, so other time-series forecasters can be substituted without
changing callers.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np


Array = np.ndarray


@dataclass(frozen=True)
class GraphSpecADConfig:
    """Configuration for the lightweight GraphSpecAD detector."""

    patch_size: int = 16
    top_k: int = 5
    n_low: Optional[int] = None
    n_high: Optional[int] = None
    ridge: float = 1e-2
    threshold_quantile: float = 0.995
    weights: Tuple[float, float, float] = (0.35, 0.45, 0.20)
    combine_mode: str = "weighted"  # "weighted" or "max"
    basis_method: str = "exact"  # "exact" or "identity"
    graph_mode: str = "correlation"  # "correlation", "signed", "random", or "permuted"
    fit_chunk_size: int = 8192
    predict_chunk_size: int = 16384
    random_state: int = 7
    eps: float = 1e-8


@dataclass(frozen=True)
class GraphSpecADResult:
    """Point-wise anomaly output."""

    score: Array
    labels: Array
    threshold: float
    components: Dict[str, Array]
    band_contribution: Dict[str, Array]
    valid_mask: Array


@dataclass(frozen=True)
class GraphSpectralBasis:
    """Channel graph and graph-spectral basis."""

    adjacency: Array
    laplacian: Array
    eigenvalues: Array
    basis: Array
    low_slice: slice
    high_slice: slice

    @property
    def low_basis(self) -> Array:
        return self.basis[:, self.low_slice]

    @property
    def high_basis(self) -> Array:
        return self.basis[:, self.high_slice]


def _as_2d_float_array(x: Array, name: str) -> Array:
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be a 2D array with shape (time, channels).")
    if arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(f"{name} must have non-empty time and channel dimensions.")
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} contains NaN or infinite values.")
    return arr


def build_correlation_graph(x: Array, top_k: int = 5, eps: float = 1e-8, signed: bool = False) -> Array:
    """Build a symmetric top-k channel correlation graph.

    Neighbours are selected by absolute correlation. With ``signed=False`` (default)
    edge weights are |rho|; with ``signed=True`` the sign of rho is kept so that the
    signed normalized Laplacian can be used.
    """

    x = _as_2d_float_array(x, "x")
    channels = x.shape[1]
    if channels == 1:
        return np.zeros((1, 1), dtype=np.float64)

    corr = np.corrcoef(x, rowvar=False)
    corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
    np.fill_diagonal(corr, 0.0)

    k = int(max(0, min(top_k, channels - 1)))
    adjacency = np.zeros((channels, channels), dtype=np.float64)
    if k == 0:
        return adjacency

    weights = np.abs(corr)
    for channel in range(channels):
        row = weights[channel]
        if np.max(row) <= eps:
            continue
        neighbors = np.argpartition(-row, kth=k - 1)[:k]
        adjacency[channel, neighbors] = row[neighbors]

    adjacency = np.maximum(adjacency, adjacency.T)
    if signed:
        adjacency = np.sign(0.5 * (corr + corr.T)) * adjacency
    np.fill_diagonal(adjacency, 0.0)
    return adjacency


def normalized_laplacian(adjacency: Array, eps: float = 1e-8) -> Array:
    """Compute the symmetric normalized graph Laplacian.

    Degrees use absolute weights so that signed graphs yield the positive
    semidefinite signed normalized Laplacian; for nonnegative graphs this is the
    usual normalized Laplacian.
    """

    adjacency = _as_2d_float_array(adjacency, "adjacency")
    if adjacency.shape[0] != adjacency.shape[1]:
        raise ValueError("adjacency must be square.")

    degree = np.abs(adjacency).sum(axis=1)
    inv_sqrt_degree = np.zeros_like(degree)
    connected = degree > eps
    inv_sqrt_degree[connected] = 1.0 / np.sqrt(degree[connected])

    laplacian = np.eye(adjacency.shape[0], dtype=np.float64)
    laplacian -= inv_sqrt_degree[:, None] * adjacency * inv_sqrt_degree[None, :]
    for idx, is_connected in enumerate(connected):
        if not is_connected:
            laplacian[idx, idx] = 0.0
    return 0.5 * (laplacian + laplacian.T)


def randomize_adjacency(adjacency: Array, random_state: int = 7) -> Array:
    """Random graph with the same edge count and empirical weight pool."""

    adjacency = _as_2d_float_array(adjacency, "adjacency")
    if adjacency.shape[0] != adjacency.shape[1]:
        raise ValueError("adjacency must be square.")
    channels = adjacency.shape[0]
    if channels <= 1:
        return np.zeros_like(adjacency)

    upper = np.triu_indices(channels, k=1)
    existing_weights = adjacency[upper]
    existing_weights = existing_weights[existing_weights > 0]
    n_edges = int(existing_weights.size)
    if n_edges == 0:
        return np.zeros_like(adjacency)

    rng = np.random.default_rng(random_state)
    all_edge_ids = np.arange(len(upper[0]))
    chosen = rng.choice(all_edge_ids, size=min(n_edges, len(all_edge_ids)), replace=False)
    weights = rng.choice(existing_weights, size=chosen.size, replace=existing_weights.size < chosen.size)

    randomized = np.zeros_like(adjacency)
    row = upper[0][chosen]
    col = upper[1][chosen]
    randomized[row, col] = weights
    randomized[col, row] = weights
    return randomized


def _default_band_sizes(channels: int, n_low: Optional[int], n_high: Optional[int]) -> Tuple[int, int]:
    if channels <= 0:
        raise ValueError("channels must be positive.")
    if channels == 1:
        return 1, 0

    default = max(1, min(8, channels // 4 if channels >= 4 else 1))
    low = default if n_low is None else int(n_low)
    high = default if n_high is None else int(n_high)
    low = max(1, min(low, channels))
    high = max(0, min(high, max(0, channels - low)))
    return low, high


def graph_spectral_basis(
    x_normalized: Array,
    *,
    top_k: int = 5,
    n_low: Optional[int] = None,
    n_high: Optional[int] = None,
    method: str = "exact",
    graph_mode: str = "correlation",
    random_state: int = 7,
    eps: float = 1e-8,
    adjacency: Optional[Array] = None,
) -> GraphSpectralBasis:
    """Fit the channel graph and return low/high graph-spectral bases.

    If ``adjacency`` is given it is used as a prior graph and ``graph_mode`` is
    ignored (e.g. a sector-membership or supply-chain graph supplied by the user).
    """

    x_normalized = _as_2d_float_array(x_normalized, "x_normalized")
    channels = x_normalized.shape[1]
    low_count, high_count = _default_band_sizes(channels, n_low, n_high)

    graph_mode = graph_mode.lower()
    if adjacency is not None:
        adjacency = _as_2d_float_array(adjacency, "adjacency")
        if adjacency.shape != (channels, channels):
            raise ValueError("adjacency must have shape (channels, channels).")
        if not np.allclose(adjacency, adjacency.T, atol=1e-10):
            raise ValueError("adjacency must be symmetric.")
        adjacency = adjacency.copy()
        np.fill_diagonal(adjacency, 0.0)
    elif graph_mode == "correlation":
        adjacency = build_correlation_graph(x_normalized, top_k=top_k, eps=eps)
    elif graph_mode == "signed":
        adjacency = build_correlation_graph(x_normalized, top_k=top_k, eps=eps, signed=True)
    elif graph_mode == "random":
        reference = build_correlation_graph(x_normalized, top_k=top_k, eps=eps)
        adjacency = randomize_adjacency(reference, random_state=random_state)
    elif graph_mode == "permuted":
        rng = np.random.default_rng(random_state)
        permuted = x_normalized[:, rng.permutation(channels)]
        adjacency = build_correlation_graph(permuted, top_k=top_k, eps=eps)
    else:
        raise ValueError("graph_mode must be one of: correlation, signed, random, permuted.")

    laplacian = normalized_laplacian(adjacency, eps=eps)
    method = method.lower()

    if method == "identity":
        full_basis = np.eye(channels, dtype=np.float64)
        eigenvalues = np.arange(channels, dtype=np.float64)
        low_idx = np.arange(low_count)
        high_start = max(low_count, channels - high_count)
        high_idx = np.arange(high_start, channels)
        selected_idx = np.concatenate([low_idx, high_idx])
        basis = full_basis[:, selected_idx]
        low_slice = slice(0, len(low_idx))
        high_slice = slice(len(selected_idx) - len(high_idx), len(selected_idx))
        return GraphSpectralBasis(adjacency, laplacian, eigenvalues[selected_idx], basis, low_slice, high_slice)

    if method == "exact":
        eigenvalues, eigenvectors = np.linalg.eigh(laplacian)
        order = np.argsort(eigenvalues)
        eigenvalues = eigenvalues[order]
        eigenvectors = eigenvectors[:, order]
        low_idx = np.arange(low_count)
        high_start = max(low_count, channels - high_count)
        high_idx = np.arange(high_start, channels)
        selected_idx = np.concatenate([low_idx, high_idx])
        basis = eigenvectors[:, selected_idx]
        selected_values = eigenvalues[selected_idx]
        low_slice = slice(0, len(low_idx))
        high_slice = slice(len(selected_idx) - len(high_idx), len(selected_idx))
        return GraphSpectralBasis(adjacency, laplacian, selected_values, basis, low_slice, high_slice)

    raise ValueError("basis_method must be one of: exact, identity.")


def _lagged_features_chunk(values: Array, patch_size: int, start: int, stop: int) -> Array:
    rows = max(0, stop - start)
    features = np.empty((rows, patch_size * values.shape[1]), dtype=np.float64)
    for offset, row in enumerate(range(start, stop)):
        features[offset] = values[row : row + patch_size].reshape(-1)
    return features


def _ridge_fit_lagged(values: Array, patch_size: int, ridge: float, chunk_size: int) -> Array:
    rows = values.shape[0] - patch_size
    if rows <= 0:
        raise ValueError("time dimension must be larger than patch_size.")

    feature_dim = patch_size * values.shape[1]
    target_dim = values.shape[1]
    gram = np.zeros((feature_dim + 1, feature_dim + 1), dtype=np.float64)
    rhs = np.zeros((feature_dim + 1, target_dim), dtype=np.float64)

    chunk_size = max(1, int(chunk_size))
    for start in range(0, rows, chunk_size):
        stop = min(rows, start + chunk_size)
        features = _lagged_features_chunk(values, patch_size, start, stop)
        targets = values[start + patch_size : stop + patch_size]
        bias = np.ones((features.shape[0], 1), dtype=np.float64)
        design = np.concatenate([features, bias], axis=1)
        gram += design.T @ design
        rhs += design.T @ targets

    penalty = float(max(0.0, ridge)) * np.eye(gram.shape[0], dtype=np.float64)
    penalty[-1, -1] = 0.0
    try:
        return np.linalg.solve(gram + penalty, rhs)
    except np.linalg.LinAlgError:
        return np.linalg.pinv(gram + penalty) @ rhs


def _ridge_predict(features: Array, weights: Array) -> Array:
    bias = np.ones((features.shape[0], 1), dtype=np.float64)
    design = np.concatenate([features, bias], axis=1)
    return design @ weights


def _lagged_residual(values: Array, weights: Array, patch_size: int, chunk_size: int) -> Array:
    rows = values.shape[0] - patch_size
    residual = np.empty(rows, dtype=np.float64)
    chunk_size = max(1, int(chunk_size))
    for start in range(0, rows, chunk_size):
        stop = min(rows, start + chunk_size)
        features = _lagged_features_chunk(values, patch_size, start, stop)
        pred = _ridge_predict(features, weights)
        target = values[start + patch_size : stop + patch_size]
        residual[start:stop] = np.sqrt(np.mean((target - pred) ** 2, axis=1))
    return residual


def _robust_center_scale(values: Array, eps: float) -> Tuple[float, float]:
    center = float(np.median(values))
    mad = float(np.median(np.abs(values - center)))
    scale = max(1.4826 * mad, eps)
    return center, scale


def _rolling_energy(values: Array, patch_size: int) -> Array:
    rows = values.shape[0] - patch_size
    if values.shape[1] == 0:
        return np.zeros(rows, dtype=np.float64)
    point_energy = np.sum(values * values, axis=1)
    cumsum = np.concatenate([[0.0], np.cumsum(point_energy)])
    window = patch_size + 1
    return (cumsum[window:] - cumsum[:-window]) / (window * values.shape[1])


def _rolling_mean(values: Array, patch_size: int) -> Array:
    window = patch_size + 1
    cumsum = np.concatenate([[0.0], np.cumsum(values)])
    return (cumsum[window:] - cumsum[:-window]) / window


class GraphSpecAD:
    """Graph-spectral anomaly detector, calibrated on normal data only."""

    def __init__(self, config: Optional[GraphSpecADConfig] = None):
        self.config = config or GraphSpecADConfig()
        self._validate_config()
        self.mean_: Optional[Array] = None
        self.scale_: Optional[Array] = None
        self.basis_: Optional[GraphSpectralBasis] = None
        self.time_weights_: Optional[Array] = None
        self.spectral_weights_: Optional[Array] = None
        self.component_center_scale_: Dict[str, Tuple[float, float]] = {}
        self.band_center_scale_: Dict[str, Tuple[float, float]] = {}
        self.threshold_: Optional[float] = None

    def _validate_config(self) -> None:
        if self.config.patch_size <= 0:
            raise ValueError("patch_size must be positive.")
        if self.config.top_k < 0:
            raise ValueError("top_k must be nonnegative.")
        if not 0.0 <= self.config.threshold_quantile <= 1.0:
            raise ValueError("threshold_quantile must be between 0 and 1.")
        if self.config.fit_chunk_size <= 0 or self.config.predict_chunk_size <= 0:
            raise ValueError("fit_chunk_size and predict_chunk_size must be positive.")

    def fit(self, x_train_normal: Array, adjacency: Optional[Array] = None) -> "GraphSpecAD":
        """Fit graph, spectral basis, calibration statistics, and threshold.

        ``adjacency`` optionally injects a prior channel graph instead of the
        correlation graph implied by ``config.graph_mode``.
        """

        x = _as_2d_float_array(x_train_normal, "x_train_normal")
        if x.shape[0] <= self.config.patch_size:
            raise ValueError("x_train_normal must be longer than patch_size.")

        self.mean_ = x.mean(axis=0)
        self.scale_ = x.std(axis=0)
        self.scale_[self.scale_ < self.config.eps] = 1.0
        x_norm = self._standardize(x)

        self.basis_ = graph_spectral_basis(
            x_norm,
            top_k=self.config.top_k,
            n_low=self.config.n_low,
            n_high=self.config.n_high,
            method=self.config.basis_method,
            graph_mode=self.config.graph_mode,
            random_state=self.config.random_state,
            eps=self.config.eps,
            adjacency=adjacency,
        )

        self.time_weights_ = _ridge_fit_lagged(
            x_norm,
            self.config.patch_size,
            self.config.ridge,
            self.config.fit_chunk_size,
        )

        z = self._project(x_norm)
        self.spectral_weights_ = _ridge_fit_lagged(
            z,
            self.config.patch_size,
            self.config.ridge,
            self.config.fit_chunk_size,
        )

        raw = self._raw_components(x_norm)
        self.component_center_scale_ = {
            name: _robust_center_scale(values, self.config.eps)
            for name, values in raw["components"].items()
        }
        self.band_center_scale_ = {
            name: _robust_center_scale(values, self.config.eps)
            for name, values in raw["band_energy"].items()
        }

        train_score = self._combine_components(raw["components"], raw["band_energy"])
        self.threshold_ = float(np.quantile(train_score, self.config.threshold_quantile))
        return self

    def score_samples(self, x_context: Array) -> GraphSpecADResult:
        """Return point-wise anomaly scores and interpretable components."""

        self._check_is_fitted()
        x = _as_2d_float_array(x_context, "x_context")
        if x.shape[1] != self.mean_.shape[0]:
            raise ValueError("x_context must have the same number of channels as the fit data.")
        if x.shape[0] <= self.config.patch_size:
            raise ValueError("x_context must be longer than patch_size.")

        x_norm = self._standardize(x)
        raw = self._raw_components(x_norm)
        valid_score = self._combine_components(raw["components"], raw["band_energy"])

        length = x.shape[0]
        valid_mask = np.zeros(length, dtype=bool)
        valid_mask[self.config.patch_size :] = True

        score = np.zeros(length, dtype=np.float64)
        score[valid_mask] = valid_score
        labels = score > float(self.threshold_)

        normalized_components = {
            name: self._normalize_component(name, values)
            for name, values in raw["components"].items()
        }
        normalized_bands = {
            name: self._normalize_band(name, values)
            for name, values in raw["band_energy"].items()
        }

        components = {
            name: self._expand_valid_values(values, length)
            for name, values in normalized_components.items()
        }
        band_contribution = {
            name: self._expand_valid_values(values, length)
            for name, values in normalized_bands.items()
        }

        return GraphSpecADResult(
            score=score,
            labels=labels,
            threshold=float(self.threshold_),
            components=components,
            band_contribution=band_contribution,
            valid_mask=valid_mask,
        )

    def _check_is_fitted(self) -> None:
        if (
            self.mean_ is None
            or self.scale_ is None
            or self.basis_ is None
            or self.time_weights_ is None
            or self.spectral_weights_ is None
            or self.threshold_ is None
        ):
            raise RuntimeError("GraphSpecAD must be fitted before scoring.")

    def _standardize(self, x: Array) -> Array:
        return (x - self.mean_) / self.scale_

    def _project(self, x_norm: Array) -> Array:
        return x_norm @ self.basis_.basis

    def _raw_components(self, x_norm: Array) -> Dict[str, Dict[str, Array]]:
        patch_size = self.config.patch_size
        time_residual = _lagged_residual(
            x_norm,
            self.time_weights_,
            patch_size,
            self.config.predict_chunk_size,
        )

        z = self._project(x_norm)
        spectral_residual = _lagged_residual(
            z,
            self.spectral_weights_,
            patch_size,
            self.config.predict_chunk_size,
        )

        low_coeff = x_norm @ self.basis_.low_basis
        high_coeff = x_norm @ self.basis_.high_basis
        low_energy = _rolling_energy(low_coeff, patch_size)
        high_energy = _rolling_energy(high_coeff, patch_size)
        graph_tv = np.einsum("tc,cd,td->t", x_norm, self.basis_.laplacian, x_norm)
        graph_tv = _rolling_mean(graph_tv, patch_size)

        return {
            "components": {
                "time_residual": time_residual,
                "spectral_residual": spectral_residual,
            },
            "band_energy": {
                "low_band": low_energy,
                "high_band": high_energy,
                "graph_tv": graph_tv,
            },
        }

    def _combine_components(self, components: Dict[str, Array], band_energy: Dict[str, Array]) -> Array:
        time = self._normalize_component("time_residual", components["time_residual"])
        spectral = self._normalize_component("spectral_residual", components["spectral_residual"])

        low = self._normalize_band("low_band", band_energy["low_band"])
        high = self._normalize_band("high_band", band_energy["high_band"])
        graph_tv = self._normalize_band("graph_tv", band_energy["graph_tv"])
        band = np.maximum.reduce([low, high, graph_tv])

        combine_mode = self.config.combine_mode.lower()
        if combine_mode == "max":
            return np.maximum.reduce([time, spectral, band])
        if combine_mode != "weighted":
            raise ValueError("combine_mode must be either 'weighted' or 'max'.")

        weights = np.asarray(self.config.weights, dtype=np.float64)
        if weights.shape != (3,) or np.any(weights < 0) or np.sum(weights) <= self.config.eps:
            raise ValueError("weights must be a nonnegative length-3 tuple with positive sum.")
        weights = weights / np.sum(weights)
        return weights[0] * time + weights[1] * spectral + weights[2] * band

    def _normalize_component(self, name: str, values: Array) -> Array:
        center, scale = self.component_center_scale_[name]
        return np.maximum(0.0, (values - center) / scale)

    def _normalize_band(self, name: str, values: Array) -> Array:
        # Two-sided robust deviation from the calibration median: both unusually
        # high and unusually low band energy / graph total variation contribute
        # to the score. Risk days in practice show elevated energy, so the paper
        # describes this as deviation from the calibration norm rather than a
        # strictly one-sided rise.
        center, scale = self.band_center_scale_[name]
        return np.abs(values - center) / scale

    def _expand_valid_values(self, values: Array, length: int) -> Array:
        expanded = np.zeros(length, dtype=np.float64)
        expanded[self.config.patch_size :] = values
        return expanded
