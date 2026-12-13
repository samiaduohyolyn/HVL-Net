"""Shared hydrothermal-process targets for priors, losses, and clean metrics.

The NumPy and Torch implementations intentionally use the same dimensionless
hydrothermal states and component weights.  NumPy is used by the full-map weak
prior builder; Torch is used by training losses and held-out clean metrics.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

try:
    from scipy import ndimage
except ModuleNotFoundError:  # pragma: no cover
    ndimage = None


CLIMATE_FEATURE_ORDER = ("ppt", "tmax", "tmin", "vpd", "soil", "pet")
CLIMATE_FEATURE_INDEX = {name: index for index, name in enumerate(CLIMATE_FEATURE_ORDER)}
HYDROTHERMAL_COMPONENT_WEIGHTS = {
    "water_stress_gradient": 0.35,
    "water_balance_gradient": 0.25,
    "thermal_gradient": 0.15,
    "water_stress_heterogeneity": 0.15,
    "thermal_heterogeneity": 0.10,
}


def _geometric_mean_reliability_np(*components: np.ndarray) -> np.ndarray:
    """Combine independent [0, 1] supports without product-scale collapse."""
    if not components:
        raise ValueError("At least one reliability component is required.")
    clipped = [
        np.clip(np.nan_to_num(component, nan=0.0), 0.0, 1.0).astype("float32")
        for component in components
    ]
    product = np.ones_like(clipped[0], dtype="float32")
    for component in clipped:
        if component.shape != product.shape:
            raise ValueError("Reliability components must share one shape.")
        product *= component
    return np.power(product, 1.0 / float(len(clipped))).astype("float32")


def _geometric_mean_reliability_torch(*components: Tensor) -> Tensor:
    """Torch counterpart of :func:`_geometric_mean_reliability_np`."""
    if not components:
        raise ValueError("At least one reliability component is required.")
    product = torch.ones_like(components[0], dtype=torch.float32)
    for component in components:
        if tuple(component.shape) != tuple(product.shape):
            raise ValueError("Reliability components must share one shape.")
        product = product * torch.nan_to_num(component.float(), nan=0.0).clamp(0.0, 1.0)
    return product.clamp_min(0.0).pow(1.0 / float(len(components)))


def robust_normalize_np(
    values: np.ndarray,
    valid_mask: np.ndarray | None = None,
    lower_percentile: float = 2.0,
    upper_percentile: float = 98.0,
    eps: float = 1.0e-6,
) -> np.ndarray:
    """Robustly normalize finite values to [0, 1] inside ``valid_mask``."""
    array = np.asarray(values, dtype="float32")
    valid = np.isfinite(array)
    if valid_mask is not None:
        valid &= np.asarray(valid_mask, dtype=bool)
    output = np.zeros_like(array, dtype="float32")
    if not np.any(valid):
        return output
    sample = array[valid]
    low, high = np.percentile(sample, (float(lower_percentile), float(upper_percentile)))
    if not np.isfinite(low) or not np.isfinite(high) or float(high - low) < float(eps):
        return output
    output[valid] = np.clip((array[valid] - float(low)) / float(high - low), 0.0, 1.0)
    return output


def _robust_normalize_torch(
    values: Tensor,
    lower_quantile: float = 0.02,
    upper_quantile: float = 0.98,
    eps: float = 1.0e-6,
) -> Tensor:
    """Robustly normalize [B,1,H,W] maps independently per sample."""
    finite = torch.nan_to_num(values.float(), nan=0.0, posinf=1.0e4, neginf=-1.0e4)
    flat = finite.flatten(start_dim=1)
    low = torch.quantile(flat, float(lower_quantile), dim=1).view(-1, 1, 1, 1)
    high = torch.quantile(flat, float(upper_quantile), dim=1).view(-1, 1, 1, 1)
    scale = high - low
    normalized = ((finite - low) / scale.clamp_min(float(eps))).clamp(0.0, 1.0)
    return torch.where(scale > float(eps), normalized, torch.zeros_like(normalized))


def standardized_climate_np(
    climate: np.ndarray,
    variable_stats: Mapping[str, Mapping[str, float]],
) -> np.ndarray:
    """Standardize raw [T,6,H,W] climate values with training-period stats."""
    array = np.asarray(climate, dtype="float32")
    if array.ndim != 4 or array.shape[1] != len(CLIMATE_FEATURE_ORDER):
        raise ValueError(f"Expected climate [T,6,H,W], got {array.shape}.")
    output = np.full_like(array, np.nan, dtype="float32")
    for index, variable in enumerate(CLIMATE_FEATURE_ORDER):
        mean = float(variable_stats[variable]["mean"])
        std = max(float(variable_stats[variable]["std"]), 1.0e-6)
        output[:, index] = (array[:, index] - mean) / std
    return output


def hydrothermal_states_np(
    climate: np.ndarray,
    variable_stats: Mapping[str, Mapping[str, float]],
) -> dict[str, np.ndarray]:
    """Return dimensionless monthly hydrothermal state tensors."""
    z = standardized_climate_np(climate, variable_stats)
    ppt = z[:, CLIMATE_FEATURE_INDEX["ppt"]]
    tmax = z[:, CLIMATE_FEATURE_INDEX["tmax"]]
    tmin = z[:, CLIMATE_FEATURE_INDEX["tmin"]]
    vpd = z[:, CLIMATE_FEATURE_INDEX["vpd"]]
    soil = z[:, CLIMATE_FEATURE_INDEX["soil"]]
    pet = z[:, CLIMATE_FEATURE_INDEX["pet"]]
    water_supply = 0.55 * ppt + 0.45 * soil
    atmospheric_demand = 0.55 * pet + 0.45 * vpd
    return {
        "water_stress": (atmospheric_demand - water_supply).astype("float32"),
        "water_balance": (0.5 * (ppt + soil) - 0.5 * (pet + vpd)).astype("float32"),
        "thermal_state": (0.5 * (tmax + tmin)).astype("float32"),
    }


def _fill_nearest_np(values: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    """Nearest-fill invalid cells solely to avoid artificial Sobel edges."""
    array = np.asarray(values, dtype="float32")
    valid = np.asarray(valid_mask, dtype=bool) & np.isfinite(array)
    if np.all(valid):
        return array
    if not np.any(valid):
        return np.zeros_like(array, dtype="float32")
    if ndimage is None:  # pragma: no cover
        fill_value = float(np.nanmedian(array[valid]))
        return np.where(valid, array, fill_value).astype("float32")
    nearest = ndimage.distance_transform_edt(~valid, return_distances=False, return_indices=True)
    return array[tuple(nearest)].astype("float32")


def _sobel_magnitude_np(values: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    filled = _fill_nearest_np(values, valid_mask)
    if ndimage is not None:
        gx = ndimage.sobel(filled, axis=1, mode="nearest") / 8.0
        gy = ndimage.sobel(filled, axis=0, mode="nearest") / 8.0
    else:  # pragma: no cover
        gy, gx = np.gradient(filled)
    output = np.sqrt(gx * gx + gy * gy).astype("float32")
    output[~np.asarray(valid_mask, dtype=bool)] = 0.0
    return output


def _local_std_np(values: np.ndarray, valid_mask: np.ndarray, kernel_size: int) -> np.ndarray:
    filled = _fill_nearest_np(values, valid_mask)
    if ndimage is None:  # pragma: no cover
        return np.zeros_like(filled, dtype="float32")
    mean = ndimage.uniform_filter(filled, size=int(kernel_size), mode="nearest")
    mean_sq = ndimage.uniform_filter(filled * filled, size=int(kernel_size), mode="nearest")
    output = np.sqrt(np.maximum(mean_sq - mean * mean, 0.0)).astype("float32")
    output[~np.asarray(valid_mask, dtype=bool)] = 0.0
    return output


def hydrothermal_transition_target_np(
    climate: np.ndarray,
    variable_stats: Mapping[str, Mapping[str, float]],
    valid_mask: np.ndarray,
    local_kernel_size: int = 5,
    lower_percentile: float = 2.0,
    upper_percentile: float = 98.0,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Build the canonical full-map hydrothermal transition target."""
    states = hydrothermal_states_np(climate, variable_stats)
    valid = np.asarray(valid_mask, dtype=bool)
    state_means: dict[str, np.ndarray] = {}
    for name, values in states.items():
        finite = np.isfinite(values)
        counts = finite.sum(axis=0)
        sums = np.where(finite, values, 0.0).sum(axis=0)
        state_means[name] = np.divide(
            sums,
            np.maximum(counts, 1),
            out=np.full(values.shape[-2:], np.nan, dtype="float32"),
            where=counts > 0,
        ).astype("float32")
    components = {
        "water_stress_gradient": _sobel_magnitude_np(state_means["water_stress"], valid),
        "water_balance_gradient": _sobel_magnitude_np(state_means["water_balance"], valid),
        "thermal_gradient": _sobel_magnitude_np(state_means["thermal_state"], valid),
        "water_stress_heterogeneity": _local_std_np(
            state_means["water_stress"], valid, int(local_kernel_size)
        ),
        "thermal_heterogeneity": _local_std_np(
            state_means["thermal_state"], valid, int(local_kernel_size)
        ),
    }
    normalized = {
        name: robust_normalize_np(
            component,
            valid,
            lower_percentile=lower_percentile,
            upper_percentile=upper_percentile,
        )
        for name, component in components.items()
    }
    target = sum(HYDROTHERMAL_COMPONENT_WEIGHTS[name] * normalized[name] for name in normalized)
    target = robust_normalize_np(
        target,
        valid,
        lower_percentile=lower_percentile,
        upper_percentile=upper_percentile,
    )
    return target.astype("float32"), normalized


def _spatial_gradient_torch(values: Tensor, eps: float) -> Tensor:
    sobel_x = values.new_tensor(
        [[[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]]
    ).unsqueeze(0) / 8.0
    sobel_y = values.new_tensor(
        [[[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]]]
    ).unsqueeze(0) / 8.0
    pad_mode = "reflect" if values.shape[-2] > 1 and values.shape[-1] > 1 else "replicate"
    padded = F.pad(values, (1, 1, 1, 1), mode=pad_mode)
    gx = F.conv2d(padded, sobel_x)
    gy = F.conv2d(padded, sobel_y)
    return torch.sqrt(gx.square() + gy.square() + float(eps))


def _local_std_torch(values: Tensor, kernel_size: int, eps: float) -> Tensor:
    pad = int(kernel_size) // 2
    pad_mode = "reflect" if values.shape[-2] > pad and values.shape[-1] > pad else "replicate"
    padded = F.pad(values, (pad, pad, pad, pad), mode=pad_mode)
    squared = F.pad(values.square(), (pad, pad, pad, pad), mode=pad_mode)
    mean = F.avg_pool2d(padded, int(kernel_size), stride=1)
    mean_sq = F.avg_pool2d(squared, int(kernel_size), stride=1)
    return torch.sqrt((mean_sq - mean.square()).clamp_min(0.0) + float(eps))


def hydrothermal_transition_target_torch(
    standardized_climate: Tensor,
    broad_gradient_weight: float = 0.5,
    heterogeneity_weight: float = 1.0,
    local_kernel_size: int = 5,
    eps: float = 1.0e-6,
    normalize: bool = True,
) -> Tensor:
    """Build the canonical target from standardized [B,T,6,H,W] climate."""
    climate = torch.nan_to_num(standardized_climate.float(), nan=0.0, posinf=0.0, neginf=0.0)
    if climate.dim() != 5 or climate.shape[2] != len(CLIMATE_FEATURE_ORDER):
        raise ValueError(f"Expected standardized climate [B,T,6,H,W], got {tuple(climate.shape)}.")
    mean = climate.mean(dim=1)
    ppt = mean[:, CLIMATE_FEATURE_INDEX["ppt"] : CLIMATE_FEATURE_INDEX["ppt"] + 1]
    tmax = mean[:, CLIMATE_FEATURE_INDEX["tmax"] : CLIMATE_FEATURE_INDEX["tmax"] + 1]
    tmin = mean[:, CLIMATE_FEATURE_INDEX["tmin"] : CLIMATE_FEATURE_INDEX["tmin"] + 1]
    vpd = mean[:, CLIMATE_FEATURE_INDEX["vpd"] : CLIMATE_FEATURE_INDEX["vpd"] + 1]
    soil = mean[:, CLIMATE_FEATURE_INDEX["soil"] : CLIMATE_FEATURE_INDEX["soil"] + 1]
    pet = mean[:, CLIMATE_FEATURE_INDEX["pet"] : CLIMATE_FEATURE_INDEX["pet"] + 1]
    water_stress = (0.55 * pet + 0.45 * vpd) - (0.55 * ppt + 0.45 * soil)
    water_balance = 0.5 * (ppt + soil) - 0.5 * (pet + vpd)
    thermal_state = 0.5 * (tmax + tmin)
    raw_components = {
        "water_stress_gradient": _spatial_gradient_torch(water_stress, eps),
        "water_balance_gradient": _spatial_gradient_torch(water_balance, eps),
        "thermal_gradient": _spatial_gradient_torch(thermal_state, eps),
        "water_stress_heterogeneity": _local_std_torch(
            water_stress, int(local_kernel_size), eps
        ),
        "thermal_heterogeneity": _local_std_torch(
            thermal_state, int(local_kernel_size), eps
        ),
    }
    components = (
        {name: _robust_normalize_torch(value) for name, value in raw_components.items()}
        if bool(normalize)
        else raw_components
    )
    gradient_scale = max(float(broad_gradient_weight), 0.0) / 0.5
    heterogeneity_scale = max(float(heterogeneity_weight), 0.0)
    target = (
        gradient_scale
        * (
            HYDROTHERMAL_COMPONENT_WEIGHTS["water_stress_gradient"]
            * components["water_stress_gradient"]
            + HYDROTHERMAL_COMPONENT_WEIGHTS["water_balance_gradient"]
            * components["water_balance_gradient"]
            + HYDROTHERMAL_COMPONENT_WEIGHTS["thermal_gradient"]
            * components["thermal_gradient"]
        )
        + heterogeneity_scale
        * (
            HYDROTHERMAL_COMPONENT_WEIGHTS["water_stress_heterogeneity"]
            * components["water_stress_heterogeneity"]
            + HYDROTHERMAL_COMPONENT_WEIGHTS["thermal_heterogeneity"]
            * components["thermal_heterogeneity"]
        )
    )
    return _robust_normalize_torch(target, eps=eps) if bool(normalize) else target


def _temporal_response_stats_torch(left: Tensor, right: Tensor, eps: float) -> tuple[Tensor, Tensor]:
    left_centered = left - left.mean(dim=1, keepdim=True)
    right_centered = right - right.mean(dim=1, keepdim=True)
    numerator = (left_centered * right_centered).sum(dim=1)
    predictor_variance = right_centered.square().sum(dim=1)
    denominator = torch.sqrt(
        left_centered.square().sum(dim=1) * right_centered.square().sum(dim=1)
    )
    correlation = torch.where(
        denominator > float(eps),
        numerator / denominator.clamp_min(float(eps)),
        torch.zeros_like(numerator),
    ).clamp(-1.0, 1.0)
    slope = torch.where(
        predictor_variance > float(eps),
        numerator / predictor_variance.clamp_min(float(eps)),
        torch.zeros_like(numerator),
    )
    return slope, correlation


def lagged_response_transition_torch(
    vegetation: Tensor,
    aligned_standardized_climate: Tensor,
    lags: Sequence[int] = (0, 1, 2, 3),
    local_kernel_size: int = 5,
    eps: float = 1.0e-6,
    normalize: bool = True,
) -> Tensor:
    """Build a held-out lagged response-transition target.

    Validation/test years contain only 12 months, so first differences remove
    most shared seasonal level before lagged correlations are estimated.  No
    training-period weak label or model embedding enters this clean target.
    """
    if vegetation.dim() != 5 or vegetation.shape[2] < 2:
        raise ValueError(f"Expected vegetation [B,T,>=2,H,W], got {tuple(vegetation.shape)}.")
    climate = aligned_standardized_climate
    if climate.dim() != 5 or climate.shape[2] != len(CLIMATE_FEATURE_ORDER):
        raise ValueError(f"Expected aligned climate [B,T,6,H,W], got {tuple(climate.shape)}.")
    if tuple(climate.shape[-2:]) != tuple(vegetation.shape[-2:]):
        raise ValueError("Lagged response target requires climate aligned to the vegetation grid.")
    time_steps = min(int(vegetation.shape[1]), int(climate.shape[1]))
    if time_steps < max(int(lag) for lag in lags) + 4:
        raise ValueError(f"Need more monthly steps for lags {tuple(lags)}, got {time_steps}.")
    ndvi = torch.nan_to_num(vegetation[:, :time_steps, 0].float(), nan=0.0)
    evi = torch.nan_to_num(vegetation[:, :time_steps, 1].float(), nan=0.0)
    climate = torch.nan_to_num(climate[:, :time_steps].float(), nan=0.0)
    ppt = climate[:, :, CLIMATE_FEATURE_INDEX["ppt"]]
    vpd = climate[:, :, CLIMATE_FEATURE_INDEX["vpd"]]
    soil = climate[:, :, CLIMATE_FEATURE_INDEX["soil"]]
    pet = climate[:, :, CLIMATE_FEATURE_INDEX["pet"]]
    water_stress = (0.55 * pet + 0.45 * vpd) - (0.55 * ppt + 0.45 * soil)
    ndvi_change = ndvi[:, 1:] - ndvi[:, :-1]
    evi_change = evi[:, 1:] - evi[:, :-1]
    stress_change = water_stress[:, 1:] - water_stress[:, :-1]
    sensitivities: list[Tensor] = []
    scores: list[Tensor] = []
    for lag_value in lags:
        lag = int(lag_value)
        vegetation_slice = slice(lag, None)
        climate_slice = slice(None, -lag or None)
        ndvi_slope, ndvi_corr = _temporal_response_stats_torch(
            ndvi_change[:, vegetation_slice], stress_change[:, climate_slice], eps
        )
        evi_slope, evi_corr = _temporal_response_stats_torch(
            evi_change[:, vegetation_slice], stress_change[:, climate_slice], eps
        )
        sensitivity = 0.5 * (ndvi_slope + evi_slope)
        slope_agreement = (
            1.0
            - (ndvi_slope - evi_slope).abs()
            / (ndvi_slope.abs() + evi_slope.abs()).clamp_min(float(eps))
        ).clamp(0.0, 1.0)
        correlation_support = 0.5 * (ndvi_corr.abs() + evi_corr.abs())
        reliability = _geometric_mean_reliability_torch(
            slope_agreement,
            correlation_support,
        )
        sensitivities.append(sensitivity)
        scores.append(sensitivity.abs() * reliability)
    score_stack = torch.stack(scores, dim=1)
    best = score_stack.argmax(dim=1, keepdim=True)
    sensitivity_stack = torch.stack(sensitivities, dim=1)
    selected_sensitivity = torch.gather(sensitivity_stack, 1, best).squeeze(1).unsqueeze(1)
    raw_gradient = _spatial_gradient_torch(selected_sensitivity, eps)
    raw_heterogeneity = _local_std_torch(
        selected_sensitivity, int(local_kernel_size), eps
    )
    gradient = _robust_normalize_torch(raw_gradient) if bool(normalize) else raw_gradient
    heterogeneity = (
        _robust_normalize_torch(raw_heterogeneity)
        if bool(normalize)
        else raw_heterogeneity
    )
    # Reliability selects the most defensible lag but does not attenuate the
    # transition amplitude. The clean target represents process change;
    # confidence must be handled separately from the target value.
    target = 0.70 * gradient + 0.30 * heterogeneity
    return _robust_normalize_torch(target, eps=eps) if bool(normalize) else target


def deseasonalize_monthly_np(values: np.ndarray, periods: Sequence[str]) -> np.ndarray:
    """Remove the training-period monthly climatology from [T,H,W] values."""
    array = np.asarray(values, dtype="float32").copy()
    if array.ndim != 3 or array.shape[0] != len(periods):
        raise ValueError(f"Expected values [T,H,W] matching {len(periods)} periods, got {array.shape}.")
    months = np.asarray([int(str(period).replace("-", "_").split("_")[1]) for period in periods])
    for month in range(1, 13):
        indices = np.flatnonzero(months == month)
        if indices.size:
            monthly = array[indices]
            finite = np.isfinite(monthly)
            counts = finite.sum(axis=0)
            climatology = np.divide(
                np.where(finite, monthly, 0.0).sum(axis=0),
                np.maximum(counts, 1),
                out=np.full(array.shape[-2:], np.nan, dtype="float32"),
                where=counts > 0,
            )
            array[indices] -= climatology
    return array


def _response_stats_np(
    left: np.ndarray,
    right: np.ndarray,
    min_samples: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    valid = np.isfinite(left) & np.isfinite(right)
    count = valid.sum(axis=0)
    x = np.where(valid, left, 0.0)
    y = np.where(valid, right, 0.0)
    denom_count = np.maximum(count, 1)
    x_mean = x.sum(axis=0) / denom_count
    y_mean = y.sum(axis=0) / denom_count
    xc = np.where(valid, left - x_mean, 0.0)
    yc = np.where(valid, right - y_mean, 0.0)
    numerator = (xc * yc).sum(axis=0)
    predictor_variance = (yc * yc).sum(axis=0)
    denominator = np.sqrt((xc * xc).sum(axis=0) * (yc * yc).sum(axis=0))
    corr = np.divide(
        numerator,
        np.maximum(denominator, 1.0e-6),
        out=np.zeros_like(numerator, dtype="float32"),
        where=(count >= int(min_samples)) & (denominator > 1.0e-6),
    )
    slope = np.divide(
        numerator,
        np.maximum(predictor_variance, 1.0e-6),
        out=np.zeros_like(numerator, dtype="float32"),
        where=(count >= int(min_samples)) & (predictor_variance > 1.0e-6),
    )
    return (
        slope.astype("float32"),
        np.clip(corr, -1.0, 1.0).astype("float32"),
        count.astype("float32"),
    )


def lagged_response_transition_np(
    ndvi: np.ndarray,
    evi: np.ndarray,
    water_stress: np.ndarray,
    periods: Sequence[str],
    valid_mask: np.ndarray,
    lags: Sequence[int] = (0, 1, 2, 3),
    min_samples: int = 24,
    sensitivity_gradient_weight: float = 0.70,
    sensitivity_heterogeneity_weight: float = 0.30,
    lag_gradient_weight: float = 0.0,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Estimate reliable lagged vegetation response-regime transitions."""
    component_weights = np.asarray(
        (
            sensitivity_gradient_weight,
            sensitivity_heterogeneity_weight,
            lag_gradient_weight,
        ),
        dtype="float32",
    )
    if np.any(component_weights < 0.0) or float(component_weights.sum()) <= 0.0:
        raise ValueError(
            "Lagged-response transition weights must be non-negative and contain positive mass."
        )
    component_weights = component_weights / float(component_weights.sum())
    ndvi_anomaly = deseasonalize_monthly_np(ndvi, periods)
    evi_anomaly = deseasonalize_monthly_np(evi, periods)
    stress_anomaly = deseasonalize_monthly_np(water_stress, periods)
    years = np.asarray([int(str(period).replace("-", "_").split("_")[0]) for period in periods])
    lag_values = [int(lag) for lag in lags]
    lag_scores: list[np.ndarray] = []
    lag_sensitivity: list[np.ndarray] = []
    lag_reliability: list[np.ndarray] = []
    lag_observation_support: list[np.ndarray] = []
    lag_index_agreement: list[np.ndarray] = []
    lag_correlation_support: list[np.ndarray] = []
    lag_sign_stability: list[np.ndarray] = []
    for lag in lag_values:
        if lag >= len(periods):
            raise ValueError(f"Lag {lag} exceeds {len(periods)} monthly periods.")
        veg_slice = slice(lag, None)
        climate_slice = slice(None, -lag or None)
        ndvi_slope, ndvi_corr, count = _response_stats_np(
            ndvi_anomaly[veg_slice], stress_anomaly[climate_slice], min_samples
        )
        evi_slope, evi_corr, _ = _response_stats_np(
            evi_anomaly[veg_slice], stress_anomaly[climate_slice], min_samples
        )
        sensitivity = 0.5 * (ndvi_slope + evi_slope)
        index_agreement = np.clip(
            1.0
            - np.abs(ndvi_slope - evi_slope)
            / np.maximum(np.abs(ndvi_slope) + np.abs(evi_slope), 1.0e-6),
            0.0,
            1.0,
        )
        correlation_support = 0.5 * (np.abs(ndvi_corr) + np.abs(evi_corr))
        yearly_signs: list[np.ndarray] = []
        aligned_years = years[lag:]
        for year in sorted(set(int(value) for value in aligned_years)):
            year_mask = aligned_years == year
            if int(year_mask.sum()) < 6:
                continue
            ndvi_year, _, _ = _response_stats_np(
                ndvi_anomaly[veg_slice][year_mask],
                stress_anomaly[climate_slice][year_mask],
                min_samples=6,
            )
            evi_year, _, _ = _response_stats_np(
                evi_anomaly[veg_slice][year_mask],
                stress_anomaly[climate_slice][year_mask],
                min_samples=6,
            )
            yearly_signs.append(np.sign(0.5 * (ndvi_year + evi_year)))
        sign_stability = (
            np.abs(np.mean(np.stack(yearly_signs, axis=0), axis=0)).astype("float32")
            if yearly_signs
            else np.zeros_like(sensitivity, dtype="float32")
        )
        observation_reliability = np.clip(count / max(float(len(periods) - lag), 1.0), 0.0, 1.0)
        reliability = _geometric_mean_reliability_np(
            observation_reliability,
            index_agreement,
            correlation_support,
            sign_stability,
        )
        lag_sensitivity.append(sensitivity.astype("float32"))
        lag_reliability.append(reliability.astype("float32"))
        lag_observation_support.append(observation_reliability.astype("float32"))
        lag_index_agreement.append(index_agreement.astype("float32"))
        lag_correlation_support.append(correlation_support.astype("float32"))
        lag_sign_stability.append(sign_stability.astype("float32"))
        lag_scores.append((np.abs(sensitivity) * reliability).astype("float32"))

    score_stack = np.stack(lag_scores, axis=0)
    best_index = np.argmax(score_stack, axis=0)
    sensitivity_stack = np.stack(lag_sensitivity, axis=0)
    reliability_stack = np.stack(lag_reliability, axis=0)
    selected_sensitivity = np.take_along_axis(sensitivity_stack, best_index[None], axis=0)[0]
    selected_reliability = np.take_along_axis(reliability_stack, best_index[None], axis=0)[0]
    selected_observation_support = np.take_along_axis(
        np.stack(lag_observation_support, axis=0),
        best_index[None],
        axis=0,
    )[0]
    selected_index_agreement = np.take_along_axis(
        np.stack(lag_index_agreement, axis=0),
        best_index[None],
        axis=0,
    )[0]
    selected_correlation_support = np.take_along_axis(
        np.stack(lag_correlation_support, axis=0),
        best_index[None],
        axis=0,
    )[0]
    selected_sign_stability = np.take_along_axis(
        np.stack(lag_sign_stability, axis=0),
        best_index[None],
        axis=0,
    )[0]
    selected_lag = np.asarray(lag_values, dtype="float32")[best_index]
    valid = np.asarray(valid_mask, dtype=bool) & np.isfinite(selected_sensitivity)
    sensitivity_gradient = robust_normalize_np(_sobel_magnitude_np(selected_sensitivity, valid), valid)
    sensitivity_heterogeneity = robust_normalize_np(_local_std_np(selected_sensitivity, valid, 5), valid)
    lag_gradient = (
        robust_normalize_np(
            _sobel_magnitude_np(selected_lag / max(float(max(lag_values)), 1.0), valid),
            valid,
        )
        if float(component_weights[2]) > 0.0
        else np.zeros_like(sensitivity_gradient, dtype="float32")
    )
    # The evidence map measures response-regime change only. Reliability has
    # already selected the best-supported lag and is returned separately for
    # one-time use by the probability-consensus confidence model.
    transition = (
        float(component_weights[0]) * sensitivity_gradient
        + float(component_weights[1]) * sensitivity_heterogeneity
        + float(component_weights[2]) * lag_gradient
    )
    transition = robust_normalize_np(transition, valid)
    return transition.astype("float32"), {
        "selected_lag": selected_lag.astype("float32"),
        "selected_sensitivity": selected_sensitivity.astype("float32"),
        "reliability": selected_reliability.astype("float32"),
        "observation_support": selected_observation_support.astype("float32"),
        "index_agreement": selected_index_agreement.astype("float32"),
        "correlation_support": selected_correlation_support.astype("float32"),
        "sign_stability": selected_sign_stability.astype("float32"),
        "valid": valid.astype(bool),
    }
