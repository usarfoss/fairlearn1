# Copyright (c) Fairlearn contributors.
# Licensed under the MIT License.

"""Plotting function for MetricFrame with built-in confidence intervals."""

from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from ._metric_frame import MetricFrame

_METRIC_FRAME_INVALID_ERROR = "Input metric_frame should be of type MetricFrame."
_METRIC_FRAME_NO_CI_ERROR = (
    "MetricFrame does not have confidence intervals. "
    "Please initialize with n_boot and ci_quantiles parameters."
)
_METRICS_NOT_LIST_OR_STR_ERROR = (
    "Metric should be a string of a single metric or a list of the metrics "
    "in provided MetricFrame, but {0} was provided"
)
_CI_QUANTILE_INDEX_ERROR = "ci_quantile_index must be between 0 and {0}"


def plot_metric_frame_with_ci(
    metric_frame: MetricFrame,
    *,
    kind: str = "point",
    metrics: list[str] | str | None = None,
    ci_quantile_index: int = 0,
    subplots: bool = True,
    **kwargs,
):
    """Plot MetricFrame metrics with built-in confidence intervals as error bars.

    This function plots metrics from a MetricFrame that has been initialized with
    bootstrapping parameters (n_boot and ci_quantiles). It uses the built-in
    confidence intervals as error bars.

    Parameters
    ----------
    metric_frame : fairlearn.metrics.MetricFrame
        The MetricFrame with precomputed confidence intervals.
        Must be initialized with n_boot and ci_quantiles parameters.

    kind : str, default="point"
        The type of plot to display, e.g., "point", "bar", "line", etc.
        The supported values are "point" and those listed in pandas.DataFrame.plot

    metrics : list[str] | str | None
        The name of the metrics to plot.
        Should match columns from the MetricFrame.
        If None, plots all scalar metrics.

    ci_quantile_index : int, default=0
        Index of the confidence interval quantile to use for error bars.
        For example, if ci_quantiles=[0.025, 0.975], use index 0 for lower bound
        and index 1 for upper bound. The function automatically uses both bounds.

    subplots : bool, default=True
        Whether or not to plot metrics on separate subplots

    **kwargs
        Keyword arguments that are passed to pandas.DataFrame.plot

    Returns
    -------
    matplotlib.axes.Axes or numpy.ndarray of them

    Raises
    ------
    ValueError
        If metric_frame is not a MetricFrame or doesn't have confidence intervals
    """
    # Validate inputs
    if not isinstance(metric_frame, MetricFrame):
        raise ValueError(_METRIC_FRAME_INVALID_ERROR)

    if metric_frame.ci_quantiles is None or len(metric_frame.ci_quantiles) == 0:
        raise ValueError(_METRIC_FRAME_NO_CI_ERROR)

    if not (isinstance(metrics, list) or isinstance(metrics, str) or metrics is None):
        raise ValueError(_METRICS_NOT_LIST_OR_STR_ERROR.format(type(metrics)))

    # Convert metrics to list
    metrics = [metrics] if isinstance(metrics, str) else metrics

    # Get the main data
    df = metric_frame.by_group

    # Filter to scalar metrics if none specified
    if metrics is None:
        metrics = []
        for metric in list(df.columns):
            # Check if the first value is scalar (not array-like)
            first_val = df[metric].iloc[0]
            if np.isscalar(first_val):
                metrics.append(metric)

    if len(metrics) == 0:
        raise ValueError("No scalar metrics found to plot")

    # Validate ci_quantile_index
    n_quantiles = len(metric_frame.ci_quantiles)
    if n_quantiles < 2:
        raise ValueError("Need at least 2 quantiles for confidence intervals")
    
    if ci_quantile_index < 0 or ci_quantile_index >= n_quantiles - 1:
        raise ValueError(_CI_QUANTILE_INDEX_ERROR.format(n_quantiles - 2))

    # Get confidence intervals
    by_group_ci = metric_frame.by_group_ci
    lower_ci = by_group_ci[ci_quantile_index]
    upper_ci = by_group_ci[ci_quantile_index + 1]

    # Calculate error bars (distance from mean to bounds)
    yerr_data = {}
    for metric in metrics:
        if metric in df.columns:
            mean_vals = df[metric]
            lower_vals = lower_ci[metric] if metric in lower_ci.columns else mean_vals
            upper_vals = upper_ci[metric] if metric in upper_ci.columns else mean_vals
            
            # Error bars: [distance_to_lower, distance_to_upper]
            yerr_data[metric] = [
                (mean_vals - lower_vals).values,
                (upper_vals - mean_vals).values
            ]

    # Create the plot
    if kind == "point":
        axs = df[metrics].plot(
            linestyle="", marker="o", 
            yerr=[np.array([yerr_data[m] for m in metrics]).T] if len(metrics) > 1 
                  else yerr_data[metrics[0]],
            subplots=subplots, 
            **kwargs
        )
    else:
        axs = df[metrics].plot(
            kind=kind,
            yerr=[np.array([yerr_data[m] for m in metrics]).T] if len(metrics) > 1 
                  else yerr_data[metrics[0]],
            subplots=subplots,
            **kwargs
        )

    # Add legend for confidence intervals
    if isinstance(axs, np.ndarray):
        for ax in axs.flatten():
            _add_ci_legend(ax, kind, metric_frame.ci_quantiles, ci_quantile_index)
    else:
        _add_ci_legend(axs, kind, metric_frame.ci_quantiles, ci_quantile_index)

    return axs


def _add_ci_legend(ax, kind, ci_quantiles, ci_quantile_index):
    """Add confidence interval legend to axis."""
    color = ax.lines[0].get_color() if kind == "point" else "black"
    
    # Create legend label
    lower_q = ci_quantiles[ci_quantile_index]
    upper_q = ci_quantiles[ci_quantile_index + 1]
    ci_level = int((upper_q - lower_q) * 100)
    legend_label = f"{ci_level}% Confidence Interval"
    
    # Extend legend
    handles, labels = ax.get_legend_handles_labels()
    custom_line = [Line2D([0], [0], color=color, label=legend_label)]
    handles.extend(custom_line)
    ax.legend(handles=handles)