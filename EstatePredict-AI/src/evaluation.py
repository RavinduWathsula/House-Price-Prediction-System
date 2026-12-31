"""Model evaluation, diagnostics, and reporting module for EstatePredict AI.

Evaluates the trained Linear Regression pipeline strictly on held-out test
predictions, validates all target and predicted values for NaN/inf anomalies,
exports Matplotlib (.png) and Plotly (.html) diagnostic charts to
`outputs/charts/`, and writes a beginner-friendly Markdown evaluation report
to `outputs/reports/`.
"""

from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union
import logging

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for headless chart export
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

logger = logging.getLogger(__name__)


def validate_predictions(
    y_true: Any,
    y_pred: Any,
) -> Tuple[np.ndarray, np.ndarray]:
    """Validate ground-truth and predicted arrays for shape, numeric, and finite values.

    Args:
        y_true: Actual target values from the test dataset.
        y_pred: Predicted values produced by the trained model.

    Returns:
        Tuple `(y_true_arr, y_pred_arr)` as validated 1D float NumPy arrays.

    Raises:
        ValueError: If inputs are None, empty, mismatched in length, or contain
            `NaN` / infinite values.
    """
    if y_true is None or y_pred is None:
        raise ValueError("`y_true` and `y_pred` cannot be None.")

    try:
        y_true_arr = np.asarray(y_true, dtype=float).ravel()
        y_pred_arr = np.asarray(y_pred, dtype=float).ravel()
    except (TypeError, ValueError) as exc:
        raise ValueError(f"`y_true` and `y_pred` must be convertible to float arrays: {exc}") from exc

    if y_true_arr.size == 0 or y_pred_arr.size == 0:
        raise ValueError("`y_true` and `y_pred` cannot be empty.")

    if y_true_arr.shape != y_pred_arr.shape:
        raise ValueError(
            f"Length mismatch: `y_true` has {y_true_arr.size} elements, "
            f"`y_pred` has {y_pred_arr.size} elements."
        )

    true_nan = int(np.isnan(y_true_arr).sum())
    pred_nan = int(np.isnan(y_pred_arr).sum())
    if true_nan > 0 or pred_nan > 0:
        raise ValueError(
            f"Invalid NaN values detected (y_true NaNs: {true_nan}, y_pred NaNs: {pred_nan})."
        )

    true_inf = int((~np.isfinite(y_true_arr)).sum())
    pred_inf = int((~np.isfinite(y_pred_arr)).sum())
    if true_inf > 0 or pred_inf > 0:
        raise ValueError(
            f"Non-finite (infinite) values detected "
            f"(y_true non-finite: {true_inf}, y_pred non-finite: {pred_inf})."
        )

    return y_true_arr, y_pred_arr


def evaluate_regression_model(
    y_true: Any,
    y_pred: Any,
) -> Dict[str, Any]:
    """Compute real regression metrics and residual diagnostics on test predictions.

    Metrics computed:
        - MAE (Mean Absolute Error)
        - MSE (Mean Squared Error)
        - RMSE (Root Mean Squared Error)
        - R2 (Coefficient of Determination; NOT classification accuracy)

    Args:
        y_true: Ground-truth test target values.
        y_pred: Model-predicted test target values.

    Returns:
        Dictionary containing `metrics`, `residual_stats`, and `sample_count`.
    """
    y_true_arr, y_pred_arr = validate_predictions(y_true, y_pred)

    mae = float(mean_absolute_error(y_true_arr, y_pred_arr))
    mse = float(mean_squared_error(y_true_arr, y_pred_arr))
    rmse = float(np.sqrt(mse))
    r2 = float(r2_score(y_true_arr, y_pred_arr))

    residuals = y_true_arr - y_pred_arr
    residual_stats = {
        "mean": round(float(np.mean(residuals)), 4),
        "median": round(float(np.median(residuals)), 4),
        "std": round(float(np.std(residuals)), 4),
        "min": round(float(np.min(residuals)), 4),
        "max": round(float(np.max(residuals)), 4),
    }

    metrics = {
        "mae": round(mae, 4),
        "mse": round(mse, 4),
        "rmse": round(rmse, 4),
        "r2": round(r2, 4),
    }

    logger.info(
        "Evaluation metrics on %d test records -> MAE: %.2f | RMSE: %.2f | R2: %.4f",
        len(y_true_arr),
        mae,
        rmse,
        r2,
    )

    return {
        "sample_count": int(len(y_true_arr)),
        "metrics": metrics,
        "residual_stats": residual_stats,
    }


def plot_actual_vs_predicted(
    y_true: Any,
    y_pred: Any,
    save_dir: Union[str, Path],
    currency_label: str = "Dataset Currency",
) -> Dict[str, Path]:
    """Create Actual vs. Predicted house price scatter charts (.png and .html)."""
    y_true_arr, y_pred_arr = validate_predictions(y_true, y_pred)
    out_dir = Path(save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    min_val = float(min(np.min(y_true_arr), np.min(y_pred_arr)))
    max_val = float(max(np.max(y_true_arr), np.max(y_pred_arr)))

    # Matplotlib static PNG
    png_path = out_dir / "actual_vs_predicted.png"
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.scatter(y_true_arr, y_pred_arr, alpha=0.4, s=20, color="#1D3557", label="Test Properties")
    ax.plot([min_val, max_val], [min_val, max_val], color="#E63946", linestyle="--", linewidth=2, label="Perfect Prediction (y = ŷ)")
    ax.set_title("Actual vs. Predicted House Prices (Test Set)", fontsize=14, fontweight="bold")
    ax.set_xlabel(f"Actual Price ({currency_label})")
    ax.set_ylabel(f"Predicted Price ({currency_label})")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(png_path, dpi=150)
    plt.close(fig)

    # Plotly interactive HTML
    html_path = out_dir / "actual_vs_predicted.html"
    plot_df = pd.DataFrame({"Actual Price": y_true_arr, "Predicted Price": y_pred_arr})
    pfig = px.scatter(
        plot_df,
        x="Actual Price",
        y="Predicted Price",
        opacity=0.45,
        title="Actual vs. Predicted House Prices (Test Set)",
        labels={
            "Actual Price": f"Actual Price ({currency_label})",
            "Predicted Price": f"Predicted Price ({currency_label})",
        },
        template="plotly_white",
        color_discrete_sequence=["#1D3557"],
    )
    pfig.add_trace(
        go.Scatter(
            x=[min_val, max_val],
            y=[min_val, max_val],
            mode="lines",
            name="Perfect Prediction",
            line={"color": "#E63946", "dash": "dash"},
        )
    )
    pfig.write_html(str(html_path))

    logger.info("Saved Actual vs. Predicted charts to %s and %s", png_path, html_path)
    return {"png": png_path, "html": html_path}


def plot_residual_distribution(
    y_true: Any,
    y_pred: Any,
    save_dir: Union[str, Path],
    currency_label: str = "Dataset Currency",
) -> Dict[str, Path]:
    """Create Prediction Residual Distribution histograms (.png and .html)."""
    y_true_arr, y_pred_arr = validate_predictions(y_true, y_pred)
    residuals = y_true_arr - y_pred_arr
    mean_res = float(np.mean(residuals))

    out_dir = Path(save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Matplotlib static PNG
    png_path = out_dir / "residual_distribution.png"
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.hist(residuals, bins=40, color="#2A9D8F", edgecolor="white", alpha=0.85)
    ax.axvline(0.0, color="#E63946", linestyle="--", linewidth=2, label="Zero Error (0)")
    ax.axvline(mean_res, color="#1D3557", linestyle="-", linewidth=2, label=f"Mean Residual: {mean_res:,.2f}")
    ax.set_title("Prediction Residual Distribution (Actual - Predicted)", fontsize=14, fontweight="bold")
    ax.set_xlabel(f"Residual ({currency_label})")
    ax.set_ylabel("Number of Test Properties")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(png_path, dpi=150)
    plt.close(fig)

    # Plotly interactive HTML
    html_path = out_dir / "residual_distribution.html"
    pfig = px.histogram(
        x=residuals,
        nbins=40,
        title="Prediction Residual Distribution (Actual - Predicted)",
        labels={"x": f"Residual ({currency_label})", "y": "Count"},
        template="plotly_white",
        color_discrete_sequence=["#2A9D8F"],
    )
    pfig.add_vline(x=0.0, line_dash="dash", line_color="#E63946", annotation_text="Zero Error")
    pfig.add_vline(x=mean_res, line_dash="solid", line_color="#1D3557", annotation_text=f"Mean: {mean_res:,.2f}")
    pfig.write_html(str(html_path))

    logger.info("Saved Residual Distribution charts to %s and %s", png_path, html_path)
    return {"png": png_path, "html": html_path}


def plot_residuals_vs_predicted(
    y_true: Any,
    y_pred: Any,
    save_dir: Union[str, Path],
    currency_label: str = "Dataset Currency",
) -> Dict[str, Path]:
    """Create Residuals vs. Predicted Values scatter plots (.png and .html)."""
    y_true_arr, y_pred_arr = validate_predictions(y_true, y_pred)
    residuals = y_true_arr - y_pred_arr

    out_dir = Path(save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Matplotlib static PNG
    png_path = out_dir / "residuals_vs_predicted.png"
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.scatter(y_pred_arr, residuals, alpha=0.4, s=20, color="#457B9D")
    ax.axhline(0.0, color="#E63946", linestyle="--", linewidth=2, label="Zero Error Line")
    ax.set_title("Residuals vs. Predicted House Prices (Test Set)", fontsize=14, fontweight="bold")
    ax.set_xlabel(f"Predicted Price ({currency_label})")
    ax.set_ylabel(f"Residual: Actual - Predicted ({currency_label})")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(png_path, dpi=150)
    plt.close(fig)

    # Plotly interactive HTML
    html_path = out_dir / "residuals_vs_predicted.html"
    plot_df = pd.DataFrame({"Predicted Price": y_pred_arr, "Residual": residuals})
    pfig = px.scatter(
        plot_df,
        x="Predicted Price",
        y="Residual",
        opacity=0.45,
        title="Residuals vs. Predicted House Prices (Test Set)",
        labels={
            "Predicted Price": f"Predicted Price ({currency_label})",
            "Residual": f"Residual: Actual - Predicted ({currency_label})",
        },
        template="plotly_white",
        color_discrete_sequence=["#457B9D"],
    )
    pfig.add_hline(y=0.0, line_dash="dash", line_color="#E63946")
    pfig.write_html(str(html_path))

    logger.info("Saved Residuals vs. Predicted charts to %s and %s", png_path, html_path)
    return {"png": png_path, "html": html_path}


def save_evaluation_report(
    evaluation_results: Dict[str, Any],
    output_path: Union[str, Path],
    model_name: str = "LinearRegression",
    currency_label: str = "Dataset Currency (original units)",
    geographic_market: str = "Original dataset geographic market",
    train_metrics: Optional[Dict[str, float]] = None,
    charts_saved: Optional[Dict[str, Dict[str, Path]]] = None,
) -> Path:
    """Write a professional, beginner-friendly Markdown model evaluation report.

    Args:
        evaluation_results: Output dictionary from `evaluate_regression_model()`.
        output_path: Destination Markdown path (e.g., `outputs/reports/model_evaluation_report.md`).
        model_name: Evaluated model name.
        currency_label: Dataset currency and price unit shown on all monetary metrics.
        geographic_market: Geographic market of the dataset.
        train_metrics: Optional training-set metrics for generalization comparison.
        charts_saved: Optional dictionary of saved diagnostic chart paths.

    Returns:
        Path to the saved Markdown evaluation report.
    """
    if not evaluation_results or "metrics" not in evaluation_results:
        raise ValueError("`evaluation_results` must contain a 'metrics' dictionary.")

    m = evaluation_results["metrics"]
    res = evaluation_results["residual_stats"]
    n_test = evaluation_results["sample_count"]

    lines = [
        "# EstatePredict AI – Model Evaluation Report",
        "",
        "## 1. Evaluation Context & Currency Disclosure",
        f"- **Model Evaluated:** `{model_name}` (Scikit-learn Pipeline with integrated `ColumnTransformer`)",
        f"- **Held-Out Test Records:** {n_test:,}",
        f"- **Geographic Market:** {geographic_market}",
        f"- **Currency / Price Unit:** {currency_label}",
        "",
        "> **Currency Note:** All monetary error metrics below (MAE, RMSE, MSE, and residuals) are reported strictly in the dataset's original currency and price units listed above.",
        "",
        "## 2. Test Set Performance Metrics",
        "",
        "| Metric | Test Set Value | Unit |",
        "| --- | ---: | --- |",
        f"| **MAE** (Mean Absolute Error) | {m['mae']:,.2f} | {currency_label} |",
        f"| **MSE** (Mean Squared Error) | {m['mse']:,.2f} | ({currency_label})² |",
        f"| **RMSE** (Root Mean Squared Error) | {m['rmse']:,.2f} | {currency_label} |",
        f"| **R²** (Coefficient of Determination) | {m['r2']:.4f} | Unitless (Proportion of Variance) |",
        "",
    ]

    if train_metrics:
        lines.extend(
            [
                "### Train vs. Test Comparison (Overfitting Check)",
                "",
                "| Metric | Training Set | Testing Set |",
                "| --- | ---: | ---: |",
                f"| MAE ({currency_label}) | {train_metrics['mae']:,.2f} | {m['mae']:,.2f} |",
                f"| RMSE ({currency_label}) | {train_metrics['rmse']:,.2f} | {m['rmse']:,.2f} |",
                f"| R² | {train_metrics['r2']:.4f} | {m['r2']:.4f} |",
                "",
            ]
        )

    lines.extend(
        [
            "## 3. Beginner-Friendly Metric Explanations",
            "",
            f"- **MAE ({m['mae']:,.2f} {currency_label}):** The average absolute difference between predicted and actual house prices. On average, the model's price estimate is off by roughly **{m['mae']:,.2f} {currency_label}**.",
            f"- **MSE ({m['mse']:,.2f} ({currency_label})²):** The average of squared prediction errors. Squaring penalizes large mistakes much more heavily than small ones, though its squared unit is harder to read directly.",
            f"- **RMSE ({m['rmse']:,.2f} {currency_label}):** The square root of MSE, bringing the error back into original price units ({currency_label}). Because large errors are penalized before taking the square root, RMSE is always greater than or equal to MAE.",
            f"- **R² ({m['r2']:.4f}):** Measures how much of the variation in actual house prices is explained by the model compared to simply guessing the average house price. An R² of `1.0` means perfect predictions, `0.0` means no better than predicting the mean, and negative values mean worse than predicting the mean.",
            "",
            "> **Important Clarification — R² Is NOT Classification Accuracy:**",
            "> Regression models predict continuous house prices rather than discrete classes (such as Yes/No). Therefore, **R² is not a percentage of 'correct' predictions**; it is the proportion of price variance explained by the model. Always interpret R² together with MAE and RMSE in real monetary units.",
            "",
            "## 4. Residual Diagnostics (`Actual - Predicted`)",
            "",
            f"| Statistic | Value ({currency_label}) |",
            "| --- | ---: |",
            f"| Mean Residual | {res['mean']:,.2f} |",
            f"| Median Residual | {res['median']:,.2f} |",
            f"| Residual Std. Deviation | {res['std']:,.2f} |",
            f"| Minimum Residual (Largest Over-Prediction) | {res['min']:,.2f} |",
            f"| Maximum Residual (Largest Under-Prediction) | {res['max']:,.2f} |",
            "",
        ]
    )

    if charts_saved:
        lines.extend(["## 5. Diagnostic Visualizations (`outputs/charts/`)", ""])
        for chart_name, paths in charts_saved.items():
            lines.append(
                f"- **{chart_name}:** `{Path(paths['png']).name}`, `{Path(paths['html']).name}`"
            )
        lines.append("")

    path = Path(output_path)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(lines), encoding="utf-8")
        logger.info("Evaluation report saved to %s", path)
        return path
    except Exception as exc:
        logger.error("Failed to write evaluation report to '%s': %s", path, exc)
        raise RuntimeError(f"Failed to write evaluation report to '{path}': {exc}") from exc


def run_model_evaluation(
    fitted_pipeline: Any,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    charts_dir: Union[str, Path],
    report_output_path: Union[str, Path],
    currency_label: str = "Dataset Currency (original units)",
    geographic_market: str = "Original dataset geographic market",
    train_metrics: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """Run complete test-set evaluation, generate diagnostic plots, and save report.

    Args:
        fitted_pipeline: Trained Scikit-learn Pipeline.
        X_test: Held-out test feature DataFrame.
        y_test: Held-out test target Series.
        charts_dir: Directory for saving diagnostic charts (`outputs/charts/`).
        report_output_path: Destination Markdown report path (`outputs/reports/`).
        currency_label: Dataset currency and price unit label.
        geographic_market: Geographic market description.
        train_metrics: Optional training metrics dict from `train_model()`.

    Returns:
        Dictionary with `evaluation_results`, `charts_saved`, and `report_path`.
    """
    if fitted_pipeline is None:
        raise ValueError("`fitted_pipeline` cannot be None.")

    try:
        y_test_pred = fitted_pipeline.predict(X_test)
    except Exception as exc:
        logger.error("Failed to generate test predictions: %s", exc)
        raise RuntimeError(f"Failed to generate test predictions: {exc}") from exc

    eval_results = evaluate_regression_model(y_test, y_test_pred)

    charts_saved = {
        "actual_vs_predicted": plot_actual_vs_predicted(
            y_test, y_test_pred, charts_dir, currency_label=currency_label
        ),
        "residual_distribution": plot_residual_distribution(
            y_test, y_test_pred, charts_dir, currency_label=currency_label
        ),
        "residuals_vs_predicted": plot_residuals_vs_predicted(
            y_test, y_test_pred, charts_dir, currency_label=currency_label
        ),
    }

    report_path = save_evaluation_report(
        evaluation_results=eval_results,
        output_path=report_output_path,
        model_name="LinearRegression",
        currency_label=currency_label,
        geographic_market=geographic_market,
        train_metrics=train_metrics,
        charts_saved=charts_saved,
    )

    m = eval_results["metrics"]
    print("=" * 72)
    print("MODEL EVALUATION SUMMARY (HELD-OUT TEST SET)")
    print("=" * 72)
    print(f"Currency / Unit: {currency_label}")
    print(f"Test Records:    {eval_results['sample_count']:,}")
    print(f"MAE:             {m['mae']:,.2f} {currency_label}")
    print(f"MSE:             {m['mse']:,.2f} ({currency_label})^2")
    print(f"RMSE:            {m['rmse']:,.2f} {currency_label}")
    print(f"R2:              {m['r2']:.4f} (proportion of variance explained; NOT classification accuracy)")
    print(f"Report Saved:    {report_path}")
    print("=" * 72)

    return {
        "evaluation_results": eval_results,
        "charts_saved": charts_saved,
        "report_path": report_path,
    }
