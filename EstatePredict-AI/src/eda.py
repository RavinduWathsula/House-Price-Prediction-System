"""Exploratory Data Analysis (EDA) module for EstatePredict AI.

Performs schema-agnostic exploratory analysis on the cleaned housing dataset,
generates publication-quality visualizations using Matplotlib (.png) and
Plotly (.html) inside `outputs/charts/`, and writes a concise findings report
to `outputs/reports/`.

Never fabricates insights: if a requested feature (e.g., living area, property
age, or location) is absent from the actual dataset, that analysis is cleanly
skipped and documented in the report.
"""

from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import logging

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for headless/script chart export
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from src.data_loader import detect_target_price_column, load_csv_data

logger = logging.getLogger(__name__)


def _validate_dataframe(df: pd.DataFrame) -> None:
    """Validate that the input is a non-empty pandas DataFrame."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Expected input to be a pandas DataFrame.")
    if df.empty:
        raise ValueError("Input DataFrame is empty.")


def _find_first_matching_column(
    df: pd.DataFrame,
    keywords: Tuple[str, ...],
    numeric_only: bool = False,
    exclude: Optional[List[str]] = None,
) -> Optional[str]:
    """Find the first column whose lowercase name matches any keyword."""
    excluded = set(exclude or [])
    candidate_cols = (
        df.select_dtypes(include=[np.number]).columns.tolist()
        if numeric_only
        else df.columns.tolist()
    )

    for kw in keywords:
        for col in candidate_cols:
            if col in excluded:
                continue
            if kw in col.lower():
                return col
    return None


def detect_eda_columns(
    df: pd.DataFrame,
    target_column: Optional[str] = None,
) -> Dict[str, Optional[str]]:
    """Dynamically map domain roles to actual columns present in the dataset.

    Args:
        df: Cleaned housing DataFrame.
        target_column: Optional explicit target price column name.

    Returns:
        Dictionary mapping logical roles (`target`, `living_area`, `bedrooms`,
        `bathrooms`, `property_age`, `year_built`, `location`) to matched column
        names or `None` if unavailable.
    """
    _validate_dataframe(df)
    target = target_column or detect_target_price_column(df)
    exclude = [target] if target else []

    living_area = _find_first_matching_column(
        df,
        keywords=("sqft_living", "grlivarea", "living_area", "living", "sqft_above", "area", "sqft"),
        numeric_only=True,
        exclude=exclude,
    )
    bedrooms = _find_first_matching_column(
        df,
        keywords=("bedroom", "bedrooms", "beds", "bed"),
        numeric_only=True,
        exclude=exclude,
    )
    bathrooms = _find_first_matching_column(
        df,
        keywords=("bathroom", "bathrooms", "baths", "bath"),
        numeric_only=True,
        exclude=exclude,
    )
    property_age = _find_first_matching_column(
        df,
        keywords=("property_age", "house_age", "age"),
        numeric_only=True,
        exclude=exclude,
    )
    year_built = _find_first_matching_column(
        df,
        keywords=("yr_built", "year_built", "yearbuilt", "built"),
        numeric_only=True,
        exclude=exclude,
    )
    location = _find_first_matching_column(
        df,
        keywords=("neighborhood", "neighbourhood", "location", "suburb", "city", "district", "zipcode", "zip", "region", "ocean_proximity"),
        numeric_only=False,
        exclude=exclude,
    )

    return {
        "target": target,
        "living_area": living_area,
        "bedrooms": bedrooms,
        "bathrooms": bathrooms,
        "property_age": property_age,
        "year_built": year_built,
        "location": location,
    }


def generate_summary_statistics(df: pd.DataFrame) -> pd.DataFrame:
    """Compute descriptive statistics for numerical columns in the dataset.

    Args:
        df: Cleaned input DataFrame.

    Returns:
        DataFrame containing count, mean, std, min, quartiles, and max.
    """
    _validate_dataframe(df)
    numeric_df = df.select_dtypes(include=[np.number])
    if numeric_df.empty:
        raise ValueError("No numerical columns found for summary statistics.")
    return numeric_df.describe().T


def analyze_price_distribution(df: pd.DataFrame, target_column: str) -> Dict[str, float]:
    """Compute key distribution statistics for the target house price column.

    Args:
        df: Cleaned DataFrame.
        target_column: Name of the target price column.

    Returns:
        Dictionary with count, mean, median, std, min, q1, q3, max, iqr, skewness.
    """
    _validate_dataframe(df)
    if target_column not in df.columns:
        raise KeyError(f"Target column '{target_column}' not found in DataFrame.")

    prices = pd.to_numeric(df[target_column], errors="coerce").dropna()
    if prices.empty:
        raise ValueError(f"Target column '{target_column}' has no valid numeric values.")

    q1 = float(np.percentile(prices, 25))
    q3 = float(np.percentile(prices, 75))

    return {
        "count": int(len(prices)),
        "mean": float(prices.mean()),
        "median": float(prices.median()),
        "std": float(prices.std()),
        "min": float(prices.min()),
        "q1": q1,
        "q3": q3,
        "max": float(prices.max()),
        "iqr": q3 - q1,
        "skewness": float(prices.skew()),
    }


def plot_target_distribution(
    df: pd.DataFrame,
    target_column: str,
    save_dir: Union[str, Path],
) -> Dict[str, Path]:
    """Create and save Matplotlib (.png) and Plotly (.html) price histograms.

    Args:
        df: Cleaned DataFrame.
        target_column: Target price column name.
        save_dir: Directory to save charts (`outputs/charts/`).

    Returns:
        Dictionary with `'png'` and `'html'` output paths.
    """
    _validate_dataframe(df)
    if target_column not in df.columns:
        raise KeyError(f"Target column '{target_column}' not found in DataFrame.")

    out_dir = Path(save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    prices = pd.to_numeric(df[target_column], errors="coerce").dropna()
    mean_val = float(prices.mean())
    median_val = float(prices.median())

    # Matplotlib static PNG
    png_path = out_dir / "price_distribution.png"
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.hist(prices, bins=40, color="#2E86AB", edgecolor="white", alpha=0.85)
    ax.axvline(mean_val, color="#E63946", linestyle="--", linewidth=2, label=f"Mean: {mean_val:,.0f}")
    ax.axvline(median_val, color="#2A9D8F", linestyle="-", linewidth=2, label=f"Median: {median_val:,.0f}")
    ax.set_title(f"Distribution of House Prices ({target_column})", fontsize=14, fontweight="bold")
    ax.set_xlabel(target_column)
    ax.set_ylabel("Number of Properties")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(png_path, dpi=150)
    plt.close(fig)

    # Plotly interactive HTML
    html_path = out_dir / "price_distribution.html"
    pfig = px.histogram(
        df,
        x=target_column,
        nbins=40,
        title=f"House Price Distribution ({target_column})",
        template="plotly_white",
        color_discrete_sequence=["#2E86AB"],
    )
    pfig.add_vline(x=mean_val, line_dash="dash", line_color="#E63946", annotation_text=f"Mean: {mean_val:,.0f}")
    pfig.add_vline(x=median_val, line_dash="solid", line_color="#2A9D8F", annotation_text=f"Median: {median_val:,.0f}")
    pfig.write_html(str(html_path))

    logger.info("Saved price distribution charts to %s and %s", png_path, html_path)
    return {"png": png_path, "html": html_path}


def plot_living_area_vs_price(
    df: pd.DataFrame,
    living_area_col: str,
    target_column: str,
    save_dir: Union[str, Path],
) -> Dict[str, Path]:
    """Create and save Living Area vs. Price scatter plots (.png and .html)."""
    _validate_dataframe(df)
    for col in (living_area_col, target_column):
        if col not in df.columns:
            raise KeyError(f"Column '{col}' not found in DataFrame.")

    out_dir = Path(save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_df = df[[living_area_col, target_column]].dropna()

    # Matplotlib static PNG
    png_path = out_dir / "living_area_vs_price.png"
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.scatter(plot_df[living_area_col], plot_df[target_column], alpha=0.35, s=18, color="#1D3557")
    ax.set_title(f"{living_area_col} vs. {target_column}", fontsize=14, fontweight="bold")
    ax.set_xlabel(living_area_col)
    ax.set_ylabel(target_column)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(png_path, dpi=150)
    plt.close(fig)

    # Plotly interactive HTML
    html_path = out_dir / "living_area_vs_price.html"
    pfig = px.scatter(
        plot_df,
        x=living_area_col,
        y=target_column,
        opacity=0.45,
        title=f"{living_area_col} vs. {target_column}",
        template="plotly_white",
        color_discrete_sequence=["#1D3557"],
    )
    pfig.write_html(str(html_path))

    logger.info("Saved living area vs. price charts to %s and %s", png_path, html_path)
    return {"png": png_path, "html": html_path}


def plot_correlation_heatmap(
    df: pd.DataFrame,
    save_dir: Union[str, Path],
) -> Tuple[pd.DataFrame, Dict[str, Path]]:
    """Compute numerical correlation matrix and save heatmap charts (.png and .html)."""
    _validate_dataframe(df)
    numeric_df = df.select_dtypes(include=[np.number])
    # Exclude pure identifier columns if present
    keep_cols = [c for c in numeric_df.columns if c.lower() != "id"]
    corr_matrix = numeric_df[keep_cols].corr()

    out_dir = Path(save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Matplotlib static PNG
    png_path = out_dir / "correlation_heatmap.png"
    size = max(8, min(16, int(len(keep_cols) * 0.65)))
    fig, ax = plt.subplots(figsize=(size, size * 0.85))
    im = ax.imshow(corr_matrix.values, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(keep_cols)))
    ax.set_yticks(range(len(keep_cols)))
    ax.set_xticklabels(keep_cols, rotation=45, ha="right", fontsize=9)
    ax.set_yticklabels(keep_cols, fontsize=9)
    ax.set_title("Correlation Heatmap of Numerical Features", fontsize=14, fontweight="bold")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    if len(keep_cols) <= 22:
        for i in range(len(keep_cols)):
            for j in range(len(keep_cols)):
                val = corr_matrix.values[i, j]
                if not np.isnan(val):
                    ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=7, color="black")

    fig.tight_layout()
    fig.savefig(png_path, dpi=150)
    plt.close(fig)

    # Plotly interactive HTML
    html_path = out_dir / "correlation_heatmap.html"
    pfig = go.Figure(
        data=go.Heatmap(
            z=corr_matrix.values,
            x=keep_cols,
            y=keep_cols,
            colorscale="RdBu",
            zmin=-1,
            zmax=1,
            text=np.round(corr_matrix.values, 2),
            texttemplate="%{text}",
        )
    )
    pfig.update_layout(
        title="Correlation Heatmap of Numerical Features",
        template="plotly_white",
        width=900,
        height=750,
    )
    pfig.write_html(str(html_path))

    logger.info("Saved correlation heatmap charts to %s and %s", png_path, html_path)
    return corr_matrix, {"png": png_path, "html": html_path}


def plot_avg_price_by_location(
    df: pd.DataFrame,
    location_col: str,
    target_column: str,
    save_dir: Union[str, Path],
    top_n: int = 15,
) -> Tuple[pd.DataFrame, Dict[str, Path]]:
    """Compute average price by location and save horizontal bar charts (.png and .html)."""
    _validate_dataframe(df)
    for col in (location_col, target_column):
        if col not in df.columns:
            raise KeyError(f"Column '{col}' not found in DataFrame.")

    grouped = (
        df.groupby(df[location_col].astype(str))[target_column]
        .agg(count="count", mean="mean", median="median")
        .sort_values(by="mean", ascending=False)
    )
    top_df = grouped.head(top_n).reset_index().rename(columns={location_col: "location"})

    out_dir = Path(save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Matplotlib static PNG
    png_path = out_dir / "avg_price_by_location.png"
    fig, ax = plt.subplots(figsize=(10, 6))
    plot_order = top_df.iloc[::-1]
    ax.barh(plot_order["location"], plot_order["mean"], color="#457B9D")
    ax.set_title(f"Top {len(top_df)} Locations by Average {target_column} ({location_col})", fontsize=13, fontweight="bold")
    ax.set_xlabel(f"Average {target_column}")
    ax.set_ylabel(location_col)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(png_path, dpi=150)
    plt.close(fig)

    # Plotly interactive HTML
    html_path = out_dir / "avg_price_by_location.html"
    pfig = px.bar(
        top_df,
        x="mean",
        y="location",
        orientation="h",
        hover_data=["count", "median"],
        title=f"Top {len(top_df)} Locations by Average {target_column} ({location_col})",
        labels={"mean": f"Average {target_column}", "location": location_col},
        template="plotly_white",
        color_discrete_sequence=["#457B9D"],
    )
    pfig.update_layout(yaxis={"categoryorder": "total ascending"})
    pfig.write_html(str(html_path))

    logger.info("Saved average price by location charts to %s and %s", png_path, html_path)
    return grouped, {"png": png_path, "html": html_path}


def plot_bedrooms_vs_avg_price(
    df: pd.DataFrame,
    bedrooms_col: str,
    target_column: str,
    save_dir: Union[str, Path],
) -> Tuple[pd.DataFrame, Dict[str, Path]]:
    """Compute average price per bedroom count and save bar charts (.png and .html)."""
    _validate_dataframe(df)
    for col in (bedrooms_col, target_column):
        if col not in df.columns:
            raise KeyError(f"Column '{col}' not found in DataFrame.")

    grouped = (
        df.groupby(bedrooms_col)[target_column]
        .agg(count="count", mean="mean", median="median")
        .sort_index()
        .reset_index()
    )

    out_dir = Path(save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Matplotlib static PNG
    png_path = out_dir / "bedrooms_vs_avg_price.png"
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(grouped[bedrooms_col].astype(str), grouped["mean"], color="#2A9D8F")
    ax.set_title(f"Average {target_column} by {bedrooms_col}", fontsize=14, fontweight="bold")
    ax.set_xlabel(bedrooms_col)
    ax.set_ylabel(f"Average {target_column}")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(png_path, dpi=150)
    plt.close(fig)

    # Plotly interactive HTML
    html_path = out_dir / "bedrooms_vs_avg_price.html"
    pfig = px.bar(
        grouped,
        x=grouped[bedrooms_col].astype(str),
        y="mean",
        hover_data=["count", "median"],
        title=f"Average {target_column} by {bedrooms_col}",
        labels={"x": bedrooms_col, "mean": f"Average {target_column}"},
        template="plotly_white",
        color_discrete_sequence=["#2A9D8F"],
    )
    pfig.write_html(str(html_path))

    logger.info("Saved bedrooms vs. average price charts to %s and %s", png_path, html_path)
    return grouped, {"png": png_path, "html": html_path}


def run_eda_analysis(
    df: pd.DataFrame,
    charts_dir: Union[str, Path],
    target_column: Optional[str] = None,
) -> Dict[str, Any]:
    """Execute full Exploratory Data Analysis on the cleaned housing dataset.

    Dynamically adapts to available columns; skips any requested analysis whose
    supporting column does not exist in `df` and records the reason.

    Args:
        df: Cleaned housing DataFrame.
        charts_dir: Directory where charts will be saved (`outputs/charts/`).
        target_column: Optional explicit target price column name.

    Returns:
        Structured dictionary of all computed findings, saved chart paths, and
        any skipped analyses.
    """
    _validate_dataframe(df)
    roles = detect_eda_columns(df, target_column=target_column)
    target = roles["target"]
    if not target:
        raise ValueError(
            "Target house price column could not be auto-detected. "
            "Please pass `target_column` explicitly."
        )

    findings: Dict[str, Any] = {
        "row_count": int(len(df)),
        "column_count": int(df.shape[1]),
        "detected_columns": roles,
        "price_stats": {},
        "relationships": {},
        "top_correlations": {},
        "anomalies": [],
        "charts_saved": {},
        "skipped_analyses": [],
    }

    # 1 & 2. Price distribution and central tendency stats
    findings["price_stats"] = analyze_price_distribution(df, target)
    findings["charts_saved"]["price_distribution"] = plot_target_distribution(
        df, target, charts_dir
    )

    # 3. Living area vs. price
    if roles["living_area"]:
        col = roles["living_area"]
        corr = float(df[[col, target]].corr().iloc[0, 1])
        findings["relationships"]["living_area"] = {
            "column": col,
            "pearson_correlation": round(corr, 4),
        }
        findings["charts_saved"]["living_area_vs_price"] = plot_living_area_vs_price(
            df, col, target, charts_dir
        )
    else:
        findings["skipped_analyses"].append(
            "Living area vs. price: No living area / square footage column found in the dataset."
        )

    # 4. Bedrooms vs. price
    if roles["bedrooms"]:
        col = roles["bedrooms"]
        corr = float(df[[col, target]].corr().iloc[0, 1])
        bed_summary, bed_charts = plot_bedrooms_vs_avg_price(df, col, target, charts_dir)
        findings["relationships"]["bedrooms"] = {
            "column": col,
            "pearson_correlation": round(corr, 4),
            "group_summary": bed_summary.to_dict(orient="records"),
        }
        findings["charts_saved"]["bedrooms_vs_avg_price"] = bed_charts
    else:
        findings["skipped_analyses"].append(
            "Bedrooms vs. price: No bedrooms column found in the dataset."
        )

    # 5. Bathrooms vs. price
    if roles["bathrooms"]:
        col = roles["bathrooms"]
        corr = float(df[[col, target]].corr().iloc[0, 1])
        bath_summary = (
            df.groupby(col)[target]
            .agg(count="count", mean="mean", median="median")
            .sort_index()
            .reset_index()
        )
        findings["relationships"]["bathrooms"] = {
            "column": col,
            "pearson_correlation": round(corr, 4),
            "group_summary_count": int(len(bath_summary)),
        }
    else:
        findings["skipped_analyses"].append(
            "Bathrooms vs. price: No bathrooms column found in the dataset."
        )

    # 6. Property age vs. price (either direct age column or derived from year built)
    if roles["property_age"]:
        col = roles["property_age"]
        corr = float(df[[col, target]].corr().iloc[0, 1])
        findings["relationships"]["property_age"] = {
            "column": col,
            "derived": False,
            "pearson_correlation": round(corr, 4),
        }
    elif roles["year_built"]:
        yr_col = roles["year_built"]
        # Use max year in dataset (or current year) as reference for reproducible age
        ref_year = int(max(df[yr_col].dropna().max(), datetime.now().year))
        derived_age = ref_year - df[yr_col]
        corr = float(pd.concat([derived_age, df[target]], axis=1).corr().iloc[0, 1])
        findings["relationships"]["property_age"] = {
            "column": f"{ref_year} - {yr_col}",
            "derived": True,
            "pearson_correlation": round(corr, 4),
        }
    else:
        findings["skipped_analyses"].append(
            "Property age vs. price: Neither a property age nor a year-built column exists in the dataset."
        )

    # 7. Correlation matrix & heatmap
    corr_matrix, heatmap_charts = plot_correlation_heatmap(df, charts_dir)
    findings["charts_saved"]["correlation_heatmap"] = heatmap_charts
    if target in corr_matrix.columns:
        target_corrs = (
            corr_matrix[target]
            .drop(labels=[target], errors="ignore")
            .dropna()
            .sort_values(ascending=False)
        )
        findings["top_correlations"] = {
            k: round(float(v), 4) for k, v in target_corrs.items()
        }

    # 8. Price patterns across locations or property categories
    if roles["location"]:
        loc_col = roles["location"]
        loc_summary, loc_charts = plot_avg_price_by_location(
            df, loc_col, target, charts_dir
        )
        findings["relationships"]["location"] = {
            "column": loc_col,
            "unique_locations": int(len(loc_summary)),
            "highest_avg_location": str(loc_summary.index[0]),
            "highest_avg_price": round(float(loc_summary.iloc[0]["mean"]), 2),
            "lowest_avg_location": str(loc_summary.index[-1]),
            "lowest_avg_price": round(float(loc_summary.iloc[-1]["mean"]), 2),
        }
        findings["charts_saved"]["avg_price_by_location"] = loc_charts
    else:
        findings["skipped_analyses"].append(
            "Average price by location: No location, neighborhood, or ZIP code column found in the dataset."
        )

    # 9. Automated pattern & anomaly checks (strictly from real data)
    ps = findings["price_stats"]
    if ps["skewness"] > 1.0:
        findings["anomalies"].append(
            f"Target `{target}` is strongly right-skewed (skewness = {ps['skewness']:.2f}); "
            f"mean ({ps['mean']:,.2f}) exceeds median ({ps['median']:,.2f}). Consider log-transform evaluation during modeling."
        )
    upper_extreme = ps["q3"] + 3.0 * ps["iqr"]
    extreme_price_count = int((df[target] > upper_extreme).sum())
    if extreme_price_count > 0:
        findings["anomalies"].append(
            f"Found {extreme_price_count:,} extreme high-price properties above 3x IQR fence ({upper_extreme:,.2f})."
        )
    if roles["bedrooms"]:
        zero_bed = int((df[roles["bedrooms"]] == 0).sum())
        if zero_bed > 0:
            findings["anomalies"].append(
                f"Found {zero_bed:,} record(s) with 0 `{roles['bedrooms']}` (could be studio units or data-entry anomalies)."
            )
    if roles["bathrooms"]:
        zero_bath = int((df[roles["bathrooms"]] == 0).sum())
        if zero_bath > 0:
            findings["anomalies"].append(
                f"Found {zero_bath:,} record(s) with 0 `{roles['bathrooms']}`."
            )

    logger.info("EDA completed successfully. Generated %d chart set(s).", len(findings["charts_saved"]))
    return findings


def generate_eda_report(
    findings: Dict[str, Any],
    output_path: Union[str, Path],
) -> Path:
    """Write a concise, data-backed Markdown EDA report to `outputs/reports/`.

    Args:
        findings: Output dictionary returned by `run_eda_analysis()`.
        output_path: Destination Markdown file path.

    Returns:
        Path to the saved EDA report.
    """
    ps = findings["price_stats"]
    target = findings["detected_columns"]["target"]
    rels = findings["relationships"]

    lines = [
        "# EstatePredict AI – Exploratory Data Analysis (EDA) Report",
        "",
        f"- **Cleaned Dataset Size:** {findings['row_count']:,} rows × {findings['column_count']} columns",
        f"- **Target Price Column:** `{target}`",
        "",
        "## 1. House Price Summary Statistics",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
        f"| Count | {ps['count']:,} |",
        f"| Mean | {ps['mean']:,.2f} |",
        f"| Median | {ps['median']:,.2f} |",
        f"| Std. Deviation | {ps['std']:,.2f} |",
        f"| Minimum | {ps['min']:,.2f} |",
        f"| 25th Percentile (Q1) | {ps['q1']:,.2f} |",
        f"| 75th Percentile (Q3) | {ps['q3']:,.2f} |",
        f"| Maximum | {ps['max']:,.2f} |",
        f"| Skewness | {ps['skewness']:.2f} |",
        "",
        "## 2. Feature Relationships with House Price",
        "",
    ]

    if "living_area" in rels:
        r = rels["living_area"]
        lines.append(f"- **Living Area (`{r['column']}`):** Pearson correlation with `{target}` = **{r['pearson_correlation']:.4f}**.")
    if "bedrooms" in rels:
        r = rels["bedrooms"]
        lines.append(f"- **Bedrooms (`{r['column']}`):** Pearson correlation with `{target}` = **{r['pearson_correlation']:.4f}**.")
    if "bathrooms" in rels:
        r = rels["bathrooms"]
        lines.append(f"- **Bathrooms (`{r['column']}`):** Pearson correlation with `{target}` = **{r['pearson_correlation']:.4f}**.")
    if "property_age" in rels:
        r = rels["property_age"]
        lines.append(f"- **Property Age (`{r['column']}`):** Pearson correlation with `{target}` = **{r['pearson_correlation']:.4f}**.")
    if "location" in rels:
        r = rels["location"]
        lines.append(
            f"- **Location (`{r['column']}`, {r['unique_locations']} unique values):** "
            f"Highest average price in `{r['highest_avg_location']}` ({r['highest_avg_price']:,.2f}); "
            f"lowest average price in `{r['lowest_avg_location']}` ({r['lowest_avg_price']:,.2f})."
        )

    lines.extend(["", "## 3. Top Numerical Correlations with Price", ""])
    if findings["top_correlations"]:
        lines.append("| Feature | Pearson Correlation |")
        lines.append("| --- | ---: |")
        for feat, corr_val in list(findings["top_correlations"].items())[:10]:
            lines.append(f"| `{feat}` | {corr_val:+.4f} |")
    else:
        lines.append("No numerical correlations available.")

    lines.extend(["", "## 4. Important Patterns & Possible Anomalies", ""])
    if findings["anomalies"]:
        for item in findings["anomalies"]:
            lines.append(f"- {item}")
    else:
        lines.append("- No major structural anomalies flagged by automated checks.")

    lines.extend(["", "## 5. Generated Visualizations (`outputs/charts/`)", ""])
    for chart_name, paths in findings["charts_saved"].items():
        lines.append(f"- **{chart_name}:** `{Path(paths['png']).name}`, `{Path(paths['html']).name}`")

    if findings["skipped_analyses"]:
        lines.extend(["", "## 6. Skipped Analyses (Features Not Present in Dataset)", ""])
        for reason in findings["skipped_analyses"]:
            lines.append(f"- {reason}")

    path = Path(output_path)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        logger.info("EDA report saved to %s", path)
        return path
    except Exception as exc:
        logger.error("Failed to write EDA report to '%s': %s", path, exc)
        raise RuntimeError(f"Failed to write EDA report to '{path}': {exc}") from exc


def run_eda_pipeline(
    processed_file_path: Union[str, Path],
    charts_dir: Union[str, Path],
    report_output_path: Union[str, Path],
    target_column: Optional[str] = None,
) -> Dict[str, Any]:
    """Load the cleaned dataset, run EDA, export charts, and write the EDA report."""
    cleaned_df = load_csv_data(processed_file_path)
    findings = run_eda_analysis(
        cleaned_df,
        charts_dir=charts_dir,
        target_column=target_column,
    )
    generate_eda_report(findings, report_output_path)
    return findings
