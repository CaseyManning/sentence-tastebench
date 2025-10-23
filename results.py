"""Produce visualisations and summaries from model rating data."""
from __future__ import annotations

import argparse
import logging
import statistics
from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")  # ensure headless rendering
import matplotlib.pyplot as plt

from pipeline import make_model_key, select_model_config
from utils import find_latest_file, load_json, save_json, utc_now_timestamp


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Path to the ratings JSON produced by discriminate.py (default: latest in results/ratings)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory where plots and summaries will be written (default: data/results/<timestamp>)",
    )
    parser.add_argument(
        "--providers",
        nargs="*",
        default=None,
        help="Subset of providers to include (default: all in the ratings file)",
    )
    parser.add_argument("--image-format", default="png", help="Image file format for plots (default: png)")
    parser.add_argument("--dpi", type=int, default=150, help="Plot resolution in dots per inch")
    parser.add_argument("--verbose", action="store_true", help="Enable verbose logging")
    return parser.parse_args()


def configure_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(level=level, format="%(asctime)s %(levelname)s %(message)s")


def derive_model_config(data: Dict[str, object]) -> Dict[str, List[str]]:
    metadata = data.get("metadata", {}) if isinstance(data, dict) else {}
    model_config = metadata.get("model_config") if isinstance(metadata, dict) else None
    if isinstance(model_config, dict):
        return {provider: list(models) for provider, models in model_config.items()}

    discovered: Dict[str, set[str]] = {}
    for sentence in data.get("sentences", []):
        ratings = sentence.get("model_ratings", {})
        for model_key in ratings:
            provider, model_name = model_key.split("/", 1)
            discovered.setdefault(provider, set()).add(model_name)
    return {provider: sorted(models) for provider, models in discovered.items()}


def gather_ratings(data: Dict[str, object], model_config: Dict[str, List[str]]) -> Dict[str, Dict[str, List[int]]]:
    stats: Dict[str, Dict[str, List[int]]] = {}
    for provider, model_names in model_config.items():
        for model_name in model_names:
            model_key = make_model_key(provider, model_name)
            stats[model_key] = {"worse": [], "better": [], "original": []}

    for sentence in data.get("sentences", []):
        model_ratings = sentence.get("model_ratings", {})
        for model_key, categories in model_ratings.items():
            if model_key not in stats:
                continue
            for category in ("worse", "better", "original"):
                category_data = categories.get(category)
                if category_data is None:
                    continue
                rating = category_data.get("rating")
                if isinstance(rating, int):
                    stats[model_key][category].append(rating)
    return stats


def safe_model_filename(model_key: str, image_format: str) -> str:
    sanitized = model_key.replace("/", "_").replace(":", "_")
    return f"{sanitized}.{image_format}"


def compute_summary(stats: Dict[str, Dict[str, List[int]]]) -> Dict[str, Dict[str, float]]:
    summary: Dict[str, Dict[str, float | None]] = {}
    for model_key, categories in stats.items():
        entry: Dict[str, float | None] = {}
        for category in ("worse", "better", "original"):
            ratings = categories.get(category, [])
            if ratings:
                entry[f"{category}_mean"] = statistics.fmean(ratings)
                entry[f"{category}_median"] = statistics.median(ratings)
                entry[f"{category}_count"] = float(len(ratings))
            else:
                entry[f"{category}_mean"] = None
                entry[f"{category}_median"] = None
                entry[f"{category}_count"] = 0.0
        original_mean = entry.get("original_mean")
        worse_mean = entry.get("worse_mean")
        better_mean = entry.get("better_mean")
        if original_mean in (None, 0.0):
            ratio = None
        else:
            ratio = (better_mean / worse_mean) if better_mean is not None else None
        entry["mean_ratio"] = ratio
        summary[model_key] = entry
    return summary


def plot_model_boxplot(model_key: str, ratings: Dict[str, List[int]], output_dir: Path, image_format: str, dpi: int) -> Path:
    worse_scores = ratings.get("worse", [])
    better_scores = ratings.get("better", [])
    if not worse_scores or not better_scores:
        logging.warning("Skipping plot for %s due to insufficient data", model_key)
        return output_dir / safe_model_filename(model_key, image_format)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.boxplot([worse_scores, better_scores], labels=["worse", "better"], showmeans=True, meanline=True)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Model-assigned rating")
    ax.set_title(model_key)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    fig.tight_layout()

    output_path = output_dir / safe_model_filename(model_key, image_format)
    fig.savefig(output_path, dpi=dpi)
    plt.close(fig)
    logging.debug("Saved boxplot for %s to %s", model_key, output_path)
    return output_path


def plot_ratio_chart(summary: Dict[str, Dict[str, float]], output_dir: Path, image_format: str, dpi: int) -> Path:
    ratios = [
        (model_key, stats["mean_ratio"])
        for model_key, stats in summary.items()
        if stats.get("mean_ratio") is not None
    ]
    ratios.sort(key=lambda item: item[1], reverse=True)
    if not ratios:
        logging.warning("No valid ratios to plot")
        return output_dir / f"model_ratios.{image_format}"

    model_keys, values = zip(*ratios)
    fig, ax = plt.subplots(figsize=(8, max(3, len(model_keys) * 0.6)))
    y_positions = range(len(model_keys))
    ax.barh(y_positions, values, color="#4C72B0")
    ax.set_yticks(list(y_positions))
    shortenedKeys = [key.split("-2025")[0].split("/")[1] for key in model_keys]
    ax.set_yticklabels(shortenedKeys)
    ax.set_xlabel("Average good/original rating ratio")
    ax.set_title("Mean good-vs-bad rating ratios")
    ax.invert_yaxis()
    for idx, value in enumerate(values):
        ax.text(value + 0.02, idx, f"{value:.2f}", va="center")
    ax.grid(axis="x", linestyle="--", alpha=0.5)
    fig.tight_layout()

    output_path = output_dir / f"model_ratios.{image_format}"
    fig.savefig(output_path, dpi=dpi)
    plt.close(fig)
    logging.debug("Saved ratio chart to %s", output_path)
    return output_path


def main() -> None:
    args = parse_args()
    configure_logging(args.verbose)

    if args.input is None:
        default_dir = Path("results") / "ratings"
        latest_ratings = find_latest_file(default_dir)
        if latest_ratings is None:
            raise ValueError("No ratings file found. Provide --input or run discriminate.py first.")
        input_path = latest_ratings
        logging.info("Auto-selected latest ratings file: %s", input_path)
    else:
        input_path = args.input

    data = load_json(input_path)
    model_config = derive_model_config(data)
    if not model_config:
        raise ValueError("The ratings file does not contain any model data")
    model_config = select_model_config(model_config, args.providers)
    logging.info("Rendering results for providers: %s", ", ".join(model_config))

    stats = gather_ratings(data, model_config)

    timestamp = utc_now_timestamp()
    if args.output_dir is None:
        output_dir = Path("results") / "analysis" / timestamp
    else:
        output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    summary = compute_summary(stats)
    summary_path = output_dir / "summary.json"
    save_json(summary_path, {
        "generated_at": timestamp,
        "source_ratings": str(input_path),
        "summary": summary,
    })
    logging.info("Wrote summary statistics to %s", summary_path)

    for model_key, ratings in stats.items():
        plot_model_boxplot(model_key, ratings, output_dir, args.image_format, args.dpi)

    plot_ratio_chart(summary, output_dir, args.image_format, args.dpi)
    logging.info("Result artefacts available in %s", output_dir)


if __name__ == "__main__":
    main()
