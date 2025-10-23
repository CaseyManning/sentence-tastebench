"""Rate sentence variants generated in the previous pipeline step."""
from __future__ import annotations

import argparse
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - optional dependency for convenience
    def load_dotenv(*_args, **_kwargs):
        return False

import prompts
from pipeline import ThreadLocalClientPool, make_model_key, select_model_config, split_model_key
from utils import find_latest_file, load_json, save_json, safe_int, utc_now_timestamp

load_dotenv()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Path to the generation output JSON (default: latest in results/generations)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path for the ratings JSON (default: data/ratings/<timestamp>.json)",
    )
    parser.add_argument(
        "--providers",
        nargs="*",
        default=None,
        help="Subset of providers to rate (defaults to all present in the input file)",
    )
    parser.add_argument(
        "--use-mock",
        action="store_true",
        help="Use mock model clients instead of real API calls",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=10,
        help="Number of sentences to score concurrently",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose logging",
    )
    return parser.parse_args()


def configure_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(level=level, format="%(asctime)s %(levelname)s %(message)s")


def extract_model_config(data: Dict[str, object]) -> Dict[str, List[str]]:
    metadata = data.get("metadata", {}) if isinstance(data, dict) else {}
    model_config = metadata.get("model_config") if isinstance(metadata, dict) else None
    if isinstance(model_config, dict):
        return {provider: list(models) for provider, models in model_config.items()}

    discovered: Dict[str, set[str]] = {}
    for sentence in data.get("sentences", []):
        model_variants = sentence.get("model_variants", {})
        for model_key in model_variants:
            provider, model_name = split_model_key(model_key)
            discovered.setdefault(provider, set()).add(model_name)
    return {provider: sorted(models) for provider, models in discovered.items()}


def parse_rating(raw_response: str) -> int:
    value = safe_int(raw_response)
    if value is None:
        raise ValueError(f"Unable to parse rating from response: {raw_response!r}")
    if value < 1 or value > 100:
        logging.warning("Clamping rating %s to 1-100 range", value)
        value = max(1, min(100, value))
    return value


def score_sentence(client, model_name: str, text: str) -> Dict[str, object]:
    prompt = prompts.rate(text)
    raw_response = client.rate_text(prompt, model_name)
    rating = parse_rating(raw_response)
    return {"text": text, "rating": rating, "raw_response": raw_response}


def rate_variants(
    sentence_record: Dict[str, object],
    model_config: Dict[str, List[str]],
    client_pool: ThreadLocalClientPool,
) -> Dict[str, Dict[str, Dict[str, object]]]:
    results: Dict[str, Dict[str, Dict[str, object]]] = {}
    local_clients = client_pool.clients()
    for provider, model_names in model_config.items():
        client = local_clients[provider]
        for model_name in model_names:
            model_key = make_model_key(provider, model_name)
            variants = sentence_record.get("model_variants", {}).get(model_key)
            if variants is None:
                raise KeyError(f"Missing variants for model {model_key}")
            logging.debug("Scoring model %s", model_key)
            original_text = variants.get("original", sentence_record["original"])
            model_results = {
                "original": score_sentence(client, model_name, original_text),
                "worse": score_sentence(client, model_name, variants["worse"]),
                "better": score_sentence(client, model_name, variants["better"]),
            }
            results[model_key] = model_results
    return results


def build_output(
    data: Dict[str, object],
    model_config: Dict[str, List[str]],
    client_pool: ThreadLocalClientPool,
    concurrency: int,
) -> Dict[str, object]:
    sentences = data.get("sentences", [])
    total = len(sentences)

    def process(idx: int) -> Dict[str, object]:
        sentence_record = sentences[idx]
        logging.info("Rating sentence %d/%d", idx + 1, total)
        model_ratings = rate_variants(sentence_record, model_config, client_pool)
        return {
            "id": sentence_record.get("id", idx),
            "original": sentence_record["original"],
            "model_ratings": model_ratings,
        }

    rated_records: List[Dict[str, object]] = []
    if concurrency <= 1 or total <= 1:
        for idx, sentence_record in enumerate(sentences):
            logging.info("Rating sentence %d/%d", idx + 1, total)
            model_ratings = rate_variants(sentence_record, model_config, client_pool)
            rated_records.append(
                {
                    "id": sentence_record.get("id", idx),
                    "original": sentence_record["original"],
                    "model_ratings": model_ratings,
                }
            )
    else:
        with ThreadPoolExecutor(max_workers=concurrency) as executor:
            futures = [executor.submit(process, idx) for idx in range(total)]
            for future in as_completed(futures):
                rated_records.append(future.result())

    rated_records.sort(key=lambda record: record["id"])
    return {
        "metadata": {
            "created_at": utc_now_timestamp(),
            "sentence_count": len(sentences),
            "model_config": model_config,
        },
        "sentences": rated_records,
    }


def main() -> None:
    args = parse_args()
    configure_logging(args.verbose)

    if args.input is None:
        default_dir = Path("results") / "generations"
        latest_input = find_latest_file(default_dir)
        if latest_input is None:
            raise ValueError(
                "No generation file found. Provide --input or run generate.py first."
            )
        input_path = latest_input
        logging.info("Auto-selected latest generation file: %s", input_path)
    else:
        input_path = args.input

    if args.concurrency < 1:
        raise ValueError("--concurrency must be at least 1")

    data = load_json(input_path)
    model_config = extract_model_config(data)
    if not model_config:
        raise ValueError("No models found in the input file")
    model_config = select_model_config(model_config, args.providers)
    logging.info("Scoring providers: %s", ", ".join(model_config))

    client_pool = ThreadLocalClientPool(model_config, args.use_mock)
    rated = build_output(data, model_config, client_pool, args.concurrency)
    rated["metadata"].update(
        {
            "source_generation": str(input_path),
            "use_mock": args.use_mock,
            "providers": list(model_config.keys()),
            "concurrency": args.concurrency,
        }
    )

    if args.output is None:
        output_path = Path("results") / "ratings" / f"{utc_now_timestamp()}.json"
    else:
        output_path = args.output

    save_json(output_path, rated)
    logging.info("Saved ratings for %d sentences to %s", rated["metadata"]["sentence_count"], output_path)


if __name__ == "__main__":
    main()
