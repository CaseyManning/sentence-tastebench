"""Generate better and worse sentence variants for each model."""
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
from pipeline import ThreadLocalClientPool, make_model_key, select_model_config
from utils import read_corpus, save_json, utc_now_timestamp

load_dotenv()

DEFAULT_MODEL_CONFIG = {
    "openai": [
        "gpt-5-2025-08-07",
        "gpt-5-mini-2025-08-07",
        "gpt-4.1-2025-04-14",
        "o3-2025-04-16",
    ],
    "anthropic": [
        "claude-3-7-sonnet-20250219",
        "claude-opus-4-20250514",
        "claude-opus-4-1-20250805",
        "claude-sonnet-4-20250514",
        "claude-sonnet-4-5-20250929",
        "claude-haiku-4-5-20251001",
    ],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=Path("corpus.txt"), help="Path to the source corpus")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path for the output JSON file (default: data/generation/<timestamp>.json)",
    )
    parser.add_argument("--min-words", type=int, default=6, help="Minimum number of words for a sentence to qualify")
    parser.add_argument("--limit", type=int, default=None, help="Optional cap on the number of sentences processed")
    parser.add_argument(
        "--use-mock",
        action="store_true",
        help="Use a deterministic mock model client instead of making API calls",
    )
    parser.add_argument(
        "--providers",
        nargs="*",
        default=None,
        help="Subset of providers to run (defaults to all in the model config)",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=10,
        help="Number of sentences to process concurrently",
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


def generate_variants(sentence: str, models: Dict[str, List[str]], clients) -> Dict[str, Dict[str, str]]:
    generations = {}
    for provider, model_names in models.items():
        client = clients[provider]
        for model_name in model_names:
            key = make_model_key(provider, model_name)
            bad_prompt = prompts.generate_bad(sentence)
            good_prompt = prompts.generate_good(sentence)
            try:
                logging.debug("Generating worse sentence for %s", key)
                worse_sentence = client.generate_text(bad_prompt, model_name)
                logging.debug("Generating better sentence for %s", key)
                better_sentence = client.generate_text(good_prompt, model_name)
            except Exception as exc:  # pragma: no cover - surfaced to CLI
                raise RuntimeError(f"Failed to generate text for {key}") from exc
            generations[key] = {
                "worse": worse_sentence,
                "better": better_sentence,
            }
    return generations


def build_output(
    sentences: List[str],
    models: Dict[str, List[str]],
    client_pool: ThreadLocalClientPool,
    concurrency: int,
) -> Dict[str, object]:
    total = len(sentences)

    def process(idx: int) -> Dict[str, object]:
        sentence = sentences[idx]
        logging.info("Processing sentence %d/%d", idx + 1, total)
        local_clients = client_pool.clients()
        model_outputs = generate_variants(sentence, models, local_clients)
        return {
            "id": idx,
            "original": sentence,
            "model_variants": model_outputs,
        }

    records: List[Dict[str, object]] = []
    if concurrency <= 1 or total <= 1:
        local_clients = client_pool.clients()
        for idx in range(total):
            sentence = sentences[idx]
            logging.info("Processing sentence %d/%d", idx + 1, total)
            model_outputs = generate_variants(sentence, models, local_clients)
            records.append(
                {
                    "id": idx,
                    "original": sentence,
                    "model_variants": model_outputs,
                }
            )
    else:
        with ThreadPoolExecutor(max_workers=concurrency) as executor:
            futures = [executor.submit(process, idx) for idx in range(total)]
            for future in as_completed(futures):
                records.append(future.result())

    records.sort(key=lambda record: record["id"])

    return {
        "metadata": {
            "created_at": utc_now_timestamp(),
            "sentence_count": len(sentences),
            "providers": list(models.keys()),
        },
        "sentences": records,
    }


def main() -> None:
    args = parse_args()
    configure_logging(args.verbose)

    if args.min_words < 1:
        raise ValueError("--min-words must be positive")

    if args.concurrency < 1:
        raise ValueError("--concurrency must be at least 1")

    model_config = select_model_config(DEFAULT_MODEL_CONFIG, args.providers)
    logging.info("Selected providers: %s", ", ".join(model_config))

    sentences = read_corpus(args.corpus, min_words=args.min_words, limit=args.limit)
    if not sentences:
        raise ValueError("No sentences qualified from the corpus. Adjust --min-words or corpus content.")

    client_pool = ThreadLocalClientPool(model_config, args.use_mock)

    data = build_output(sentences, model_config, client_pool, args.concurrency)
    data["metadata"].update(
        {
            "source_corpus": str(args.corpus),
            "min_words": args.min_words,
            "limit": args.limit,
            "use_mock": args.use_mock,
            "model_config": model_config,
            "concurrency": args.concurrency,
        }
    )

    if args.output is None:
        output_path = Path("results") / "generations" / f"{utc_now_timestamp()}.json"
    else:
        output_path = args.output

    save_json(output_path, data)
    logging.info("Generation complete. Saved %d sentences to %s", len(sentences), output_path)


if __name__ == "__main__":
    main()
