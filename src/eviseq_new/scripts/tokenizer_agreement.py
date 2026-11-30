"""How often each encoder tokenizer splits a word exactly where the decoder tokenizer does.

SEAM copies through character offsets, so a tokenizer mismatch between encoder and decoder shows up as
different token boundaries inside words. For every word (a run of letters or digits) in the test sources,
this compares the character positions where each tokenizer cuts the word. A word counts as split the same
way when the encoder's cuts inside it are exactly the decoder's cuts.

Only tokenizers are loaded, so it runs on CPU.
"""
from __future__ import annotations

import argparse
import bisect
import json
import random
import re
import sys
from pathlib import Path
from typing import Any, Sequence

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(Path(__file__).resolve().parent))

from export_samples import source_documents

SHARED = "/workspace/storage-shared/nlp"


def _folders(name: str) -> list[str]:
    return [f"{SHARED}/users/dungdx4/BERT/{name}", f"{SHARED}/dungdx4/BERT/{name}"]


DECODER_FOLDERS = _folders("Qwen3-0.6B")
ENCODER_FOLDERS = {
    "PPLX-Embed": _folders("pplx-embed-v1-0.6b"),
    "Nemotron-Embed": _folders("Nemotron-3-Embed-1B-BF16"),
    "Llama-3.2-1B-Instruct": _folders("Llama-3.2-1B-Instruct"),
}
WORD = re.compile(r"\w+")


def cut_points(text: str, tokenizer: Any) -> list[int]:
    """Sorted character positions where a token starts or ends, with whitespace trimmed off each token."""
    spans = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
    cuts = set()
    for start, end in spans:
        while start < end and text[start].isspace():
            start += 1
        while end > start and text[end - 1].isspace():
            end -= 1
        if start < end:
            cuts.update((start, end))
    return sorted(cuts)


def inner_cuts(cuts: list[int], start: int, end: int) -> tuple[int, ...]:
    """The cuts strictly inside the word [start, end)."""
    return tuple(cuts[bisect.bisect_right(cuts, start):bisect.bisect_left(cuts, end)])


def compare(texts: Sequence[str], decoder: Any, encoders: dict[str, Any]) -> dict[str, Any]:
    words = decoder_pieces = 0
    counts = {name: {"same": 0, "pieces": 0, "multi": 0, "multi_same": 0} for name in encoders}
    for text in texts:
        spans = [match.span() for match in WORD.finditer(text)]
        decoder_cuts = cut_points(text, decoder)
        expected = [inner_cuts(decoder_cuts, start, end) for start, end in spans]
        words += len(spans)
        decoder_pieces += sum(len(cuts) + 1 for cuts in expected)
        for name, tokenizer in encoders.items():
            encoder_cuts = cut_points(text, tokenizer)
            row = counts[name]
            for (start, end), wanted in zip(spans, expected):
                found = inner_cuts(encoder_cuts, start, end)
                same = found == wanted
                row["same"] += same
                row["pieces"] += len(found) + 1
                if found or wanted:  # at least one tokenizer splits this word
                    row["multi"] += 1
                    row["multi_same"] += same
    words_or_one = max(words, 1)
    return {
        "documents": len(texts),
        "words": words,
        "decoder_tokens_per_word": decoder_pieces / words_or_one,
        "encoders": {
            name: {"same_split_pct": 100 * row["same"] / words_or_one,
                   "split_words_pct": 100 * row["multi"] / words_or_one,
                   "same_split_among_split_words_pct": 100 * row["multi_same"] / max(row["multi"], 1),
                   "tokens_per_word": row["pieces"] / words_or_one}
            for name, row in counts.items()
        },
    }


def markdown(source: Path, result: dict[str, Any]) -> str:
    lines = [
        f"{source} ({result['documents']} documents, {result['words']} words); decoder Qwen3-0.6B splits a word "
        f"into {result['decoder_tokens_per_word']:.2f} tokens on average.",
        "",
        "| encoder | words split as the decoder splits them (%) | words that either tokenizer splits (%) "
        "| same split among those words (%) | encoder tokens per word |",
        "|---|---|---|---|---|",
    ]
    lines += [f"| {name} | {row['same_split_pct']:.1f} | {row['split_words_pct']:.1f} "
              f"| {row['same_split_among_split_words_pct']:.1f} | {row['tokens_per_word']:.2f} |"
              for name, row in result["encoders"].items()]
    return "\n".join(lines)


def load_tokenizer(path: str) -> Any:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(path, use_fast=True, trust_remote_code=True)
    if not tokenizer.is_fast:
        raise SystemExit(f"{path} has no fast tokenizer, so it gives no character offsets")
    tokenizer.model_max_length = 10**9  # whole documents are tokenized on purpose; silence the length warning
    return tokenizer


def _first_folder(folders: Sequence[str]) -> str | None:
    return next((folder for folder in folders if Path(folder).is_dir()), None)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="How often encoder tokenizers split words like the decoder's.")
    parser.add_argument("--source", type=Path, default=PACKAGE_ROOT / "datasets/pubmed/test.jsonl")
    parser.add_argument("--decoder", help="decoder tokenizer folder (default: the server's Qwen3-0.6B)")
    parser.add_argument("--encoder", action="append", default=[], metavar="LABEL=PATH",
                        help="encoder tokenizer folder; replaces a default label or adds a new one")
    parser.add_argument("--documents", type=int, default=0, help="sample this many test documents (0 = all)")
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument("--output", type=Path, default=PACKAGE_ROOT / "runs/rebuttal/tokenizer_agreement.md")
    args = parser.parse_args(argv)

    paths = {label: _first_folder(folders) for label, folders in ENCODER_FOLDERS.items()}
    for value in args.encoder:
        label, separator, path = value.partition("=")
        if not separator or not label or not path:
            raise SystemExit(f"--encoder expects LABEL=PATH, got {value!r}")
        paths[label] = path
    decoder_path = args.decoder or _first_folder(DECODER_FOLDERS)
    missing = [label for label, path in paths.items() if not path] + ([] if decoder_path else ["decoder"])
    if missing:
        raise SystemExit(f"Tokenizer folder not found for {', '.join(missing)}; pass --encoder LABEL=PATH or --decoder")
    print(f"decoder tokenizer: {decoder_path}")
    for label, path in paths.items():
        print(f"{label} tokenizer: {path}")

    texts = [document["source"] for document in source_documents(args.source)]
    if 0 < args.documents < len(texts):
        texts = [texts[i] for i in sorted(random.Random(args.seed).sample(range(len(texts)), args.documents))]
    result = compare(texts, load_tokenizer(decoder_path), {label: load_tokenizer(path) for label, path in paths.items()})
    text = markdown(args.source, result)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(text + "\n", encoding="utf-8")
    args.output.with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(text)
    print(f"saved -> {args.output}")


if __name__ == "__main__":
    main()
