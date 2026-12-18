import argparse
import json
from pathlib import Path
from typing import List

from .bpe import ByteBPETokenizer


def collect_texts(input_paths: List[Path], sft_path: Path | None = None) -> List[str]:
    texts: List[str] = []
    for p in input_paths:
        if p.exists():
            texts.append(p.read_text(encoding="utf-8"))
    if sft_path and sft_path.exists():
        for line in sft_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            texts.append(f"{row['prompt']}\n{row['response']}")
    return texts


def main() -> None:
    parser = argparse.ArgumentParser(description="Train from-scratch Byte-Level BPE tokenizer.")
    parser.add_argument(
        "--input",
        nargs="+",
        default=["data/pretrain_corpus.txt"],
        help="Input text files for tokenizer training.",
    )
    parser.add_argument(
        "--sft",
        default="data/sft_goddess.jsonl",
        help="Optional SFT JSONL file to include domain vocabulary.",
    )
    parser.add_argument("--vocab-size", type=int, default=2048, help="Target vocabulary size.")
    parser.add_argument("--min-freq", type=int, default=2, help="Minimum pair frequency.")
    parser.add_argument(
        "--output",
        default="tokenizer/tokenizer.json",
        help="Output JSON path for trained tokenizer.",
    )
    args = parser.parse_args()

    texts = collect_texts([Path(p) for p in args.input], Path(args.sft) if args.sft else None)
    if not texts:
        raise RuntimeError("No input texts found to train tokenizer.")

    tokenizer = ByteBPETokenizer()
    tokenizer.train(texts, vocab_size=args.vocab_size, min_frequency=args.min_freq, verbose=True)
    tokenizer.save(args.output)
    print(f"Saved tokenizer to {args.output} (final vocab_size={tokenizer.vocab_size})")

    sample = "<|user|>How should I guard my chin in boxing?<|end|><|goddess|>Keep your chin tucked and hands high.<|end|>"
    encoded = tokenizer.encode(sample)
    decoded = tokenizer.decode(encoded)
    assert decoded == sample, f"Roundtrip mismatch: {decoded!r} != {sample!r}"
    print(f"Roundtrip check PASSED ({len(sample)} chars -> {len(encoded)} tokens)")


if __name__ == "__main__":
    main()
