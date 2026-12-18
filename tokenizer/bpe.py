import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple


SPECIAL_TOKENS: List[str] = [
    "<|pad|>",
    "<|bos|>",
    "<|eos|>",
    "<|user|>",
    "<|goddess|>",
    "<|end|>",
]

# Pre-tokenization pattern: keeps leading space attached to words (GPT-2 style),
# separates numbers, punctuation, and newlines cleanly.
PRETOKEN_RE = re.compile(
    r""" ?[A-Za-z]+| ?[0-9]+| ?[^sA-Za-z0-9]+|s+(?!S)|s+"""
)


class ByteBPETokenizer:
    """From-scratch Byte-Level BPE Tokenizer with special tokens and JSON persistence."""

    def __init__(self, special_tokens: Optional[List[str]] = None) -> None:
        self.special_tokens: List[str] = list(special_tokens or SPECIAL_TOKENS)
        self.special_to_id: Dict[str, int] = {tok: i for i, tok in enumerate(self.special_tokens)}
        self.id_to_special: Dict[int, str] = {i: tok for i, tok in enumerate(self.special_tokens)}
        self.byte_offset: int = len(self.special_tokens)

        # Merges: list of ((tok_a, tok_b), new_id) in learned order
        self.merges: List[Tuple[Tuple[int, int], int]] = []
        self.merge_ranks: Dict[Tuple[int, int], int] = {}
        self.merge_map: Dict[Tuple[int, int], int] = {}

        # Token ID -> raw bytes (for non-special tokens)
        self.id_to_bytes: Dict[int, bytes] = {
            self.byte_offset + b: bytes([b]) for b in range(256)
        }
        self._build_special_regex()

    def _build_special_regex(self) -> None:
        escaped = [re.escape(tok) for tok in sorted(self.special_tokens, key=len, reverse=True)]
        self._special_re = re.compile("(" + "|".join(escaped) + ")")

    @property
    def vocab_size(self) -> int:
        return self.byte_offset + 256 + len(self.merges)

    @property
    def pad_id(self) -> int:
        return self.special_to_id["<|pad|>"]

    @property
    def bos_id(self) -> int:
        return self.special_to_id["<|bos|>"]

    @property
    def eos_id(self) -> int:
        return self.special_to_id["<|eos|>"]

    @property
    def user_id(self) -> int:
        return self.special_to_id["<|user|>"]

    @property
    def goddess_id(self) -> int:
        return self.special_to_id["<|goddess|>"]

    @property
    def end_id(self) -> int:
        return self.special_to_id["<|end|>"]

    def train(
        self,
        texts: Iterable[str],
        vocab_size: int = 2048,
        min_frequency: int = 2,
        max_unique_pieces: int = 60000,
        verbose: bool = True,
    ) -> None:
        """Train byte-level BPE merges from an iterable of text documents."""
        base_vocab = self.byte_offset + 256
        if vocab_size < base_vocab:
            raise ValueError(f"vocab_size must be >= {base_vocab}, got {vocab_size}")
        num_merges = vocab_size - base_vocab

        # Count pre-tokenized pieces (stripping special tokens before counting)
        piece_counts: Counter[bytes] = Counter()
        for text in texts:
            for chunk in self._special_re.split(text):
                if not chunk or chunk in self.special_to_id:
                    continue
                for piece in PRETOKEN_RE.findall(chunk):
                    piece_counts[piece.encode("utf-8")] += 1

        if len(piece_counts) > max_unique_pieces:
            piece_counts = Counter(dict(piece_counts.most_common(max_unique_pieces)))

        # Represent each unique piece as a list of token IDs and track pair frequencies incrementally
        words: List[List[int]] = []
        freqs: List[int] = []
        for raw_bytes, count in piece_counts.items():
            ids = [self.byte_offset + b for b in raw_bytes]
            if len(ids) >= 2:
                words.append(ids)
                freqs.append(count)

        pair_counts: Dict[Tuple[int, int], int] = defaultdict(int)
        pair_to_words: Dict[Tuple[int, int], set] = defaultdict(set)
        for idx, seq in enumerate(words):
            f = freqs[idx]
            for j in range(len(seq) - 1):
                pair = (seq[j], seq[j + 1])
                pair_counts[pair] += f
                pair_to_words[pair].add(idx)

        self.merges = []
        self.merge_ranks = {}
        self.merge_map = {}
        self.id_to_bytes = {self.byte_offset + b: bytes([b]) for b in range(256)}

        next_id = base_vocab
        for step in range(num_merges):
            if not pair_counts:
                break
            best_pair, best_freq = max(pair_counts.items(), key=lambda kv: kv[1])
            if best_freq < min_frequency:
                break

            a, b = best_pair
            new_id = next_id
            next_id += 1

            self.merges.append((best_pair, new_id))
            self.merge_ranks[best_pair] = step
            self.merge_map[best_pair] = new_id
            self.id_to_bytes[new_id] = self.id_to_bytes[a] + self.id_to_bytes[b]

            affected_indices = list(pair_to_words.pop(best_pair, ()))
            pair_counts.pop(best_pair, None)

            for w_idx in affected_indices:
                seq = words[w_idx]
                f = freqs[w_idx]
                # Remove old pairs for this word
                for j in range(len(seq) - 1):
                    p = (seq[j], seq[j + 1])
                    if p != best_pair:
                        pair_counts[p] -= f
                        if pair_counts[p] <= 0:
                            pair_counts.pop(p, None)
                            pair_to_words.pop(p, None)
                        else:
                            pair_to_words[p].discard(w_idx)

                # Merge occurrences of best_pair in seq
                new_seq: List[int] = []
                i = 0
                n = len(seq)
                while i < n:
                    if i < n - 1 and seq[i] == a and seq[i + 1] == b:
                        new_seq.append(new_id)
                        i += 2
                    else:
                        new_seq.append(seq[i])
                        i += 1
                words[w_idx] = new_seq

                # Add new pairs for this word
                for j in range(len(new_seq) - 1):
                    p = (new_seq[j], new_seq[j + 1])
                    pair_counts[p] += f
                    pair_to_words[p].add(w_idx)

            if verbose and ((step + 1) % 500 == 0 or step == num_merges - 1):
                print(
                    f"[BPE] merge {step + 1}/{num_merges} | vocab={self.vocab_size} | top_freq={best_freq}"
                )

    def _encode_piece(self, raw_bytes: bytes) -> List[int]:
        ids = [self.byte_offset + b for b in raw_bytes]
        if len(ids) < 2 or not self.merge_ranks:
            return ids

        while len(ids) >= 2:
            best_rank = None
            best_pair = None
            for i in range(len(ids) - 1):
                pair = (ids[i], ids[i + 1])
                rank = self.merge_ranks.get(pair)
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank = rank
                    best_pair = pair
            if best_pair is None:
                break
            merged_id = self.merge_map[best_pair]
            a, b = best_pair
            new_ids: List[int] = []
            i = 0
            n = len(ids)
            while i < n:
                if i < n - 1 and ids[i] == a and ids[i + 1] == b:
                    new_ids.append(merged_id)
                    i += 2
                else:
                    new_ids.append(ids[i])
                    i += 1
            ids = new_ids
        return ids

    def encode(
        self, text: str, add_bos: bool = False, add_eos: bool = False
    ) -> List[int]:
        ids: List[int] = []
        if add_bos:
            ids.append(self.bos_id)

        for chunk in self._special_re.split(text):
            if not chunk:
                continue
            if chunk in self.special_to_id:
                ids.append(self.special_to_id[chunk])
            else:
                for piece in PRETOKEN_RE.findall(chunk):
                    ids.extend(self._encode_piece(piece.encode("utf-8")))

        if add_eos:
            ids.append(self.eos_id)
        return ids

    def decode(self, ids: Iterable[int], skip_special_tokens: bool = False) -> str:
        out_parts: List[str] = []
        byte_buf = bytearray()

        def flush_bytes() -> None:
            if byte_buf:
                out_parts.append(byte_buf.decode("utf-8", errors="replace"))
                byte_buf.clear()

        for idx in ids:
            idx = int(idx)
            if idx in self.id_to_special:
                flush_bytes()
                if not skip_special_tokens:
                    out_parts.append(self.id_to_special[idx])
            elif idx in self.id_to_bytes:
                byte_buf.extend(self.id_to_bytes[idx])

        flush_bytes()
        return "".join(out_parts)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "type": "ShaktiByteBPE",
            "version": 1,
            "special_tokens": self.special_tokens,
            "vocab_size": self.vocab_size,
            "merges": [[a, b, new_id] for (a, b), new_id in self.merges],
        }
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "ByteBPETokenizer":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        tok = cls(special_tokens=payload["special_tokens"])
        for rank, (a, b, new_id) in enumerate(payload["merges"]):
            pair = (int(a), int(b))
            new_id = int(new_id)
            tok.merges.append((pair, new_id))
            tok.merge_ranks[pair] = rank
            tok.merge_map[pair] = new_id
            tok.id_to_bytes[new_id] = tok.id_to_bytes[pair[0]] + tok.id_to_bytes[pair[1]]
        return tok
