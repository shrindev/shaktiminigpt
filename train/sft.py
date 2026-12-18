"""Stage 2: Supervised Fine-Tuning (SFT) with assistant-only loss masking."""

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import List, Tuple

import torch
from torch.utils.data import Dataset, DataLoader

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from model import ShaktiConfig, ShaktiMiniGPT
from tokenizer import ByteBPETokenizer


class SFTDataset(Dataset):
    """Formats <|user|>prompt<|end|><|goddess|>response<|end|> and masks prompt tokens with -100."""

    def __init__(
        self,
        rows: List[dict],
        tokenizer: ByteBPETokenizer,
        max_seq_len: int,
    ) -> None:
        self.samples: List[Tuple[List[int], List[int]]] = []
        self.pad_id = tokenizer.pad_id

        for row in rows:
            prompt_str = f"<|user|>{row['prompt'].strip()}<|end|><|goddess|>"
            resp_str = f"{row['response'].strip()}<|end|>"

            prompt_ids = tokenizer.encode(prompt_str, add_bos=True)
            resp_ids = tokenizer.encode(resp_str)

            full_ids = prompt_ids + resp_ids
            # Causal shift: input = full[:-1], target = full[1:]
            # Mask every target position corresponding to prompt tokens with -100
            if len(full_ids) > max_seq_len + 1:
                full_ids = full_ids[: max_seq_len + 1]

            inp = full_ids[:-1]
            tgt = full_ids[1:]

            # Prompt occupies full_ids[0 : len(prompt_ids)].
            # In shifted tgt (index j predicts full_ids[j + 1]),
            # positions j < len(prompt_ids) - 1 predict prompt tokens -> mask with -100.
            mask_upto = max(0, len(prompt_ids) - 1)
            masked_tgt = [-100 if j < mask_upto else tok for j, tok in enumerate(tgt)]

            if any(t != -100 for t in masked_tgt):
                self.samples.append((inp, masked_tgt))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[List[int], List[int]]:
        return self.samples[idx]


def collate_sft(batch: List[Tuple[List[int], List[int]]], pad_id: int) -> Tuple[torch.Tensor, torch.Tensor]:
    max_len = max(len(x) for x, _ in batch)
    xs = []
    ys = []
    for inp, tgt in batch:
        pad_n = max_len - len(inp)
        xs.append(inp + [pad_id] * pad_n)
        ys.append(tgt + [-100] * pad_n)
    return torch.tensor(xs, dtype=torch.long), torch.tensor(ys, dtype=torch.long)


@torch.no_grad()
def evaluate(model: ShaktiMiniGPT, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    total_loss = 0.0
    n = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        _, loss, _ = model(x, targets=y, ignore_index=-100)
        total_loss += float(loss.item())
        n += 1
    model.train()
    return total_loss / max(1, n)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2: SFT on Goddess Q&A dataset.")
    parser.add_argument("--checkpoint", default="checkpoints/pretrain_mini.pt")
    parser.add_argument("--data", default="data/sft_goddess.jsonl")
    parser.add_argument("--tokenizer", default="tokenizer/tokenizer.json")
    parser.add_argument("--out", default="checkpoints/sft_mini.pt")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) or args.device == "cuda" else "cpu")

    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    cfg = ShaktiConfig.from_dict(ckpt["config"])
    tokenizer = ByteBPETokenizer.load(args.tokenizer)

    model = ShaktiMiniGPT(cfg).to(device)
    model.load_state_dict(ckpt["model_state"])

    rows = [json.loads(line) for line in Path(args.data).read_text(encoding="utf-8").splitlines() if line.strip()]
    random.shuffle(rows)
    split = max(1, int(len(rows) * 0.9))
    train_rows, val_rows = rows[:split], rows[split:]

    train_ds = SFTDataset(train_rows, tokenizer, max_seq_len=cfg.max_seq_len)
    val_ds = SFTDataset(val_rows, tokenizer, max_seq_len=cfg.max_seq_len)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=lambda b: collate_sft(b, tokenizer.pad_id),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=lambda b: collate_sft(b, tokenizer.pad_id),
    )

    init_val = evaluate(model, val_loader, device)
    print(
        f"[SFT] loaded={args.checkpoint} | train={len(train_ds)} | val={len(val_ds)} | "
        f"init_val_loss={init_val:.4f} | device={device}"
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.02)
    total_steps = args.epochs * max(1, len(train_loader))
    step = 0
    start_train_loss = None
    last_train_loss = init_val
    best_val = init_val
    t0 = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        ep_loss = 0.0
        n_batches = 0
        for x, y in train_loader:
            step += 1
            progress = step / max(1, total_steps)
            lr = args.lr * 0.1 + 0.5 * (args.lr * 0.9) * (1.0 + math.cos(math.pi * progress))
            for pg in optimizer.param_groups:
                pg["lr"] = lr

            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            _, loss, _ = model(x, targets=y, ignore_index=-100)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()

            lv = float(loss.item())
            if start_train_loss is None:
                start_train_loss = lv
            ep_loss += lv
            n_batches += 1

        avg_train = ep_loss / max(1, n_batches)
        last_train_loss = avg_train
        val_loss = evaluate(model, val_loader, device)
        print(
            f"[SFT] epoch {epoch:2d}/{args.epochs} | train_loss={avg_train:.4f} | "
            f"val_loss={val_loss:.4f} | {time.time() - t0:.1f}s"
        )
        if val_loss <= best_val or epoch == args.epochs:
            if val_loss < best_val:
                best_val = val_loss
            out_path = Path(args.out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "stage": "sft",
                    "config": cfg.to_dict(),
                    "model_state": model.state_dict(),
                    "metrics": {
                        "start_train_loss": start_train_loss,
                        "end_train_loss": last_train_loss,
                        "init_val_loss": init_val,
                        "final_val_loss": val_loss,
                        "best_val_loss": best_val,
                        "epochs": epoch,
                    },
                },
                out_path,
            )

    print(
        f"[SFT DONE] train_loss: {start_train_loss:.4f} -> {last_train_loss:.4f} | "
        f"val_loss: {init_val:.4f} -> {best_val:.4f} | saved={args.out}"
    )


if __name__ == "__main__":
    main()
