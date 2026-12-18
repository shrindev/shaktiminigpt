"""Stage 1: Causal Language Model Pretraining for Shakti Mini GPT."""

import argparse
import math
import time
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from model import ShaktiMiniGPT, get_config
from tokenizer import ByteBPETokenizer


class TokenBlockDataset(Dataset):
    """Fixed-length causal LM token blocks."""

    def __init__(self, tokens: np.ndarray, seq_len: int, stride: int | None = None) -> None:
        self.tokens = tokens
        self.seq_len = seq_len
        self.stride = stride or max(1, seq_len // 2)
        if len(tokens) <= seq_len + 1:
            raise ValueError(f"Corpus too small ({len(tokens)} tokens) for seq_len={seq_len}")
        self.starts = list(range(0, len(tokens) - seq_len - 1, self.stride))

    def __len__(self) -> int:
        return len(self.starts)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        s = self.starts[idx]
        chunk = self.tokens[s : s + self.seq_len + 1]
        x = torch.from_numpy(chunk[:-1].astype(np.int64))
        y = torch.from_numpy(chunk[1:].astype(np.int64))
        return x, y


def get_lr(step: int, total_steps: int, warmup_steps: int, max_lr: float, min_lr: float) -> float:
    if step < warmup_steps:
        return max_lr * (step + 1) / max(1, warmup_steps)
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    progress = min(max(progress, 0.0), 1.0)
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


@torch.no_grad()
def evaluate(model: ShaktiMiniGPT, loader: DataLoader, device: torch.device, max_batches: int = 20) -> float:
    model.eval()
    total_loss = 0.0
    n = 0
    for i, (x, y) in enumerate(loader):
        if i >= max_batches:
            break
        x, y = x.to(device), y.to(device)
        _, loss, _ = model(x, targets=y)
        total_loss += float(loss.item())
        n += 1
    model.train()
    return total_loss / max(1, n)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 1: Pretrain Shakti Mini GPT from scratch.")
    parser.add_argument("--config", default="mini", choices=["mini", "v1_25m"])
    parser.add_argument("--corpus", default="data/pretrain_corpus.txt")
    parser.add_argument("--tokenizer", default="tokenizer/tokenizer.json")
    parser.add_argument("--out", default="checkpoints/pretrain_mini.pt")
    parser.add_argument("--seq-len", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--min-lr", type=float, default=1.5e-4)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--eval-every", type=int, default=50)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) or args.device == "cuda" else "cpu")
    tokenizer = ByteBPETokenizer.load(args.tokenizer)

    overrides = {"vocab_size": tokenizer.vocab_size}
    if args.seq_len is not None:
        overrides["max_seq_len"] = args.seq_len
    cfg = get_config(args.config, **overrides)

    text = Path(args.corpus).read_text(encoding="utf-8")
    token_ids = np.array(tokenizer.encode(text), dtype=np.int32)
    split = int(len(token_ids) * 0.9)
    train_tokens, val_tokens = token_ids[:split], token_ids[split:]

    seq_len = min(cfg.max_seq_len, 128 if args.config == "mini" and args.seq_len is None else cfg.max_seq_len)
    train_ds = TokenBlockDataset(train_tokens, seq_len=seq_len, stride=max(16, seq_len // 2))
    val_ds = TokenBlockDataset(val_tokens, seq_len=seq_len, stride=seq_len)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, drop_last=False)

    model = ShaktiMiniGPT(cfg).to(device)
    print(
        f"[Pretrain] config={cfg.name} | params={model.count_parameters():,} | "
        f"vocab={cfg.vocab_size} | seq_len={seq_len} | tokens={len(token_ids):,} | device={device}"
    )

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=args.weight_decay
    )
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    warmup_steps = max(5, int(0.1 * args.steps))
    init_val = evaluate(model, val_loader, device)
    print(f"[Pretrain] step 0 | init_val_loss={init_val:.4f}")

    best_val = init_val
    start_train_loss = None
    last_train_loss = init_val
    t0 = time.time()

    train_iter = iter(train_loader)
    model.train()
    for step in range(1, args.steps + 1):
        try:
            x, y = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            x, y = next(train_iter)

        lr = get_lr(step - 1, args.steps, warmup_steps, args.lr, args.min_lr)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        x, y = x.to(device), y.to(device)
        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16):
            _, loss, _ = model(x, targets=y)

        if use_amp:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()

        loss_val = float(loss.item())
        if start_train_loss is None:
            start_train_loss = loss_val
        last_train_loss = loss_val

        if step == 1 or step % args.eval_every == 0 or step == args.steps:
            val_loss = evaluate(model, val_loader, device)
            elapsed = time.time() - t0
            print(
                f"[Pretrain] step {step:4d}/{args.steps} | train_loss={loss_val:.4f} | "
                f"val_loss={val_loss:.4f} | lr={lr:.2e} | {elapsed:.1f}s"
            )
            if val_loss <= best_val:
                best_val = val_loss
                out_path = Path(args.out)
                out_path.parent.mkdir(parents=True, exist_ok=True)
                torch.save(
                    {
                        "stage": "pretrain",
                        "config": cfg.to_dict(),
                        "model_state": model.state_dict(),
                        "metrics": {
                            "start_train_loss": start_train_loss,
                            "end_train_loss": last_train_loss,
                            "init_val_loss": init_val,
                            "best_val_loss": best_val,
                            "steps": step,
                        },
                    },
                    out_path,
                )

    print(
        f"[Pretrain DONE] train_loss: {start_train_loss:.4f} -> {last_train_loss:.4f} | "
        f"val_loss: {init_val:.4f} -> {best_val:.4f} | saved={args.out}"
    )


if __name__ == "__main__":
    main()
