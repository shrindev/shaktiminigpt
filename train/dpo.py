"""Stage 3: Direct Preference Optimization (DPO) with policy + frozen reference model."""

import argparse
import copy
import json
import random
import time
from pathlib import Path
from typing import List, Tuple

import torch
import torch.nn.functional as F

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from model import ShaktiConfig, ShaktiMiniGPT
from tokenizer import ByteBPETokenizer


def encode_pair(
    prompt: str,
    completion: str,
    tokenizer: ByteBPETokenizer,
    max_seq_len: int,
) -> Tuple[List[int], List[int]]:
    prompt_ids = tokenizer.encode(f"<|user|>{prompt.strip()}<|end|><|goddess|>", add_bos=True)
    comp_ids = tokenizer.encode(f"{completion.strip()}<|end|>")
    full_ids = (prompt_ids + comp_ids)[: max_seq_len + 1]
    inp = full_ids[:-1]
    tgt = full_ids[1:]
    mask_upto = max(0, len(prompt_ids) - 1)
    masked_tgt = [-100 if j < mask_upto else tok for j, tok in enumerate(tgt)]
    return inp, masked_tgt


def batch_logprobs(
    model: ShaktiMiniGPT,
    pairs: List[Tuple[List[int], List[int]]],
    pad_id: int,
    device: torch.device,
) -> torch.Tensor:
    """Compute sum of log-probabilities over non-masked assistant tokens for each sequence."""
    max_len = max(len(x) for x, _ in pairs)
    xs = []
    ys = []
    for inp, tgt in pairs:
        pad_n = max_len - len(inp)
        xs.append(inp + [pad_id] * pad_n)
        ys.append(tgt + [-100] * pad_n)

    x_t = torch.tensor(xs, dtype=torch.long, device=device)
    y_t = torch.tensor(ys, dtype=torch.long, device=device)

    logits, _, _ = model(x_t)
    log_probs = F.log_softmax(logits, dim=-1)

    mask = (y_t != -100)
    safe_y = torch.where(mask, y_t, torch.zeros_like(y_t))
    token_logps = log_probs.gather(dim=-1, index=safe_y.unsqueeze(-1)).squeeze(-1)
    seq_logps = (token_logps * mask.float()).sum(dim=-1)
    return seq_logps


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 3: Direct Preference Optimization (DPO).")
    parser.add_argument("--checkpoint", default="checkpoints/sft_mini.pt")
    parser.add_argument("--data", default="data/dpo_goddess.jsonl")
    parser.add_argument("--tokenizer", default="tokenizer/tokenizer.json")
    parser.add_argument("--out", default="checkpoints/dpo_mini.pt")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=1e-4)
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

    policy = ShaktiMiniGPT(cfg).to(device)
    policy.load_state_dict(ckpt["model_state"])

    ref_model = copy.deepcopy(policy).to(device)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    rows = [json.loads(line) for line in Path(args.data).read_text(encoding="utf-8").splitlines() if line.strip()]
    encoded = [
        (
            encode_pair(r["prompt"], r["chosen"], tokenizer, cfg.max_seq_len),
            encode_pair(r["prompt"], r["rejected"], tokenizer, cfg.max_seq_len),
        )
        for r in rows
    ]

    print(
        f"[DPO] loaded={args.checkpoint} | pairs={len(encoded)} | beta={args.beta} | "
        f"lr={args.lr} | device={device}"
    )

    optimizer = torch.optim.AdamW(policy.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)
    t0 = time.time()

    first_epoch_loss = None
    last_epoch_loss = None
    first_margin = None
    last_margin = None
    last_acc = 0.0

    for epoch in range(1, args.epochs + 1):
        random.shuffle(encoded)
        policy.train()
        ep_loss = 0.0
        ep_margin = 0.0
        ep_correct = 0
        ep_total = 0
        n_batches = 0

        for i in range(0, len(encoded), args.batch_size):
            batch = encoded[i : i + args.batch_size]
            chosen_batch = [b[0] for b in batch]
            rejected_batch = [b[1] for b in batch]

            optimizer.zero_grad(set_to_none=True)

            pi_chosen = batch_logprobs(policy, chosen_batch, tokenizer.pad_id, device)
            pi_rejected = batch_logprobs(policy, rejected_batch, tokenizer.pad_id, device)

            with torch.no_grad():
                ref_chosen = batch_logprobs(ref_model, chosen_batch, tokenizer.pad_id, device)
                ref_rejected = batch_logprobs(ref_model, rejected_batch, tokenizer.pad_id, device)

            chosen_rewards = args.beta * (pi_chosen - ref_chosen)
            rejected_rewards = args.beta * (pi_rejected - ref_rejected)
            margins = chosen_rewards - rejected_rewards

            loss = -F.logsigmoid(margins).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), args.grad_clip)
            optimizer.step()

            ep_loss += float(loss.item())
            ep_margin += float(margins.mean().item())
            ep_correct += int((margins > 0).sum().item())
            ep_total += len(batch)
            n_batches += 1

        avg_loss = ep_loss / max(1, n_batches)
        avg_margin = ep_margin / max(1, n_batches)
        acc = ep_correct / max(1, ep_total)

        if first_epoch_loss is None:
            first_epoch_loss = avg_loss
            first_margin = avg_margin
        last_epoch_loss = avg_loss
        last_margin = avg_margin
        last_acc = acc

        print(
            f"[DPO] epoch {epoch:2d}/{args.epochs} | dpo_loss={avg_loss:.4f} | "
            f"reward_margin={avg_margin:+.4f} | pref_acc={acc * 100:.1f}% | {time.time() - t0:.1f}s"
        )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "stage": "dpo",
            "config": cfg.to_dict(),
            "model_state": policy.state_dict(),
            "metrics": {
                "start_dpo_loss": first_epoch_loss,
                "end_dpo_loss": last_epoch_loss,
                "start_reward_margin": first_margin,
                "end_reward_margin": last_margin,
                "final_pref_acc": last_acc,
                "beta": args.beta,
                "epochs": args.epochs,
            },
        },
        out_path,
    )
    print(
        f"[DPO DONE] loss: {first_epoch_loss:.4f} -> {last_epoch_loss:.4f} | "
        f"margin: {first_margin:+.4f} -> {last_margin:+.4f} | acc={last_acc * 100:.1f}% | saved={args.out}"
    )


if __name__ == "__main__":
    main()
