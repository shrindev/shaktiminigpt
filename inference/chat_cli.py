"""Interactive and single-prompt offline CLI chat for Shakti Mini GPT."""

import argparse
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from model import ShaktiConfig, ShaktiMiniGPT
from tokenizer import ByteBPETokenizer


def load_engine(checkpoint_path: str, tokenizer_path: str, device_str: str = "cpu"):
    device = torch.device(
        "cuda" if (device_str == "auto" and torch.cuda.is_available()) or device_str == "cuda" else "cpu"
    )
    tokenizer = ByteBPETokenizer.load(tokenizer_path)
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    cfg = ShaktiConfig.from_dict(ckpt["config"])
    model = ShaktiMiniGPT(cfg).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, tokenizer, cfg, device, ckpt.get("stage", "unknown")


def generate_reply(
    model: ShaktiMiniGPT,
    tokenizer: ByteBPETokenizer,
    device: torch.device,
    user_message: str,
    max_new_tokens: int = 120,
    temperature: float = 0.65,
    top_k: int = 40,
    top_p: float = 0.9,
) -> tuple[str, int, float]:
    t0 = time.time()
    prompt_str = f"<|user|>{user_message.strip()}<|end|><|goddess|>"
    prompt_ids = tokenizer.encode(prompt_str, add_bos=True)
    inp = torch.tensor([prompt_ids], dtype=torch.long, device=device)

    out_ids = model.generate(
        inp,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        repetition_penalty=1.12,
        stop_token_ids=[tokenizer.end_id, tokenizer.eos_id],
    )[0].tolist()

    gen_ids = out_ids[len(prompt_ids) :]
    # Stop cleanly before any trailing special stop token
    cleaned_ids = []
    for tid in gen_ids:
        if tid in (tokenizer.end_id, tokenizer.eos_id, tokenizer.user_id):
            break
        cleaned_ids.append(tid)

    reply = tokenizer.decode(cleaned_ids, skip_special_tokens=True).strip()
    latency_ms = (time.time() - t0) * 1000.0
    return reply, len(cleaned_ids), latency_ms


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline CLI chat for Shakti Mini GPT.")
    parser.add_argument("--checkpoint", default="checkpoints/dpo_mini.pt")
    parser.add_argument("--tokenizer", default="tokenizer/tokenizer.json")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda", "auto"])
    parser.add_argument("--prompt", default=None, help="Single prompt for non-interactive mode.")
    parser.add_argument("--max-tokens", type=int, default=120)
    parser.add_argument("--temperature", type=float, default=0.65)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--top-p", type=float, default=0.9)
    args = parser.parse_args()

    model, tokenizer, cfg, device, stage = load_engine(args.checkpoint, args.tokenizer, args.device)
    print(
        f"Shakti Mini GPT loaded | config={cfg.name} | stage={stage} | "
        f"params={model.count_parameters():,} | device={device}"
    )

    if args.prompt is not None:
        reply, n_tok, ms = generate_reply(
            model, tokenizer, device, args.prompt,
            max_new_tokens=args.max_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
        )
        print(f"\n[User] {args.prompt}")
        print(f"[Shakti Goddess] {reply}")
        print(f"({n_tok} tokens in {ms:.0f} ms)")
        return

    print("Type your question (or 'quit' / 'exit' to leave).\n")
    while True:
        try:
            user_text = input("You > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nStay disciplined, warrior.")
            break
        if not user_text:
            continue
        if user_text.lower() in {"quit", "exit", "q"}:
            print("Stay disciplined, warrior.")
            break
        reply, n_tok, ms = generate_reply(
            model, tokenizer, device, user_text,
            max_new_tokens=args.max_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
        )
        print(f"\nShakti Goddess > {reply}\n  [{n_tok} tok | {ms:.0f} ms]\n")


if __name__ == "__main__":
    main()
