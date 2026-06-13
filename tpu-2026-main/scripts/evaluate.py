"""Standalone evaluation of a (LoRA) policy on the GSM8K test set.

Reports three numbers:
  * accuracy           — exact numeric match
  * partial_accuracy   — answer within 10% of ground truth
  * format_accuracy    — fraction of completions whose template parses

Run as:
    python evaluate.py
"""
import argparse
import csv
import json
import os
import time

from tqdm.auto import tqdm
from tunix.generate import sampler as sampler_lib
from tunix.sft.checkpoint_manager import CheckpointManager

from config import (
    GENERATION_CONFIGS,
    MODEL_ID,
    MAX_PROMPT_LENGTH,
    NUM_TEST_BATCHES,
    TEST_DATA_DIR,
    TOTAL_GENERATION_STEPS,
    TRAIN_DATA_DIR,
    TRAIN_FRACTION,
    TRAIN_MICRO_BATCH_SIZE,
    NUM_BATCHES,
    NUM_EPOCHS,
    DATA_SOURCE,
    CKPT_DIR,
)
from data import SYSTEM_PROMPT, TEMPLATE, build_train_val_test
from model import build_mesh, download_weights, load_base_model, get_lora_model, load_tokenizer
from rewards import match_format, match_numbers

DEFAULT_CKPT_ROOT = CKPT_DIR + "actor"


def restore_lora(lora_model, ckpt_root: str, step: int | None) -> int:
    mgr = CheckpointManager(root_directory=ckpt_root)
    n, _ = mgr.maybe_restore(model=lora_model, step=step, restore_only_lora_params=True)
    if n == 0:
        raise RuntimeError(f"No checkpoint found under {ckpt_root}.")
    print(f"Restored LoRA params from step {n}")
    return n


def generate(question, sampler, eos_tokens, temperature=0.7, top_k=50, top_p=0.95, seed=None):
    if isinstance(question, str):
        batch = [TEMPLATE.format(system_prompt=SYSTEM_PROMPT, question=question)]
    else:
        batch = [TEMPLATE.format(system_prompt=SYSTEM_PROMPT, question=q) for q in question]

    out = sampler(
        input_strings=batch,
        max_generation_steps=TOTAL_GENERATION_STEPS,
        temperature=temperature, top_k=top_k, top_p=top_p,
        echo=False, seed=seed, eos_tokens=eos_tokens,
    )
    return out.text[0] if isinstance(question, str) else out.text


def score_response(response, answer):
    extracted = guess.group(1) if (guess := match_numbers.search(response)) is not None else "-1e9"
    is_correct = is_partial = False
    try:
        if float(extracted.strip()) == float(answer.strip()):
            is_correct = True
        ratio = float(extracted.strip()) / float(answer.strip())
        if 0.9 <= ratio <= 1.1:
            is_partial = True
    except Exception:
        pass
    is_format = match_format.search(response) is not None
    return extracted, is_correct, is_partial, is_format


def evaluate(dataset, sampler, eos_tokens, temperature=0.7, top_k=50, top_p=0.95, num_passes=1):
    corr = partially_corr = corr_format = total = 0
    rows = []

    for batch in tqdm(dataset):
        answers = batch["answer"]
        questions = batch["question"]
        per_q = [[] for _ in range(len(questions))]
        for p in range(num_passes):
            responses = generate(questions, sampler, eos_tokens, temperature, top_k, top_p, seed=p)
            for i, r in enumerate(responses):
                per_q[i].append(r)

        for q, responses, ans in zip(questions, per_q, answers):
            got_corr = got_partial = got_format = False
            best_extracted = "-1e9"
            best_response = responses[0] if responses else ""
            for r in responses:
                ext, is_corr, is_partial, is_format = score_response(r, ans)
                got_corr = got_corr or is_corr
                got_partial = got_partial or is_partial
                got_format = got_format or is_format
                if best_extracted == "-1e9" and ext != "-1e9":
                    best_extracted = ext
                    best_response = r
                if is_corr or is_partial:
                    best_extracted = ext
                    best_response = r
                if got_corr and got_partial and got_format:
                    break

            corr += int(got_corr)
            partially_corr += int(got_partial)
            corr_format += int(got_format)
            total += 1
            if total % 10 == 0:
                print(f"===> corr={corr} total={total} acc={corr/total*100:.2f}% "
                      f"partial={partially_corr/total*100:.2f}% fmt={corr_format/total*100:.2f}%")
            rows.append({
                "idx": total,
                "gold": ans.strip(),
                "extracted": best_extracted.strip()[:32],
                "correct": int(got_corr),
                "partial": int(got_partial),
                "format": int(got_format),
                "question": " ".join(q.split())[:180],
                "response": " ".join(best_response.split())[:320],
            })

    return corr, total, corr/total*100, partially_corr/total*100, corr_format/total*100, rows


def write_artifacts(out_prefix, summary, rows):
    os.makedirs(os.path.dirname(out_prefix) or ".", exist_ok=True)
    with open(out_prefix + "_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    with open(out_prefix + "_per_prompt.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {out_prefix}_summary.json and {out_prefix}_per_prompt.csv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="greedy", choices=list(GENERATION_CONFIGS))
    ap.add_argument("--source", default=DATA_SOURCE, choices=["tfds", "kaggle"])
    ap.add_argument("--ckpt-dir", default=DEFAULT_CKPT_ROOT,
                    help="Directory containing per-step checkpoint subdirs")
    ap.add_argument("--step", type=int, default=None,
                    help="Which checkpoint step to restore (default: latest)")
    ap.add_argument("--no-restore", action="store_true",
                    help="Skip checkpoint restore — evaluate the base model only")
    ap.add_argument("--num-passes", type=int, default=1,
                    help="Number of generations per prompt; metrics are pass@num_passes.")
    ap.add_argument("--out", default=None,
                    help="Prefix for *_summary.json and *_per_prompt.csv artifacts.")
    args = ap.parse_args()

    mesh = build_mesh()
    local_path, eos_tokens = download_weights()
    base, cfg = load_base_model(local_path, mesh)
    lora = get_lora_model(base, mesh)
    tokenizer, eos_tokens = load_tokenizer(eos_tokens)

    restored_step = None
    if not args.no_restore:
        restored_step = restore_lora(lora, args.ckpt_dir, args.step)

    _, _, test_ds = build_train_val_test(
        NUM_BATCHES, NUM_TEST_BATCHES, TRAIN_MICRO_BATCH_SIZE, TRAIN_FRACTION,
        NUM_EPOCHS, TRAIN_DATA_DIR, TEST_DATA_DIR, source=args.source,
    )

    eval_model = base if args.no_restore else lora
    sampler = sampler_lib.Sampler(
        transformer=eval_model,
        tokenizer=tokenizer,
        cache_config=sampler_lib.CacheConfig(
            cache_size=MAX_PROMPT_LENGTH + TOTAL_GENERATION_STEPS + 256,
            num_layers=cfg.num_layers,
            num_kv_heads=cfg.num_kv_heads,
            head_dim=cfg.head_dim,
        ),
    )
    n, t, acc, pacc, facc, rows = evaluate(
        test_ds,
        sampler,
        eos_tokens,
        num_passes=args.num_passes,
        **GENERATION_CONFIGS[args.preset],
    )
    if args.out:
        summary = {
            "model": MODEL_ID,
            "policy": "base" if args.no_restore else "lora",
            "ckpt_dir": None if args.no_restore else args.ckpt_dir,
            "restored_step": restored_step,
            "preset": args.preset,
            "source": args.source,
            "num_passes": args.num_passes,
            "n_prompts_requested": NUM_TEST_BATCHES,
            "n_correct": n,
            "n_total": t,
            "accuracy_pct": round(acc, 2),
            "partial_pct": round(pacc, 2),
            "format_pct": round(facc, 2),
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        write_artifacts(args.out, summary, rows)
    print(f"\nFINAL: correct={n}/{t}  acc={acc:.2f}%  partial={pacc:.2f}%  format={facc:.2f}%")


if __name__ == "__main__":
    main()
