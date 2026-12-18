"""Task 10-11: LoRA fine-tuning of gemma-3-1b-it on the cleaned training set. Needs a GPU.

Design choices (see README for the reasoning):
  - LoRA r=16, alpha=32, dropout 0.05 on all attention + MLP projections (~13M trainable params, ~1.3%).
  - Loss only on the answer tokens (the JSON + <end_of_turn>); prompt tokens are masked with -100,
    so the model is not trained to reproduce the instruction or the sentence.
  - Precision: T4 has no bf16; Gemma 3 was trained in bf16 and is reported to overflow in fp16.
    A 1B model is only ~4 GB in fp32, so we train in plain fp32 by default (--dtype fp16 to try mixed precision).
  - Memory (first smoke test went OOM on a 15 GB T4 at batch 8 x 320 tokens, both fp32 and fp16):
      * Gemma 3's vocabulary is 262k tokens, so full logits for one batch are ~2.7 GB in fp32 and the
        cross-entropy holds several copies. The loss only covers answer tokens, so lm_head is run only
        on the positions that predict an answer token (AnswerOnlyLossTrainer). Same loss value.
      * Activations of 26 layers at 8 x 320 tokens were ~11-14 GB -> gradient checkpointing (on by default).
      * group_by_length batches sentences of similar length (less padding); its first batch is the
        longest one, so an OOM shows up at step 1, not halfway through.
  - Prompt = the zero-shot prompt from src/prompt.py, identical to the baseline's.
  - Checkpoints every --save-steps; the best one is picked later on validation F1 (src/select_checkpoint.py),
    never on test.

Example
  python src/train.py --train data/processed/train_filtered.jsonl --val data/processed/val_select.jsonl \
      --out runs/filtered_s42 --seed 42
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")   # before torch touches CUDA

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import (AutoModelForCausalLM, AutoTokenizer, Trainer, TrainerCallback,
                          TrainingArguments, set_seed)

from prompt import build_messages


def read_jsonl(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def encode(tok, rec: dict, max_len: int) -> dict | None:
    """Prompt + answer -> input_ids, labels (prompt masked). None if longer than max_len."""
    msgs = build_messages(rec["sentence"], shots=0)
    prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    full = tok.apply_chat_template(msgs + [{"role": "assistant", "content": rec["output"]}], tokenize=False)
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    f_ids = tok(full, add_special_tokens=False)["input_ids"]
    assert f_ids[:len(p_ids)] == p_ids, "chat template changed the prompt prefix"
    if len(f_ids) > max_len:
        return None
    return {"input_ids": f_ids, "labels": [-100] * len(p_ids) + f_ids[len(p_ids):]}


class Collator:
    def __init__(self, pad_id: int):
        self.pad_id = pad_id

    def __call__(self, batch: list[dict]) -> dict:
        n = max(len(b["input_ids"]) for b in batch)
        ids = [b["input_ids"] + [self.pad_id] * (n - len(b["input_ids"])) for b in batch]
        lab = [b["labels"] + [-100] * (n - len(b["labels"])) for b in batch]
        att = [[1] * len(b["input_ids"]) + [0] * (n - len(b["input_ids"])) for b in batch]
        return {"input_ids": torch.tensor(ids), "labels": torch.tensor(lab), "attention_mask": torch.tensor(att)}


class AnswerOnlyLossTrainer(Trainer):
    """Causal-LM loss where lm_head runs only on positions whose next token is an answer token.

    Mathematically the same loss as the model's own (token-level mean cross-entropy over labels != -100),
    but the (tokens x 262k) logits tensor shrinks from every position to the ~20-40% that are answer tokens.
    """

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        lm = self.accelerator.unwrap_model(model).get_base_model()   # Gemma3ForCausalLM, LoRA layers inside
        # Calling the inner model skips accelerate's autocast wrapper on forward(), so apply it here.
        with torch.autocast("cuda", dtype=torch.float16, enabled=self.args.fp16):
            hidden = lm.model(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"],
                              use_cache=False).last_hidden_state
        target = inputs["labels"][:, 1:]
        keep = target != -100
        logits = lm.lm_head(hidden[:, :-1][keep].float())            # (n_answer_tokens, vocab), fp32
        cap = lm.config.final_logit_softcapping
        if cap is not None:
            logits = torch.tanh(logits / cap) * cap
        loss = F.cross_entropy(logits, target[keep], reduction="sum")
        # With gradient accumulation the Trainer passes the token count of the whole accumulated batch
        # (and then does not divide by the number of micro-batches itself); at eval it passes nothing.
        denom = num_items_in_batch if num_items_in_batch is not None else keep.sum()
        loss = loss / torch.as_tensor(denom, device=loss.device, dtype=loss.dtype)
        return (loss, {"loss": loss}) if return_outputs else loss


class NanGuard(TrainerCallback):
    """Stop early if the loss becomes NaN/inf (what fp16 overflow looks like)."""
    def on_log(self, args, state, control, logs=None, **kw):
        loss = (logs or {}).get("loss")
        if loss is not None and not torch.isfinite(torch.tensor(loss)):
            print(f"!! non-finite loss {loss} at step {state.global_step}; stopping")
            control.should_training_stop = True


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="unsloth/gemma-3-1b-it")
    ap.add_argument("--train", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dtype", default="fp32", choices=["fp32", "fp16"])
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--max-steps", type=int, default=-1, help="for smoke tests")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--max-len", type=int, default=320)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--save-steps", type=int, default=150)
    ap.add_argument("--limit", type=int, default=None, help="use only the first N training rows")
    ap.add_argument("--no-grad-ckpt", action="store_true", help="disable gradient checkpointing")
    ap.add_argument("--no-group-by-length", action="store_true")
    a = ap.parse_args()

    set_seed(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(a.model)
    train_recs = read_jsonl(a.train)[: a.limit]
    val_recs = read_jsonl(a.val)
    train_ds = [x for x in (encode(tok, r, a.max_len) for r in train_recs) if x]
    val_ds = [x for x in (encode(tok, r, a.max_len) for r in val_recs) if x]
    n_dropped = len(train_recs) - len(train_ds)
    lens = sorted(len(x["input_ids"]) for x in train_ds)
    print(f"train {len(train_ds)} (dropped {n_dropped} > {a.max_len} tokens), val {len(val_ds)}, "
          f"tokens/example median {lens[len(lens) // 2]} max {lens[-1]}, total {sum(lens):,}")

    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32, attn_implementation="eager")
    model.config.use_cache = False
    lora = LoraConfig(r=a.lora_r, lora_alpha=a.lora_alpha, lora_dropout=a.lora_dropout, bias="none",
                      task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, lora)
    trainable, total = model.get_nb_trainable_parameters()
    print(f"trainable params {trainable:,} / {total:,} ({100 * trainable / total:.2f}%)")

    args = TrainingArguments(
        output_dir=str(out), seed=a.seed, data_seed=a.seed,
        num_train_epochs=a.epochs, max_steps=a.max_steps,
        per_device_train_batch_size=a.batch_size, per_device_eval_batch_size=a.batch_size,
        gradient_accumulation_steps=a.grad_accum,
        learning_rate=a.lr, lr_scheduler_type="cosine", warmup_ratio=0.03, weight_decay=0.0,
        optim="adamw_torch", max_grad_norm=1.0,
        fp16=(a.dtype == "fp16"), bf16=False,
        gradient_checkpointing=not a.no_grad_ckpt, gradient_checkpointing_kwargs={"use_reentrant": False},
        group_by_length=not a.no_group_by_length,
        logging_steps=10, eval_strategy="steps", eval_steps=a.save_steps,
        save_strategy="steps", save_steps=a.save_steps, save_only_model=True,
        report_to="none", remove_unused_columns=False, dataloader_num_workers=2,
        label_names=["labels"],   # PeftModel hides the base signature; without this eval loss is silently skipped
    )
    trainer = AnswerOnlyLossTrainer(model=model, args=args, train_dataset=train_ds, eval_dataset=val_ds,
                                    data_collator=Collator(tok.pad_token_id), callbacks=[NanGuard()])

    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    trainer.train()
    secs = time.perf_counter() - t0
    trainer.save_model(str(out / "final"))
    tok.save_pretrained(str(out / "final"))

    run = {
        "model": a.model, "train_file": a.train, "val_file": a.val, "train_rows": len(train_ds),
        "dropped_too_long": n_dropped, "train_tokens_total": sum(lens), "seed": a.seed, "dtype": a.dtype,
        "epochs": a.epochs, "max_steps": a.max_steps, "lr": a.lr, "batch_size": a.batch_size,
        "grad_accum": a.grad_accum, "effective_batch": a.batch_size * a.grad_accum, "max_len": a.max_len,
        "grad_ckpt": not a.no_grad_ckpt, "group_by_length": not a.no_group_by_length,
        "loss": "answer tokens only, lm_head on answer positions only",
        "lora": {"r": a.lora_r, "alpha": a.lora_alpha, "dropout": a.lora_dropout, "targets": "all attn+mlp proj"},
        "trainable_params": trainable, "total_params": total,
        "gpu": torch.cuda.get_device_name(0), "train_seconds": round(secs, 1),
        "peak_gpu_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        "global_steps": trainer.state.global_step,
        "torch": torch.__version__, "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }
    (out / "run_config.json").write_text(json.dumps(run, indent=1))
    (out / "log_history.json").write_text(json.dumps(trainer.state.log_history, indent=1))
    print(json.dumps(run, indent=1))


if __name__ == "__main__":
    main()
