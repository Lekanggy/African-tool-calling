"""
hack_train.py - fine-tuning + inference helpers (PyTorch / Hugging Face / PEFT).

Techniques for training big models (4B) on ONE GPU. The first four are the lessons of Google DeepMind's lab
"Fine-Tune a Model with bfloat16" (Keras/JAX), re-implemented here in PyTorch; the rest we add:

  1. weights loaded in bfloat16 (half of fp32 memory)                         <- lab
  2. LoRA only: gradients + optimizer state exist just for small adapters      <- lab
  3. bf16-careful AdamW: beta2=0.95, eps=1e-6, weight decay 0.01, clip 0.5     <- lab
  4. short sequences (examples above max_len tokens are dropped)               <- lab (sequence_length=400)
  5. gradient accumulation: small micro-batches (memory) -> large effective batch (stability)   [not in the lab]
  6. gradient checkpointing: recompute activations instead of storing them
  7. chunked loss: the 262k-word vocabulary never produces one giant logits tensor
  8. load straight to the GPU (device_map) so CPU RAM never holds the whole model
  9. LoRA on the language model only (the 4B has a vision tower we do not need)
 10. free optimizer memory before inference; log peak memory

Also: 4-bit QLoRA (for GPUs without native bf16), resume after a Colab disconnect, per-epoch checks, N-sample inference.
"""
from __future__ import annotations

import gc
import json
import math
import os
import random
import time
from collections import Counter

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")  # less memory fragmentation

import torch
from peft import LoraConfig, get_peft_model
from torch.utils.checkpoint import checkpoint

from hack_utils import (build_prompt, canonical, choose_lora_targets, greedy, parse, plan_updates,  # noqa: F401
                        should_early_stop, target_text, verify, vote)


# ----------------------------------------------------------------------------- hardware
def gpu_info() -> dict:
    """Name, memory and whether bf16 is NATIVE. torch.cuda.is_bf16_supported() also returns True on a T4, where bf16 is only
    EMULATED (very slow), so we look at the compute capability instead: native bf16 needs capability >= 8 (A100, L4, H100...)."""
    if not torch.cuda.is_available():
        return {"name": "cpu", "mem_gb": 0.0, "capability": (0, 0), "native_bf16": False}
    p = torch.cuda.get_device_properties(0)
    return {"name": p.name, "mem_gb": p.total_memory / 1e9, "capability": (p.major, p.minor), "native_bf16": p.major >= 8}


def pick_device_dtype(quant4: bool = False):
    """bf16 on GPUs with native bf16. On a T4: fp16 compute for 4-bit QLoRA (fast tensor cores), fp32 otherwise (270M only)."""
    if torch.cuda.is_available():
        if gpu_info()["native_bf16"]:
            return "cuda", torch.bfloat16
        return "cuda", (torch.float16 if quant4 else torch.float32)
    if torch.backends.mps.is_available():
        return "mps", torch.bfloat16
    return "cpu", torch.float32


def free_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def mem_str() -> str:
    if not torch.cuda.is_available():
        return ""
    return f"gpu mem {torch.cuda.memory_allocated() / 1e9:.1f} GB (peak {torch.cuda.max_memory_allocated() / 1e9:.1f})"


# ----------------------------------------------------------------------------- model
def load_model(model_name: str, device: str, dtype, quant4: bool = False, **kw):
    """quant4=False: weights in `dtype` (bf16 for the lab's technique). quant4=True: Google's QLoRA recipe (NF4 + double quant).
    On CUDA the weights are loaded straight onto the GPU (device_map), so CPU RAM never has to hold the whole model."""
    from transformers import AutoModelForCausalLM

    dm = {"": 0} if device == "cuda" else None
    if quant4:
        from transformers import BitsAndBytesConfig
        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_use_double_quant=True, bnb_4bit_quant_type="nf4",
                                 bnb_4bit_compute_dtype=dtype, bnb_4bit_quant_storage=dtype)
        return AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype, quantization_config=bnb, device_map=dm,
                                                    attn_implementation="eager", **kw)  # eager is recommended for training Gemma 3
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype, device_map=dm, attn_implementation="eager", **kw)
    return model if dm else model.to(device)


def backbone_and_head(peft_model):
    """(text transformer, lm_head) for text-only Gemma 3 (270M/1B) and for the multimodal 4B, whatever the transformers version."""
    base = peft_model.get_base_model()
    head = getattr(base, "lm_head", None)
    inner = getattr(base, "model", None)
    if inner is not None:
        lm = getattr(inner, "language_model", inner)
    elif hasattr(base, "language_model"):  # older multimodal layout: base.language_model is a CausalLM wrapper
        wrapper = base.language_model
        lm, head = getattr(wrapper, "model", wrapper), head or wrapper.lm_head
    else:
        raise RuntimeError("cannot find the text backbone of this model")
    if not hasattr(lm, "layers") and hasattr(lm, "language_model"):
        lm = lm.language_model
    if not hasattr(lm, "layers") or head is None:
        raise RuntimeError(f"unexpected model layout: backbone={type(lm).__name__}, head={type(head).__name__}")
    return lm, head


def chunked_ce(head, hidden, targets, chunk: int = 512):
    """Cross-entropy over answer positions WITHOUT materialising all logits at once. Gemma's vocabulary has 262k entries, so 1,600
    positions x 262k x 4 bytes = 1.7 GB per copy. Here each chunk is recomputed during backward (checkpoint), so only one small
    slice lives in memory."""
    def piece(h, t):
        return torch.nn.functional.cross_entropy(head(h).float(), t, reduction="sum")
    total = hidden.new_zeros((), dtype=torch.float32)
    for i in range(0, hidden.shape[0], chunk):
        total = total + checkpoint(piece, hidden[i:i + chunk], targets[i:i + chunk], use_reentrant=False)
    return total / hidden.shape[0]


# ----------------------------------------------------------------------------- training
LAST_TRAIN_MIN = 0.0   # minutes spent in the training loop of the last fine_tune() call (model loading excluded)
LAST_STOP_MICRO = None  # micro-step at which early stopping ended the last run (None = ran to the end)


def fine_tune(examples, tools, tokenizer, model_name, cfg: dict, device: str, dtype, seed: int = 0, log_every: int = 50):
    """cfg keys (all optional):
      lr, epochs, batch_tokens (tokens per MICRO-batch), grad_accum (micro-batches per optimizer step), max_len,
      rank, alpha, dropout, quant4, kbit_prepare, grad_ckpt, betas, eps, weight_decay, clip, warmup_steps (optimizer steps),
      prompt_version, save_dir, save_every, resume_dir, eval_fn, loss_chunk,
      init_adapter (path of a finished adapter to continue from),
      early_stop = {min_micro: 2500, threshold: 0.0002, consecutive: 2}  (stop when the last `consecutive` logged losses are all <= threshold).
    Returns (peft_model, losses)."""
    global LAST_TRAIN_MIN, LAST_STOP_MICRO
    LAST_STOP_MICRO = None
    lr, epochs = cfg.get("lr", 2e-4), cfg.get("epochs", 1)
    batch_tokens, accum, pv = cfg.get("batch_tokens", 4096), max(1, cfg.get("grad_accum", 1)), cfg.get("prompt_version", "v1")
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    model = load_model(model_name, device, dtype, quant4=cfg.get("quant4", False))
    print("model loaded ·", mem_str())
    gc_kw = {"use_reentrant": False}
    if cfg.get("quant4") and cfg.get("kbit_prepare", True):
        from peft import prepare_model_for_kbit_training  # fp32 norms + input grads + checkpointing for a 4-bit model
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=cfg.get("grad_ckpt", True), gradient_checkpointing_kwargs=gc_kw)
    elif cfg.get("grad_ckpt"):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs=gc_kw)
        model.enable_input_require_grads()
    targets = choose_lora_targets([n for n, _ in model.named_modules()])
    model = get_peft_model(model, LoraConfig(task_type="CAUSAL_LM", r=cfg.get("rank", 16), lora_alpha=cfg.get("alpha", 32),
                                             lora_dropout=cfg.get("dropout", 0.05), bias="none", target_modules=targets))
    for p in model.parameters():  # adapter weights in fp32 (better than the lab's bf16 adapters); the frozen base stays bf16 / 4-bit
        if p.requires_grad:
            p.data = p.data.float()
    ia = cfg.get("init_adapter")  # continue from a finished run (self-training round 2): start the LoRA weights from that adapter
    if ia:
        if not os.path.exists(f"{ia}/adapter_model.safetensors"):
            raise FileNotFoundError(f"init_adapter {ia}/adapter_model.safetensors not found")
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file
        set_peft_model_state_dict(model, load_file(f"{ia}/adapter_model.safetensors"))
        for p in model.parameters():
            if p.requires_grad:
                p.data = p.data.float()
        print(f"initialised the LoRA adapter from {ia} (continued training)")
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"trainable LoRA parameters: {n_train / 1e6:.1f} M · LoRA targets: {'language model only' if targets != 'all-linear' else 'all linear layers'} · {mem_str()}")

    pad, max_len = tokenizer.pad_token_id, cfg.get("max_len", 640)
    rows, dropped = [], 0
    for ex in examples:
        prompt = tokenizer(build_prompt(ex, tools, tokenizer, pv), add_special_tokens=False)["input_ids"]
        answer = tokenizer(target_text(ex["answer"]), add_special_tokens=False)["input_ids"]
        if len(prompt) + len(answer) > max_len:
            dropped += 1
            continue
        rows.append((prompt + answer, [-100] * len(prompt) + answer))
    print(f"{len(rows):,} training sequences (dropped {dropped} longer than {max_len} tokens) · longest {max(len(r[0]) for r in rows)}")

    def make_batches(epoch_seed):
        r = rows[:]
        random.Random(epoch_seed).shuffle(r)
        r.sort(key=lambda x: len(x[0]) // 32)  # similar lengths together = less padding
        out, cur = [], []
        for row in r:
            if cur and (len(cur) + 1) * len(row[0]) > batch_tokens:
                out.append(cur); cur = []
            cur.append(row)
        out.append(cur)
        random.Random(epoch_seed + 1).shuffle(out)
        return out

    per_epoch = [make_batches(seed + e) for e in range(epochs)]
    all_batches = [b for batches in per_epoch for b in batches]
    epoch_ends = {sum(len(b) for b in per_epoch[:e + 1]): e + 1 for e in range(epochs)}  # micro-step count -> epoch number
    boundaries, win_len = plan_updates([len(b) for b in per_epoch], accum)
    bset, total, n_updates, warm = set(boundaries), len(all_batches), len(boundaries), cfg.get("warmup_steps", 10)
    print(f"{total} micro-batches · gradient accumulation {accum} -> {n_updates} optimizer steps "
          f"(≈ {sum(len(r[0]) for r in rows) * epochs / n_updates:,.0f} tokens per optimizer step)")

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=cfg.get("weight_decay", 0.0),
                            betas=tuple(cfg.get("betas", (0.9, 0.999))), eps=cfg.get("eps", 1e-8))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * s / n_updates)))
    backbone, head = backbone_and_head(model)
    use_scaler = dtype == torch.float16 and device == "cuda"  # fp16 needs loss scaling (bf16/fp32 do not)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    clip = cfg.get("clip", 1.0)
    es, logged, stop_now = cfg.get("early_stop"), [], False

    # ---- resume after a Colab disconnect (checkpoints are written only at optimizer-step boundaries)
    start, rd = 0, cfg.get("resume_dir")
    if rd and os.path.exists(f"{rd}/progress.json") and os.path.exists(f"{rd}/adapter_model.safetensors"):
        info = json.load(open(f"{rd}/progress.json"))
        if info.get("n_batches") == total and info.get("accum", 1) == accum and info["step"] in bset:
            from peft import set_peft_model_state_dict
            from safetensors.torch import load_file
            set_peft_model_state_dict(model, load_file(f"{rd}/adapter_model.safetensors"))
            start = info["step"]
            for _ in range(sum(1 for b in boundaries if b <= start)):
                sched.step()
            print(f"RESUMING from micro-step {start}/{total} (optimizer moments restart from zero; that is fine)")
        else:
            print(f"checkpoint in {rd} does not match this dataset/config: starting from scratch")

    model.train()
    losses, t0, skipped, window_ok, last_saved, done_updates = [], time.time(), 0, False, start, sum(1 for b in boundaries if b <= start)
    for step, batch in enumerate(all_batches):
        if step < start:
            continue
        width = max(len(i) for i, _ in batch)
        ids = torch.tensor([[pad] * (width - len(i)) + i for i, _ in batch], device=device)
        labels = torch.tensor([[-100] * (width - len(l)) + l for _, l in batch], device=device)
        mask = (ids != pad).long()
        hidden = backbone(input_ids=ids, attention_mask=mask, position_ids=(mask.cumsum(1) - 1).clamp(min=0), use_cache=False).last_hidden_state
        tg, keep = labels[:, 1:], labels[:, 1:] != -100
        loss = chunked_ce(head, hidden[:, :-1][keep], tg[keep], chunk=cfg.get("loss_chunk", 512))  # answer positions only, chunked
        lv = loss.item()
        if math.isfinite(lv):
            scaler.scale(loss / win_len[step]).backward()  # each micro-batch contributes 1/window of the gradient
            window_ok = True
        else:
            skipped += 1  # NaN/inf loss: fp16 overflow on a T4 or a bad batch. Many of these -> use bf16 on an L4/A100.
        losses.append(lv if math.isfinite(lv) else float("nan"))
        del hidden, loss

        if (step + 1) in bset:  # ---- optimizer step (end of an accumulation window)
            if window_ok:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, clip)
                scaler.step(opt)
                scaler.update()
            opt.zero_grad(set_to_none=True)
            sched.step()
            window_ok, done_updates = False, done_updates + 1

        if log_every and (step + 1) % log_every == 0:
            recent = [x for x in losses[-log_every:] if x == x]
            print(f"micro {step + 1}/{total} · update {done_updates}/{n_updates} · loss {sum(recent) / max(1, len(recent)):.4f} · "
                  f"{(time.time() - t0) / 60:.1f} min · {mem_str()}" + (f" · skipped {skipped} non-finite" if skipped else ""))
            if es and recent and not stop_now:
                logged.append(round(sum(recent) / len(recent), 4))
                if should_early_stop(logged, step + 1, es.get("min_micro", 2500), es.get("threshold", 0.0002), es.get("consecutive", 2)):
                    stop_now = True
                    print(f"EARLY STOP condition met at micro-step {step + 1}: last logged losses {logged[-es.get('consecutive', 2):]} "
                          f"are all <= {es.get('threshold', 0.0002)}. Finishing the current accumulation window, then stopping.")
        if (step + 1) in epoch_ends and (step + 1) in bset:
            ep = epoch_ends[step + 1]
            try:
                if cfg.get("save_dir"):
                    model.save_pretrained(f'{cfg["save_dir"]}_ep{ep}')  # one snapshot per epoch: lets you compare epochs later
                if cfg.get("eval_fn"):
                    cfg["eval_fn"](model, ep)
            except Exception as err:  # noqa: BLE001  - a failing check must never kill a multi-hour run
                print(f"  (epoch-{ep} check skipped: {type(err).__name__}: {err})")
            model.train()
        if cfg.get("save_dir") and (step + 1) in bset and (step + 1) - last_saved >= cfg.get("save_every", 200):
            model.save_pretrained(cfg["save_dir"])  # adapter only (small). A crash no longer loses everything.
            tokenizer.save_pretrained(cfg["save_dir"])
            json.dump({"step": step + 1, "n_batches": total, "accum": accum}, open(f'{cfg["save_dir"]}/progress.json', "w"))
            last_saved = step + 1
        if device == "mps" and (step + 1) % 10 == 0:
            torch.mps.empty_cache()
        if stop_now and (step + 1) in bset:  # only at the end of an accumulation window: no half-accumulated gradients are dropped
            LAST_STOP_MICRO = step + 1
            print(f"EARLY STOPPED at micro-step {step + 1} of {total} planned ({done_updates}/{n_updates} optimizer updates).")
            break

    LAST_TRAIN_MIN = (time.time() - t0) / 60
    print(f"{len(rows):,} sequences x {epochs} epoch(s) · {total} micro-batches · {n_updates} updates · {LAST_TRAIN_MIN:.1f} min · {mem_str()}")
    if skipped:
        print(f"WARNING: {skipped} of {total - start} micro-batches had a non-finite loss and were skipped"
              + (" (>1%: use a GPU with native bf16)" if skipped > 0.01 * total else ""))
    del opt, sched, scaler  # optimizer state is not needed any more: give the memory back before inference
    free_memory()
    return model, losses


# ----------------------------------------------------------------------------- inference
@torch.no_grad()
def predict(model, tokenizer, examples, tools, device, prompt_version="v1", batch_size=32,
            num_samples=1, temperature=0.7, max_new_tokens=220):
    """Returns {id: [parsed answers]}. num_samples=1 -> greedy (1 candidate). num_samples>1 -> greedy first + (n-1) samples."""
    model.eval()
    tokenizer.padding_side = "left"
    order = sorted(examples, key=lambda ex: len(ex["request"]) + 12 * len(ex["tools"]))
    stop = [tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<end_of_turn>")]
    out = {}
    for i in range(0, len(order), batch_size):
        batch = order[i:i + batch_size]
        enc = tokenizer([build_prompt(ex, tools, tokenizer, prompt_version) for ex in batch], return_tensors="pt",
                        padding=True, add_special_tokens=False).to(device)
        plen = enc["input_ids"].shape[1]
        cands = {ex["id"]: [] for ex in batch}
        gen_kw = dict(max_new_tokens=max_new_tokens, eos_token_id=stop, pad_token_id=tokenizer.pad_token_id)
        g = model.generate(**enc, do_sample=False, **gen_kw)
        for ex, seq in zip(batch, g[:, plen:]):
            cands[ex["id"]].append(parse(tokenizer.decode(seq, skip_special_tokens=False)))
        if num_samples > 1:
            s = model.generate(**enc, do_sample=True, temperature=temperature, top_p=0.95,
                               num_return_sequences=num_samples - 1, **gen_kw)
            for j, seq in enumerate(s[:, plen:]):
                cands[batch[j // (num_samples - 1)]["id"]].append(parse(tokenizer.decode(seq, skip_special_tokens=False)))
        out.update(cands)
    return out
