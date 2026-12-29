# -*- coding: utf-8 -*-
"""Route 2 training: Qwen2.5-VL-3B LoRA SFT (mode=sft) or rejection-sampling fine-tune (mode=rft)."""
import os, sys, time, json, argparse, random
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
sys.path.insert(0, "/home/fourdvlab/tzh_f2a/work/f2a")
import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
from peft import LoraConfig, get_peft_model, PeftModel
from f2a_common import WORK
from f2a_vlm_common import MODEL_PATH, H, build_prompt, build_target


def precompute(data_path, max_samples=2400, seed=0):
    d = np.load(data_path)
    obs, act, img, lens = d["obs"], d["act"], d["img"], d["lens"]
    pref = d["pref"] if "pref" in d.files else None
    cs = d["cs"] if "cs" in d.files else None
    proc = AutoProcessor.from_pretrained(MODEL_PATH)
    tok = proc.tokenizer
    # windows with full H future actions
    idx = []
    off = 0
    for n in lens:
        n = int(n)
        for t in range(0, n - H + 1):
            idx.append((off + t, off + t, n - t))
        off += n
    rng = random.Random(seed)
    rng.shuffle(idx)
    if max_samples and len(idx) > max_samples:
        idx = idx[:max_samples]
    samples = []
    t0 = time.time()
    for k, (gi, gi0, rem) in enumerate(idx):
        ep_end = gi0 + rem
        acts = [act[gi + j] if gi + j < ep_end else act[ep_end - 1] for j in range(H)]
        o = obs[gi]
        im_arr = img[gi]
        pil = Image.fromarray(im_arr)
        prompt = build_prompt(o, pref[gi] if pref is not None else None, cs[gi] if cs is not None else 0)
        target = build_target(acts)
        msgs = [{"role": "user", "content": [{"type": "image", "image": pil}, {"type": "text", "text": prompt}]},
                {"role": "assistant", "content": target}]
        full_text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
        prompt_text = proc.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True)
        ids_full = tok(full_text, add_special_tokens=False)["input_ids"]
        ids_prompt = tok(prompt_text, add_special_tokens=False)["input_ids"]
        suffix = ids_full[len(ids_prompt):]
        enc = proc(text=[full_text], images=[pil], return_tensors="pt")
        ids = enc["input_ids"][0]
        labels = torch.full_like(ids, -100)
        labels[len(ids) - len(suffix):] = torch.tensor(suffix, dtype=ids.dtype)
        samples.append({
            "input_ids": ids,
            "labels": labels,
            "attention_mask": torch.ones_like(ids),
            "pixel_values": enc["pixel_values"].reshape(-1, enc["pixel_values"].shape[-1]),
            "image_grid_thw": enc["image_grid_thw"][0],
        })
        if (k + 1) % 400 == 0:
            print(f"[precompute] {k+1}/{len(idx)} {time.time()-t0:.1f}s", flush=True)
    maxlen = max(int(s["input_ids"].shape[0]) for s in samples)
    # right-pad to common length
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    for s in samples:
        n = int(s["input_ids"].shape[0])
        if n < maxlen:
            s["input_ids"] = torch.cat([s["input_ids"], torch.full((maxlen - n,), pad_id, dtype=torch.long)])
            s["labels"] = torch.cat([s["labels"], torch.full((maxlen - n,), -100, dtype=torch.long)])
            s["attention_mask"] = torch.cat([s["attention_mask"], torch.zeros(maxlen - n, dtype=torch.long)])
    print(f"[precompute] done n={len(samples)} maxlen={maxlen} wall={time.time()-t0:.1f}s", flush=True)
    return samples, maxlen, proc


def collate(batch):
    return {
        "input_ids": torch.stack([b["input_ids"] for b in batch]),
        "labels": torch.stack([b["labels"] for b in batch]),
        "attention_mask": torch.stack([b["attention_mask"] for b in batch]),
        "pixel_values": torch.cat([b["pixel_values"] for b in batch], dim=0).to(torch.bfloat16),
        "image_grid_thw": torch.stack([b["image_grid_thw"] for b in batch]),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="sft")
    ap.add_argument("--data", default=os.path.join(WORK, "train_data.npz"))
    ap.add_argument("--adapter_in", default="")
    ap.add_argument("--adapter_out", default="")
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--max_samples", type=int, default=2400)
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_steps", type=int, default=0)
    args = ap.parse_args()
    torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)
    out_dir = args.adapter_out or os.path.join(WORK, "vlm_" + args.mode)
    t_all = time.time()
    samples, maxlen, proc = precompute(args.data, args.max_samples, args.seed)
    print(f"[{args.mode}] loading model", flush=True)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL_PATH, torch_dtype=torch.bfloat16, device_map="cuda:0", attn_implementation="sdpa")
    model.config.use_cache = False
    if args.adapter_in:
        model = PeftModel.from_pretrained(model, args.adapter_in, is_trainable=True)
    else:
        lora = LoraConfig(r=args.lora_r, lora_alpha=2 * args.lora_r, lora_dropout=0.05, bias="none",
                          task_type="CAUSAL_LM",
                          target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
        model = get_peft_model(model, lora)
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.visual.requires_grad_(False)
    trainable = [p for p in model.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in trainable)
    print(f"[{args.mode}] trainable params {n_train/1e6:.2f}M  vram={torch.cuda.memory_allocated()/1e9:.2f}GB", flush=True)
    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.0, betas=(0.9, 0.95))
    n = len(samples)
    steps_per_epoch = max(1, (n + args.batch * args.accum - 1) // (args.batch * args.accum))
    total_steps = int(steps_per_epoch * args.epochs)
    if args.max_steps:
        total_steps = min(total_steps, args.max_steps)
    warmup = min(10, max(1, total_steps // 10))

    def lr_at(step):
        if step < warmup:
            return args.lr * (step + 1) / warmup
        prog = (step - warmup) / max(1, total_steps - warmup)
        return args.lr * 0.5 * (1.0 + np.cos(np.pi * min(1.0, prog)))

    model.train()
    gstep = 0
    t0 = time.time()
    losses = []
    stop = False
    rng = random.Random(args.seed + 7)
    while gstep < total_steps and not stop:
        order = list(range(n)); rng.shuffle(order)
        for bi in range(0, n, args.batch):
            if gstep >= total_steps:
                break
            batch = [samples[j] for j in order[bi:bi + args.batch]]
            b = collate(batch)
            b = {k: v.to("cuda") for k, v in b.items()}
            for g in opt.param_groups:
                g["lr"] = lr_at(gstep)
            out = model(**b)
            loss = out.loss
            (loss / args.accum).backward()
            losses.append(float(loss.detach()))
            if (bi // args.batch + 1) % args.accum == 0:
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                opt.step(); opt.zero_grad(set_to_none=True)
                gstep += 1
                if gstep % 10 == 0 or gstep == 1:
                    print(f"[{args.mode}] step {gstep}/{total_steps} loss={np.mean(losses[-20:]):.4f} lr={lr_at(gstep):.2e} "
                          f"elapsed={time.time()-t0:.1f}s vram={torch.cuda.max_memory_allocated()/1e9:.2f}GB", flush=True)
    # final grad flush not needed
    os.makedirs(out_dir, exist_ok=True)
    model.save_pretrained(out_dir)
    meta = {"mode": args.mode, "data": args.data, "n_samples": n, "max_len": maxlen, "epochs": args.epochs,
            "lr": args.lr, "batch": args.batch, "accum": args.accum, "lora_r": args.lora_r,
            "adapter_in": args.adapter_in, "steps": gstep, "final_loss_mean20": round(float(np.mean(losses[-20:])), 4),
            "train_wall_s": round(time.time() - t_all, 1), "trainable_params_M": round(n_train / 1e6, 3)}
    json.dump(meta, open(os.path.join(out_dir, "train_meta.json"), "w"), indent=2)
    print(f"[{args.mode}] DONE {json.dumps(meta)}", flush=True)


if __name__ == "__main__":
    main()
