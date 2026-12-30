"""Single-device Qwen2.5-VL LoRA training. See README for the study protocol."""
import argparse
import json
import math
import os
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from ectr import FIELD, inputs_for, processor_for, read_rows, sha256, supervision, validate

HERE = Path(__file__).resolve().parent
# name, epochs, peak learning rate, warmup fraction
STAGES = {
    "spatial-details": (3, 5e-5, .05),
    "full-cot": (6, 3e-5, .03),
    "weighted-cot": (6, 1.5e-5, .01),
    "uniform": (6, 1.5e-5, .01),
}
MODULES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def batch(rows, root, proc, stage, components="SRC"):
    """Right-pad whole inputs. Prompt, image placeholders and padding carry zero loss."""
    sequences, labels, weights, pixels, grids = [], [], [], [], []
    for row in rows:
        inp = inputs_for(row, root, proc)
        prompt = inp.input_ids[0]
        ids, w = supervision(proc.tokenizer, row["target"], stage, components)
        answer = torch.tensor(ids)
        sequences.append(torch.cat([prompt, answer]))
        labels.append(torch.cat([torch.full_like(prompt, -100), answer]))
        weights.append(torch.tensor([0] * len(prompt) + w, dtype=torch.float32))
        pixels.append(inp.pixel_values)
        grids.append(inp.image_grid_thw)
    pad = torch.nn.utils.rnn.pad_sequence
    ids = pad(sequences, batch_first=True, padding_value=proc.tokenizer.pad_token_id)
    attention = pad([torch.ones_like(x) for x in sequences], batch_first=True)
    return dict(input_ids=ids, attention_mask=attention, pixel_values=torch.cat(pixels),
                image_grid_thw=torch.cat(grids), labels=pad(labels, batch_first=True, padding_value=-100),
                weights=pad(weights, batch_first=True))


def weighted_loss(logits, labels, weights):
    """Equation 1 per response, then the mean over examples. Shift exactly once."""
    labels, weights = labels[:, 1:], weights[:, 1:]
    mask = labels.ne(-100)
    if not torch.equal(mask, weights.gt(0)) or not mask.any(dim=1).all():
        raise ValueError("Missing or misaligned target weights")
    ce = F.cross_entropy(logits[:, :-1][mask].float(), labels[mask], reduction="none")
    totals = torch.zeros_like(weights).masked_scatter(mask, ce)
    return ((totals * weights).sum(1) / weights.sum(1)).mean()


def build_model(path, adapter, dtype):
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import Qwen2_5_VLForConditionalGeneration

    base = Qwen2_5_VLForConditionalGeneration.from_pretrained(path, dtype=dtype)
    base.requires_grad_(False)
    if adapter:
        model = PeftModel.from_pretrained(base, adapter, is_trainable=True)
    else:
        targets = [name for name, layer in base.named_modules()
                   if ".language_model." in name and name.endswith(MODULES)
                   and isinstance(layer, torch.nn.Linear)]
        if not targets or {name.split(".")[-1] for name in targets} != set(MODULES):
            raise ValueError("Cannot locate the seven Qwen language projections")
        model = get_peft_model(base, LoraConfig(r=32, lora_alpha=64, lora_dropout=.05,
                                              target_modules=targets, bias="none", task_type="CAUSAL_LM"))
    trainable = [name for name, p in model.named_parameters() if p.requires_grad]
    if not trainable or any(".language_model." not in n or "lora_" not in n for n in trainable):
        raise ValueError("Expected trainable language LoRA adapters only")
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return model


def step_loss(model, rows, args, processor, stage, device):
    tensors = batch(rows, args.base_dir, processor, stage, args.components)
    tensors = {k: v.to(device) for k, v in tensors.items()}
    weights, labels = tensors.pop("weights"), tensors.pop("labels")
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
        logits = model(**tensors, use_cache=False).logits
    return weighted_loss(logits, labels, weights)


def run_stage(model, proc, stage, args, train, val, device, config):
    from transformers import get_cosine_schedule_with_warmup, set_seed

    set_seed(args.seed)
    epochs, lr, warmup = STAGES[stage]
    epochs, lr = args.epochs or epochs, args.learning_rate or lr
    effective = args.batch_size * args.gradient_accumulation_steps
    steps = epochs * math.ceil(len(train) / effective)
    if args.max_steps:
        steps = min(steps, args.max_steps)
    out = Path(args.output_dir) / stage
    out.mkdir(parents=True, exist_ok=False)
    info = dict(config, stage=stage, epochs=epochs, learning_rate=lr, effective_batch=effective,
                warmup=warmup, planned_updates=steps, train_size=len(train))
    (out / "run.json").write_text(json.dumps(info, indent=2), encoding="utf8")
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=args.weight_decay)
    # A one-update smoke run must not spend its only update at zero learning rate.
    scheduler = get_cosine_schedule_with_warmup(optimizer, min(steps - 1, math.ceil(warmup * steps)), steps)
    loader = DataLoader(train, batch_size=args.batch_size, shuffle=True, collate_fn=list,
                        generator=torch.Generator().manual_seed(args.seed))
    dev = DataLoader(val, batch_size=args.batch_size, collate_fn=list)
    update = 0
    optimizer.zero_grad(set_to_none=True)
    with (out / "history.jsonl").open("x", encoding="utf8") as log:
        for epoch in range(1, epochs + 1):
            model.train()
            seen, total = 0, 0.
            for rows in loader:
                # The final accumulation window of each epoch can be short.
                size = min(effective, len(train) - (seen // effective) * effective)
                loss = step_loss(model, rows, args, proc, stage, device)
                (loss * (len(rows) / size)).backward()
                total += loss.detach().item() * len(rows)
                seen += len(rows)
                if seen % effective and seen != len(train):
                    continue
                torch.nn.utils.clip_grad_norm_(params, args.max_grad_norm, error_if_nonfinite=True)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                update += 1
                if args.save_steps and update % args.save_steps == 0:
                    model.save_pretrained(out / f"checkpoint-{update}")
                if update == steps:
                    break
            model.eval()
            with torch.no_grad():
                val_loss = sum(step_loss(model, rows, args, proc, stage, device).item() * len(rows)
                               for rows in dev) / len(val)
            record = dict(epoch=epoch, updates=update, examples=seen, train_loss=total / seen,
                          val_loss=val_loss, stage=stage)
            print(record, flush=True)
            print(json.dumps(record, allow_nan=False), file=log, flush=True)
            if update == steps:
                break
    if update != steps:
        raise RuntimeError("Unexpected optimizer update count")
    model.save_pretrained(out)
    fingerprint = sha256(out / "adapter_model.safetensors")
    (out / "completed.json").write_text(json.dumps(dict(updates=update, adapter_sha256=fingerprint)),
                                        encoding="utf8")
    return fingerprint


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base_dir", default=str(HERE))
    p.add_argument("--model_path", default=str(HERE / "Qwen2.5-VL-7B-Instruct"))
    p.add_argument("--output_dir", default=str(HERE / "runs"))
    for split in ("train", "validation", "test"):
        p.add_argument(f"--{split}_files", nargs="+")
    p.add_argument("--training_stage", choices=["auto", *STAGES], default="auto")
    p.add_argument("--stages", nargs="+", choices=STAGES, help="Explicit ordered stage list")
    p.add_argument("--components", choices=("S", "R", "C", "SR", "SRC"), default="SRC")
    p.add_argument("--without_equal", action="store_true")
    p.add_argument("--init_lora_path")
    p.add_argument("--epochs", type=int)
    p.add_argument("--learning_rate", type=float)
    p.add_argument("--max_steps", type=int, default=0, help="Per-stage cap for development")
    p.add_argument("--max_samples", type=int, default=0, help="Development subset per split")
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--gradient_accumulation_steps", type=int, default=128)
    p.add_argument("--save_steps", type=int, default=50)
    p.add_argument("--weight_decay", type=float, default=.01)
    p.add_argument("--max_grad_norm", type=float, default=.3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--check_only", action="store_true", help="Validate data without loading the model")
    p.add_argument("--check_tokens", action="store_true", help="Audit all segment weights and exit")
    p.add_argument("--cpu", action="store_true", help="FP32 development run")
    return p


def main():
    args = parser().parse_args()
    if int(os.getenv("WORLD_SIZE", "1")) != 1:
        raise ValueError("Use a single process and one visible device")
    if args.stages and args.training_stage != "auto":
        raise ValueError("Select either --stages or --training_stage")
    stages = args.stages or (list(STAGES)[:3] if args.training_stage == "auto" else [args.training_stage])
    if len(stages) != len(set(stages)) or (len(stages) > 1 and (args.epochs or args.learning_rate)):
        raise ValueError("Use distinct stages and single-stage overrides only")
    if args.components != "SRC" and stages == list(STAGES)[:3]:
        raise ValueError("For component ablations choose an explicit single stage")
    if (min(args.batch_size, args.gradient_accumulation_steps) <= 0
            or min(args.max_steps, args.max_samples, args.save_steps) < 0
            or (args.epochs is not None and args.epochs <= 0)
            or (args.learning_rate is not None and args.learning_rate <= 0)):
        raise ValueError("Invalid schedule")
    root = Path(args.base_dir)
    files = {"train": args.train_files or [root / "train.json"],
             "val": args.validation_files or [root / "val.json"],
             "test": args.test_files or [root / "test.json"]}
    splits = {k: read_rows(v) for k, v in files.items()}
    stats = validate(splits, root)
    print(json.dumps(stats), flush=True)
    if args.check_tokens:
        from ectr import check_tokens
        tok = processor_for(args.model_path).tokenizer
        for name, rows in splits.items():
            print(name, check_tokens(tok, rows), "responses verified", flush=True)
        return
    if args.check_only:
        return
    if not args.cpu and not (torch.cuda.is_available() and torch.cuda.is_bf16_supported()):
        raise RuntimeError("BF16 CUDA required for paper settings. Use --cpu for development.")
    from transformers import set_seed

    set_seed(args.seed)
    train, val = splits["train"], splits["val"]
    if args.without_equal:
        train = [r for r in train if r["target"][FIELD] != "equal"]
    if args.max_samples:
        train, val = train[:args.max_samples], val[:args.max_samples]
    if not train:
        raise ValueError("No training data")
    device = torch.device("cpu" if args.cpu else "cuda")
    config = dict(args=vars(args), splits=stats, json_sha256={k: [sha256(p) for p in v] for k, v in files.items()},
                  dtype="float32" if args.cpu else "bfloat16", stages=stages)
    if args.init_lora_path:
        config["initial_adapter_sha256"] = sha256(Path(args.init_lora_path) / "adapter_model.safetensors")
    proc = processor_for(args.model_path)
    model = build_model(args.model_path, args.init_lora_path, torch.float32 if args.cpu else torch.bfloat16)
    model.to(device)
    for stage in stages:
        config["initial_adapter_sha256"] = run_stage(model, proc, stage, args, train, val, device, config)


if __name__ == "__main__":
    main()
