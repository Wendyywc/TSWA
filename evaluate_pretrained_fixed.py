"""Greedy Qwen2.5-VL evaluation and checkpoint-independent ECTR scoring."""
import argparse
import hashlib
import io
import json
from pathlib import Path

from ectr import FIELD, inputs_for, processor_for, read_rows, sha256, unpack, validate
from metrics import calculate_metrics, extract_closer_to_completion

HERE = Path(__file__).resolve().parent


def perturbation(kind, seed):
    """New, explicitly specified probe settings. Operate on the second image only."""
    import numpy as np
    from PIL import Image, ImageEnhance

    def apply(im, rid):
        if kind == "brightness":
            return ImageEnhance.Contrast(ImageEnhance.Brightness(im).enhance(1.1)).enhance(1.1)
        if kind == "crop":
            w, h = im.size
            x, y = round(.05 * w), round(.05 * h)
            return im.crop((x, y, w - x, h - y)).resize((w, h), Image.Resampling.BICUBIC)
        if kind == "gaussian":
            digest = hashlib.sha256(f"{seed}/{rid}".encode()).digest()
            rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
            arr = np.asarray(im, dtype=np.float32)
            return Image.fromarray(np.clip(np.rint(arr + rng.normal(0, 5, arr.shape)), 0, 255).astype("uint8"))
        if kind == "jpeg":
            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=75)
            buf.seek(0)
            with Image.open(buf) as img:
                return img.convert("RGB")
        raise ValueError(kind)
    return apply


def load_model(args):
    import torch
    from transformers import Qwen2_5_VLForConditionalGeneration
    if not args.cpu and not (torch.cuda.is_available() and torch.cuda.is_bf16_supported()):
        raise RuntimeError("Use a BF16 GPU or --cpu for an FP32 development run")
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.base_model_path, dtype=torch.float32 if args.cpu else torch.bfloat16)
    if args.lora_path:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.lora_path, is_trainable=False)
    return model.to("cpu" if args.cpu else "cuda").eval(), processor_for(args.base_model_path)


def generate(model, proc, row, args, transform):
    import torch
    inputs = inputs_for(row, args.base_dir, proc, transform).to(model.device)
    with torch.inference_mode():
        out = model.generate(**inputs, do_sample=False, num_beams=1, max_new_tokens=args.max_new_tokens,
                             use_cache=True, pad_token_id=proc.tokenizer.pad_token_id)
    ids = out[0, inputs.input_ids.shape[1]:]
    return proc.tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False).strip()


def read_responses(path, rows):
    data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    records = data["detailed_results"] if isinstance(data, dict) else data
    responses = {}
    examples = {str(r["sample_id"]): r for r in rows}
    for record in records:
        rid = str(record["sample_id"])
        if rid in responses or rid not in examples or not isinstance(record["full_response"], str):
            raise ValueError(f"Invalid response ID or content {rid}")
        if ("image_paths" in record and
                tuple(record["image_paths"]) != unpack(examples[rid])[:2]):
            raise ValueError(f"Mismatched paths {rid}")
        responses[rid] = record["full_response"]
    if responses.keys() != examples.keys():
        raise ValueError("Response IDs must cover the entire evaluation set")
    return responses


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base_model_path", default=str(HERE / "Qwen2.5-VL-7B-Instruct"))
    p.add_argument("--base_dir", default=str(HERE))
    p.add_argument("--data_path", help="Defaults to test.json under base_dir")
    p.add_argument("--split", default="test")
    p.add_argument("--pairs_csv", help="Optional audited reversal and temporal-group manifest")
    p.add_argument("--output_path", required=True, help="New JSON path, will not overwrite")
    p.add_argument("--max_new_tokens", type=int, default=1024)
    p.add_argument("--cpu", action="store_true")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--zero_shot", action="store_true")
    mode.add_argument("--lora_path")
    mode.add_argument("--responses", help="Score a JSON list with sample_id and full_response")
    p.add_argument("--probe", choices=("brightness", "crop", "gaussian", "jpeg", "identity"))
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    if args.max_new_tokens < 1:
        p.error("max_new_tokens must be positive")
    output = Path(args.output_path)
    partial = output.with_suffix(output.suffix + ".partial.jsonl")
    if output.exists() or partial.exists():
        raise FileExistsError("Choose a fresh output path")
    path = Path(args.data_path or Path(args.base_dir) / f"{args.split}.json")
    rows = read_rows([path])
    stats = validate({args.split: rows}, args.base_dir, check_images=not args.responses)
    info = dict(args=vars(args), data_sha256=sha256(path), dataset=stats)
    if args.probe:
        rows = [r for r in rows if r["target"][FIELD] == "equal"]
        if args.pairs_csv:
            p.error("A perturbation probe has no dynamic pairs")
    if not rows:
        raise ValueError("Empty evaluation set")
    if args.pairs_csv:
        info["pairs_sha256"] = sha256(args.pairs_csv)
        calculate_metrics(rows, {str(r["sample_id"]): "" for r in rows}, args.pairs_csv, args.split)
    if args.responses:
        info["responses_sha256"] = sha256(args.responses)
        answers = read_responses(args.responses, rows)
    else:
        if args.lora_path:
            adapter = Path(args.lora_path)
            info["adapter_sha256"] = sha256(adapter / "adapter_model.safetensors")
            if (adapter / "run.json").exists():
                run = json.loads((adapter / "run.json").read_text(encoding="utf8"))
                expected = run["json_sha256"].get(args.split, [])
                if expected and expected != [info["data_sha256"]]:
                    raise ValueError("Evaluation split differs from the recorded training manifest")
        model, proc = load_model(args)
    transform = perturbation(args.probe, args.seed) if args.probe not in (None, "identity") else None
    output.parent.mkdir(parents=True, exist_ok=True)
    results, predictions = [], {}
    with partial.open("x", encoding="utf8") as log:
        for row in rows:
            rid = str(row["sample_id"])
            text = answers[rid] if args.responses else generate(model, proc, row, args, transform)
            pred = extract_closer_to_completion(text)
            predictions[rid] = pred
            rec = dict(sample_id=rid, image_paths=unpack(row)[:2], full_response=text,
                       predicted_closer_to_completion=pred, ground_truth_closer_to_completion=row["target"][FIELD])
            results.append(rec)
            print(json.dumps(rec, ensure_ascii=False), file=log, flush=True)
    metrics = calculate_metrics(rows, predictions, args.pairs_csv, args.split)
    with output.open("x", encoding="utf8") as f:
        json.dump(dict(run=info, metrics=metrics, detailed_results=results), f, ensure_ascii=False, indent=2)
    partial.unlink()
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
