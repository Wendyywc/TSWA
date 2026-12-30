"""Shared data, prompt and supervision rules for the ECTR reference implementation."""
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from PIL import Image

LABELS = ("img1", "img2", "equal")
FIELD = "closer to completion"
PROMPT = """You are a spatial perception expert.
Please observe carefully and describe the two images (img1 and img2) separately.
Task name: {task}
Description points:
1. Provide detailed descriptions of img1 and img2.
2. Based on the above descriptions, analyze which image (img1 or img2) has a state that is closer to the final stage of task completion. If the states in both images are essentially the same or nearly identical, then respond with equal.
3. Provide the final answer directly.
Output format:
spatial details: [Separately describe the spatial details of both images in detail]
reason: [Analyze why one image is closer to task completion based on the description]
closer to completion: [img1/img2/equal]."""


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def unpack(row):
    messages = row["messages"]
    if len(messages) != 1 or messages[0]["role"] != "user":
        raise ValueError("Expected a single user message")
    parts = messages[0]["content"]
    if [c["type"] for c in parts] != ["image", "image", "text"]:
        raise ValueError("Expected two images followed by one prompt")
    a, b, text = parts
    for item, slot in zip((a, b), LABELS):
        if item.get("image_id", slot) != slot:
            raise ValueError("Image slots out of order")
    prompt = text["text"].replace("\r\n", "\n").strip()
    match = re.search(r"(?m)^Task name: (.+)$", prompt)
    if not match or prompt != PROMPT.format(task=match[1]) or "<|" in prompt:
        raise ValueError(f"Unexpected prompt in {row.get('sample_id')}")
    paths = [c["image"].replace("\\", "/") for c in (a, b)]
    return *paths, prompt


def read_rows(files):
    data = []
    for path in files:
        rows = json.loads(Path(path).read_text(encoding="utf-8-sig"))
        if not isinstance(rows, list) or not rows:
            raise ValueError(f"Empty or malformed split {path}")
        data.extend(rows)
    return data


def validate(splits, root, check_images=True):
    """Check IDs, trajectory ownership, labels and ordered examples before learning."""
    root = Path(root).resolve()
    owners, ids, ordered, hashes = {}, set(), set(), {}
    stats = {}
    for split, rows in splits.items():
        counts = Counter()
        episodes = set()
        for row in rows:
            id_ = str(row["sample_id"])
            a, b, prompt = unpack(row)
            if not id_ or id_ in ids or (a, b, prompt) in ordered:
                raise ValueError(f"Repeated ID or query {id_}")
            ids.add(id_)
            ordered.add((a, b, prompt))
            pa, pb = Path(a), Path(b)
            if pa.parent != pb.parent or len(pa.parts) < 5 or pa.parts[0] != "testset":
                raise ValueError(f"Invalid trajectory paths {id_}")
            episode = pa.parts[-3]
            if owners.setdefault(("episode", episode), split) != split:
                raise ValueError(f"Episode overlap {episode}")
            episodes.add(episode)
            i, j = int(pa.stem), int(pb.stem)
            label = row["target"][FIELD]
            if label != ("img1" if i > j else "img2" if i < j else "equal") or (i == j and a != b):
                raise ValueError(f"Inconsistent ECTR frame order or identity {id_}")
            counts[label] += 1
            for name in (a, b):
                if not check_images:
                    continue
                if name not in hashes:
                    path = (root / name).resolve()
                    if not path.is_relative_to(root) or not path.is_file():
                        raise ValueError(f"Image missing or outside dataset {name}")
                    hashes[name] = sha256(path)
                if owners.setdefault(("file", hashes[name]), split) != split:
                    raise ValueError(f"Image overlap {name}")
            if check_images and i != j and hashes[a] == hashes[b]:
                raise ValueError(f"Identical images in dynamic query {id_}")
        if not counts:
            raise ValueError(f"Empty split {split}")
        stats[split] = dict(counts=counts, size=len(rows), episodes=sorted(episodes))
    if check_images:
        stats["images_sha256"] = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    return stats


def processor_for(path):
    from transformers import AutoProcessor
    proc = AutoProcessor.from_pretrained(path, use_fast=True)
    if not proc.tokenizer.is_fast:
        raise ValueError("A fast tokenizer with offset mapping is required")
    return proc


def inputs_for(row, root, proc, transform=None):
    """Only pixels and the Appendix A.4 prompt reach the model."""
    a, b, text = unpack(row)
    images = []
    for name in (a, b):
        with Image.open(Path(root) / name) as im:
            images.append(im.convert("RGB"))
    if transform is not None:
        images[1] = transform(images[1], row["sample_id"])
    messages = [{"role": "user", "content": [
        {"type": "image"}, {"type": "image"}, {"type": "text", "text": text}]}]
    prompt = proc.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return proc(text=[prompt], images=images, return_tensors="pt", padding=False, truncation=False)


def supervision(tokenizer, target, stage, components="SRC"):
    """Tokenize the whole response once. Assign weights by aligned character spans."""
    if stage not in ("spatial-details", "full-cot", "weighted-cot", "uniform"):
        raise ValueError(stage)
    if components not in ("S", "R", "C", "SR", "SRC"):
        raise ValueError(components)
    spatial = target["spatial details"].strip()
    reason = target["reason"].strip()
    label = target[FIELD]
    if not spatial or not reason or label not in LABELS or "<|" in spatial + reason:
        raise ValueError("Missing or invalid response content")
    values = {"S": ("spatial details", spatial), "R": ("reason", reason), "C": (FIELD, label)}
    fields = "S" if stage == "spatial-details" else components
    text, spans = "", {}
    for key in fields:
        heading, content = values[key]
        text += ("\n" if text else "") + heading + ": "
        spans[key] = (len(text), len(text) + len(content))
        text += content
    enc = tokenizer(text, return_offsets_mapping=True, add_special_tokens=False)
    ids, offsets = enc["input_ids"], enc["offset_mapping"]
    if not ids or len(ids) != len(offsets) or tokenizer.decode(
            ids, skip_special_tokens=False, clean_up_tokenization_spaces=False) != text:
        raise ValueError("Tokenization is not lossless")
    weights = [1] * len(ids)
    # A token may include a leading space or the following line break.
    # Non-whitespace characters must never cross field boundaries.
    for key, (start, end) in spans.items():
        hits = [i for i, (lo, hi) in enumerate(offsets) if lo < end and hi > start]
        if not hits:
            raise ValueError(f"No tokens in {key}")
        left, right = offsets[hits[0]][0], offsets[hits[-1]][1]
        if (left > start or right < end or text[left:start].strip() or text[end:right].strip()
                or hits != list(range(hits[0], hits[-1] + 1))):
            raise ValueError(f"Invalid boundary in {key}")
        if stage == "weighted-cot":
            for i in hits:
                weights[i] = {"S": 1, "R": 3, "C": 10}[key]
    # Do not teach the stage-1 model to stop before comparison.
    if stage != "spatial-details":
        if tokenizer.eos_token_id is None:
            raise ValueError("Missing EOS")
        ids.append(tokenizer.eos_token_id)
        weights.append(1)
    return ids, weights


def check_tokens(tokenizer, rows):
    """Verify the content selected by each non-unit weight, not just token counts."""
    for row in rows:
        ids, weights = supervision(tokenizer, row["target"], "weighted-cot")
        for weight, field in ((3, "reason"), (10, FIELD)):
            tokens = [i for i, w in zip(ids, weights) if w == weight]
            decoded = tokenizer.decode(tokens, clean_up_tokenization_spaces=False).strip()
            if not tokens or decoded != row["target"][field].strip():
                raise ValueError(f"Incorrect {field} supervision at {row['sample_id']}")
    return len(rows)
