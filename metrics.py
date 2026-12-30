"""ECTR metrics computed from ordered queries, never from rounded percentages."""
import csv
import re
from collections import defaultdict

from ectr import FIELD, LABELS, unpack

HEADER = re.compile(r"(?im)^[ \t#>*]*closer[ \t]+to[ \t]+completion[ \t]*[:：][ \t]*")
LABEL = r"(img[12]|equal|image[ \t]*[12])"
DECISION = re.compile(LABEL + r"(?:[.!。]?|[, ]+because[ \t]+.+)", re.I)
BARE = re.compile(LABEL + r"[.!。]?", re.I)


def extract_closer_to_completion(response):
    """Use the final-answer field or an unambiguous label-only response."""
    if not isinstance(response, str):
        return ""
    text = response.strip().replace("**", "").replace(chr(96), "")
    fields = list(HEADER.finditer(text))
    if len(fields) > 1:
        return ""
    if fields:
        tail = text[fields[0].end():].strip()
        match = DECISION.fullmatch(tail)
    else:
        match = BARE.fullmatch(text)
    if not match:
        return ""
    return re.sub(r"image\s*", "img", match[1].lower())


def pair_groups(path, split, pairs):
    mapping = {}
    if path:
        with open(path, encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                if row["split"] != split:
                    continue
                key = (row["forward_id"], row["backward_id"])
                if key in mapping:
                    raise ValueError(f"Duplicate pair {key}")
                mapping[key] = row["gap_group"]
        if set(mapping) != set(pairs):
            raise ValueError("Pair manifest differs from exact reversals in input")
    return mapping


def rate(k, n):
    return {"correct": k, "total": n, "percent": 100 * k / n if n else None}


def calculate_metrics(rows, predictions, pairs_csv=None, split="test"):
    """Predictions are keyed by sample_id. Invalid answers stay in every denominator."""
    truth, by_key, by_class = {}, {}, defaultdict(list)
    for row in rows:
        rid = str(row["sample_id"])
        key = unpack(row)
        gt = row["target"][FIELD]
        if rid in truth or key in by_key or gt not in LABELS:
            raise ValueError(f"Invalid or duplicate example {rid}")
        truth[rid], by_key[key] = gt, rid
        by_class[gt].append(rid)
    if not truth or set(truth) != set(predictions):
        raise ValueError("Expected exactly one response per example")
    if any(x not in (*LABELS, "") for x in predictions.values()):
        raise ValueError("Unexpected prediction")
    hits = {i: predictions[i] == y for i, y in truth.items()}

    def accuracy(ids):
        return rate(sum(hits[i] for i in ids), len(ids))

    def equal_rate(ids):
        n, k = len(ids), sum(predictions[i] == "equal" for i in ids)
        return dict(equal=k, total=n, percent=100 * k / n if n else None)

    def pc(pairs):
        return rate(sum(hits[f] and hits[b] for f, b in pairs), len(pairs))

    pairs = []
    for (a, b, prompt), i in by_key.items():
        if truth[i] != "img2":
            continue
        j = by_key.get((b, a, prompt))
        if j is not None:
            if truth[j] != "img1":
                raise ValueError("Reversed query has inconsistent label")
            pairs.append((i, j))
    grouped = defaultdict(list)
    for pair, group in pair_groups(pairs_csv, split, pairs).items():
        if group:
            grouped[group].append(pair)
    classes = {label: accuracy(by_class[label]) for label in LABELS}
    f, b = classes["img2"], classes["img1"]
    # Form the rational difference before any division or display rounding.
    denom = f["total"] * b["total"]
    diff = abs(f["correct"] * b["total"] - b["correct"] * f["total"])
    dynamic = by_class["img1"] + by_class["img2"]
    paired_ids = {i for pair in pairs for i in pair}
    return {
        "overall": accuracy(truth), "class_accuracy": classes,
        "gap_pp": 100 * diff / denom if denom else None,
        "pc": pc(pairs), "invalid": sum(not x for x in predictions.values()),
        "unpaired_dynamic_ids": sorted(set(dynamic) - paired_ids),
        "equal_rate": {
            "backward": equal_rate(by_class["img1"]), "forward": equal_rate(by_class["img2"]),
            "all_dynamic": equal_rate(dynamic), "paired_queries": equal_rate(paired_ids)},
        "gap_groups": {k: {"pc": pc(v), "backward": accuracy([b for _, b in v])}
                       for k, v in grouped.items()},
    }
