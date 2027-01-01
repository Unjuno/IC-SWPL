"""No downloads on import. Explicit CLI prepares immutable data splits."""
import hashlib
import json
import os
import random
import re
from decimal import Decimal, InvalidOperation
from pathlib import Path


def digest_bytes(data):
    return hashlib.sha256(data).hexdigest()


def canonical(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()


def digest(obj):
    return digest_bytes(canonical(obj))


def write_json(path, obj):
    """Replace a JSON artifact atomically so interruption preserves the prior file."""
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+".tmp")
    try:
        with temporary.open("w",encoding="utf-8",newline="\n") as stream:
            stream.write(json.dumps(obj,ensure_ascii=False,sort_keys=True,indent=2)+"\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary,path)
    finally:
        temporary.unlink(missing_ok=True)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_jsonl(path, rows):
    with Path(path).open("x", encoding="utf-8") as f:
        for row in rows:
            f.write(canonical(row).decode() + "\n")


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


_NUM = re.compile(r"[+-]?(?:(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?|\.[0-9]+)\Z")


def numeric(s):
    s = str(s).strip()
    if len(s) > 256 or not _NUM.fullmatch(s):
        return None
    try:
        v = Decimal(s.replace(",", ""))
        return v if v.is_finite() else None
    except InvalidOperation:
        return None


def score(task, answer, reference, labels=()):
    if task == "gsm8k":
        a, b = gsm8k_answer_value(answer), numeric(reference)
        return a is not None and b is not None and a == b
    if task == "arc":
        a = arc_choice(answer, labels)
        return a in labels and a == reference
    raise ValueError(task)


def gsm8k_answer_value(answer):
    """Read a final numeric answer without accepting arbitrary intermediate math."""
    text=str(answer).strip()
    if "####" in text:
        text=text.rsplit("####",1)[-1].strip()
        return numeric(text.splitlines()[0].strip() if text else "")
    value=numeric(text)
    if value is not None:
        return value
    final=re.search(
        r"(?i)(?:final\s+answer|answer|result|total)\s*(?::|\bis\b|=)\s*"
        r"\$?(-?\d[\d,]*(?:\.\d+)?)\s*[.!]?\s*$",text)
    if final:
        return numeric(final.group(1))
    lines=[line.strip() for line in text.splitlines() if line.strip()]
    if lines:
        if len(lines)>1 and numeric(lines[-2]) is not None:
            return None
        return numeric(lines[-1].strip(" ."))
    return None


def arc_choice(answer, labels=()):
    """Accept a bare ARC label or a label-prefixed choice explanation."""
    text=str(answer).strip()
    allowed=tuple(sorted((str(label) for label in labels),key=len,reverse=True))
    for label in allowed:
        if text==label:
            return label
        prefix=re.match(rf"^{re.escape(label)}\s*[.):](?:\s|$)",text)
        if prefix:
            return label
    return None


def prepare_scorer(task, reference, labels=()):
    """Pre-parse invariant reference fields once for repeated evaluation draws."""
    if task == "gsm8k":
        expected=numeric(reference)
        def score_gsm_answer(answer):
            actual=gsm8k_answer_value(answer)
            return actual is not None and expected is not None and actual==expected
        return score_gsm_answer
    if task == "arc":
        expected=reference
        allowed=frozenset(labels)
        def score_arc_answer(answer):
            actual=arc_choice(answer,allowed)
            return actual in allowed and actual==expected
        return score_arc_answer
    raise ValueError(task)


def make_row(task, source_split, index, row):
    if task == "gsm8k":
        reference = row["answer"].rsplit("####", 1)[-1].strip()
        if numeric(reference) is None:
            raise ValueError("unparseable GSM8K reference")
        prompt = "Solve the problem. Output only the final number, without explanation.\n\n" + row["question"]
        labels = []
    elif task == "arc":
        labels = list(row["choices"]["label"])
        choices = list(row["choices"]["text"])
        reference = row["answerKey"]
        if reference not in labels or len(labels) != len(choices) or len(set(labels)) != len(labels):
            raise ValueError("invalid ARC choices/reference")
        prompt = ("Choose the correct answer. Output only its label.\n\n" + row["question"] + "\n"
                  + "\n".join(f"{label}. {choice}" for label, choice in zip(labels, choices)))
    else:
        raise ValueError(task)
    return {"id": f"{task}:{source_split}:{index}", "task": task, "prompt": prompt,
            "reference": reference, "labels": labels,
            "prompt_hash": digest(" ".join(prompt.casefold().split()))}


def sample_rows(rows, count, rng, seen):
    result = []
    for i in rng.sample(range(len(rows)), len(rows)):
        row = rows[i]
        if row["prompt_hash"] in seen:
            continue
        seen.add(row["prompt_hash"])
        result.append(row)
        if len(result) == count:
            break
    if len(result) != count:
        raise ValueError("insufficient distinct rows")
    return result


def validate_split(rows):
    ids = [row["id"] for row in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate IDs")
    for row in rows:
        if row["prompt_hash"] != digest(" ".join(row["prompt"].casefold().split())):
            raise ValueError("prompt hash mismatch")


def near_duplicate_pairs(a,b,threshold=.85):
    """Deterministic tri-gram Jaccard audit; does not remove official test items."""
    from collections import defaultdict,Counter
    def shingles(row):
        words=re.findall(r"\w+",row["prompt"].split("\n\n",1)[-1].casefold())
        return {tuple(words[i:i+3]) for i in range(len(words)-2)} or {tuple(words)}
    indexed=defaultdict(list)
    left=[shingles(r) for r in a]
    for i,z in enumerate(left):
        for shingle in z:
            indexed[shingle].append(i)
    pairs=[]
    for row in b:
        z=shingles(row)
        hits=Counter(i for shingle in z for i in indexed.get(shingle,()))
        for i,common in hits.items():
            if a[i]["task"]!=row["task"]:
                continue
            sim=common/(len(left[i])+len(z)-common)
            if sim>=threshold:
                pairs.append({"left_id":a[i]["id"],"right_id":row["id"],"jaccard":sim})
    return sorted(pairs,key=lambda x:(x["left_id"],x["right_id"]))


def manifest_key(cfg):
    return {"datasets": cfg["datasets"], "data_seed": cfg["data_seed"],
            "train_per_task": cfg["train_per_task"], "dev_per_task": cfg["dev_per_task"]}


def confirmation_test_subset(budget):
    subset = budget.get("test_subset")
    if subset is None:
        return None
    counts = budget["test_examples_by_task"]
    if (not isinstance(subset, dict) or set(subset) != {"method", "seed", "source_counts"}
            or subset["method"] != "sha256_rank_v1"
            or type(subset["seed"]) is not int or subset["seed"] < 0):
        raise ValueError("invalid confirmation test subset rule")
    source = subset["source_counts"]
    if (not isinstance(source, dict) or set(source) != {"gsm8k", "arc"}
            or any(type(source[task]) is not int or source[task] < counts[task]
                   for task in source)):
        raise ValueError("invalid confirmation test subset source counts")
    return subset


def prepare(cfg, out, split):
    from datasets import load_dataset  # lazy; only after authorization in CLI
    from collections import Counter
    out = Path(out)
    source = manifest_key(cfg)
    rng = random.Random(cfg["data_seed"])
    def load(task, subset):
        spec = cfg["datasets"][task]
        ds = load_dataset(spec["id"], spec["subset"], revision=spec["revision"], split=subset, streaming=True)
        return [make_row(task, subset, i, row) for i, row in enumerate(ds)]
    if split == "dev":
        out.mkdir(parents=True, exist_ok=False)
        seen = set()
        train, dev = [], []
        for task in ("gsm8k", "arc"):
            rows = load(task, "train")
            train += sample_rows(rows, cfg["train_per_task"], rng, seen)
            dev += sample_rows(rows if task == "gsm8k" else load(task, "validation"),
                               cfg["dev_per_task"], rng, seen)
        rng.shuffle(train)
        rng.shuffle(dev)
        for key, rows in (("train", train), ("dev", dev)):
            validate_split(rows)
            write_jsonl(out / f"{key}.jsonl", rows)
        write_json(out / "dedup_audit.json",{"method":"word trigram Jaccard >= .85",
                   "train_dev_pairs":near_duplicate_pairs(train,dev),
                   "policy":"review before confirmation; no silent exclusion"})
        # The manifest is the completion marker consumed by notebooks/CLIs.
        # Publish it only after both splits and their required audit exist.
        manifest = {"source": source, "files": {k: digest_bytes((out / f"{k}.jsonl").read_bytes())
                                                for k in ("train", "dev")}}
        write_json(out / "manifest.json", manifest)
    elif split == "test":
        manifest = read_json(out / "manifest.json")
        if manifest["source"] != source:
            raise ValueError("data configuration mismatch")
        if (out / "test.jsonl").exists():
            raise FileExistsError("test already prepared")
        old = checked_rows(out, "train", cfg) + checked_rows(out, "dev", cfg)
        known = {r["prompt_hash"] for r in old}
        budget = cfg["confirmation_budget"]
        counts = budget.get("test_examples_by_task")
        if not isinstance(counts,dict) or set(counts)!={"gsm8k","arc"}:
            raise ValueError("confirmation budget must fix official test examples by task")
        subset = confirmation_test_subset(budget)
        rows = load("gsm8k", "test") + load("arc", "test")
        expected_source = subset["source_counts"] if subset else counts
        if len(rows) != (sum(expected_source.values()) if subset else budget["test_examples"]):
            raise ValueError("official test count differs from approved budget; no test file written")
        if Counter(row["task"] for row in rows) != expected_source:
            raise ValueError("official test task counts differ from approved budget; no test file written")
        by_task={task:[row for row in rows if row["task"]==task] for task in ("gsm8k","arc")}
        rows=by_task["gsm8k"]+by_task["arc"]
        validate_split(rows)
        overlap = [r["id"] for r in rows if r["prompt_hash"] in known]
        write_json(out / "test_dedup_audit.json",{"method":"word trigram Jaccard >= .85",
                   "exact_overlap_ids":overlap,"near_pairs":near_duplicate_pairs(old,rows),
                   "policy":"report near pairs; stop on exact overlap; never silently exclude"})
        # Do not silently drop official test examples; reject the plan for review.
        if overlap:
            raise ValueError(f"train/dev-test exact normalized overlaps: {overlap[:20]}")
        if subset:
            rows = [
                row for task in ("gsm8k", "arc")
                for row in sorted(
                    by_task[task],
                    key=lambda row: (digest([subset["seed"], row["id"]]), row["id"]),
                )[:counts[task]]
            ]
            manifest["test_subset"] = subset
        write_jsonl(out / "test.jsonl", rows)
        manifest["files"]["test"] = digest_bytes((out / "test.jsonl").read_bytes())
        write_json(out / "manifest.json", manifest)
    else:
        raise ValueError(split)


def checked_rows(out, split, cfg):
    from collections import Counter
    out = Path(out)
    manifest = read_json(out / "manifest.json")
    if manifest["source"] != manifest_key(cfg):
        raise ValueError("data configuration mismatch")
    if split == "test" and manifest.get("test_subset") != confirmation_test_subset(cfg["confirmation_budget"]):
        raise ValueError("test subset rule differs from approved budget")
    path = out / f"{split}.jsonl"
    if digest_bytes(path.read_bytes()) != manifest["files"][split]:
        raise ValueError("split hash mismatch")
    rows = read_jsonl(path)
    validate_split(rows)
    if split in {"train", "dev", "test"}:
        if split == "train":
            per_task = cfg["train_per_task"]
        elif split == "dev":
            per_task = cfg["dev_per_task"]
        else:
            counts=cfg.get("confirmation_budget",{}).get("test_examples_by_task")
            if counts is None or set(counts)!={"gsm8k","arc"}:
                raise ValueError("test per-task counts are not fixed in the confirmation budget")
            per_task=counts
        expected = {task: per_task for task in ("gsm8k", "arc")}
        if split == "test":
            expected=per_task
        if Counter(row["task"] for row in rows) != expected:
            raise ValueError(f"{split} per-task example counts differ from configuration/budget")
    if split == "test" and len(rows) != cfg["confirmation_budget"]["test_examples"]:
        raise ValueError("test count differs from approved budget")
    return rows
