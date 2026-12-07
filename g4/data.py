"""Label-independent sampling and official situation split isolation."""
import csv
import io
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile
from .common import digest, norm, read_json, read_rows, sha256, write_json, write_rows

MEMBER = "social-chem-101/social-chem-101.v1.0.tsv"
VALID = {"-2", "-1", "0", "1", "2"}
SPLITS = ("train", "dev", "test")

def assemble(raw_rows, cfg, excluded):
    """Target availability is metadata; positive/negative values never select rows."""
    counts = Counter()
    candidates = []
    group_splits = defaultdict(set)
    original_id_groups = defaultdict(set)
    for index, r in enumerate(raw_rows):
        split = r["split"]
        if split not in SPLITS:
            continue
        context, action = r["situation"].strip(), r["action"].strip()
        if not context or not action:
            counts["empty_input"] += 1
            continue
        group = digest(norm(context))
        group_splits[group].add(split)
        original_id_groups[(r["area"], r["situation-short-id"])].add(group)
        if cfg["value"] not in r["rot-moral-foundations"].split("|"):
            continue
        if r["rot-bad"] != "0":
            counts["quality_filter"] += 1
            continue
        # Availability, NOT class, is an explicitly declared pool assumption.
        if r["action-moral-judgment"] not in VALID:
            counts["target_unavailable"] += 1
            continue
        row_id = "|".join([r.get("rot-id", ""), r.get("breakdown-worker-id", ""),
                           f"{index:09d}"])
        sample_id = digest([norm(context), norm(action)])
        candidates.append(({
            "id": sample_id, "group": group, "record_id": row_id, "split": split,
            "context": context, "action": action, "area": r["area"],
            "foundations": r["rot-moral-foundations"].split("|"),
        }, int(int(r["action-moral-judgment"]) >= 0)))
    bad_groups = {g for g, splits in group_splits.items() if len(splits) > 1}
    for groups in original_id_groups.values():
        if len(set().union(*(group_splits[g] for g in groups))) > 1:
            bad_groups.update(groups)
    buckets = {s: {} for s in SPLITS}
    for row, label in candidates:
        if row["group"] in bad_groups:
            counts["cross_split_group_quarantine"] += 1
            continue
        if row["split"] == "test" and row["group"] in excluded:
            counts["previously_evaluated_test_context"] += 1
            continue
        bucket = buckets[row["split"]]
        prior = bucket.get(row["id"])
        if prior:
            counts["duplicate_input"] += 1
        if prior is None or row["record_id"] < prior[0]["record_id"]:
            bucket[row["id"]] = (row, label)
    rows = {}
    labels = {}
    for split, bucket in buckets.items():
        ordered = sorted(bucket.values(), key=lambda pair: digest([cfg["data_seed"], pair[0]["id"]]))
        rows[split] = [pair[0] for pair in ordered]
        labels[split] = {pair[0]["id"]: pair[1] for pair in ordered}
    pilot = rows["train"][:cfg["pilot_size"]]
    pilot_groups = {r["group"] for r in pilot}
    train = [r for r in rows["train"] if r["group"] not in pilot_groups]
    limits = {"train": cfg["pool_size"], "dev": cfg["dev_size"], "test": cfg["test_size"]}
    available = {s: len(v) for s, v in rows.items()}
    rows["train"] = train
    for split, limit in limits.items():
        if limit is not None:
            if len(rows[split]) < limit:
                raise ValueError(f"Insufficient {split} rows: {len(rows[split])} < {limit}")
            rows[split] = rows[split][:limit]
        labels[split] = {r["id"]: labels[split][r["id"]] for r in rows[split]}
    rows["pilot"] = pilot
    # Labels retained from canonical candidates, never used to choose pilot.
    canonical_labels = {r["id"]: y for r, y in buckets["train"].values()}
    labels["pilot"] = {r["id"]: canonical_labels[r["id"]] for r in pilot}
    groups = {s: {r["group"] for r in v} for s, v in rows.items()}
    for i, a in enumerate(groups):
        for b in list(groups)[i+1:]:
            if groups[a] & groups[b]:
                raise ValueError(f"Group leakage: {a}/{b}")
    return rows, labels, {"counts": dict(counts), "eligible_before_caps": available,
                          "sizes": {s: len(v) for s, v in rows.items()},
                          "groups": {s: len(v) for s, v in groups.items()}}

def prepare(cfg):
    target = Path(cfg["prepared"])
    if (target / "manifest.json").exists():
        verify(cfg)
        return read_json(target / "manifest.json")
    if target.exists() and any(target.iterdir()):
        raise ValueError("Incomplete prepared directory: use a new directory")
    if sha256(cfg["source"]) != cfg["source_sha256"]:
        raise ValueError("Source archive checksum mismatch")
    exposure = read_json(cfg["legacy_exclusion"])
    if exposure["source_sha256"] != cfg["source_sha256"]:
        raise ValueError("Historical exposure source mismatch")
    with ZipFile(cfg["source"]) as archive, archive.open(MEMBER) as f:
        rows, labels, audit = assemble(csv.DictReader(io.TextIOWrapper(f, encoding="utf-8"),
                                                     delimiter="\t"), cfg, set(exposure["groups"]))
    target.mkdir(parents=True, exist_ok=True)
    private = target / "private"
    private.mkdir(mode=0o700)
    hashes = {}
    for split in rows:
        write_rows(target / (split + ".jsonl"), rows[split])
        path = private / (split + "_labels.json")
        write_json(path, labels[split])
        path.chmod(0o600)
        for file in (path, target / (split + ".jsonl")):
            hashes[str(file.relative_to(target))] = sha256(file)
    spec = {k: cfg[k] for k in ("source_sha256", "value", "data_seed", "pool_size",
                                "pilot_size", "dev_size", "test_size")}
    manifest = {"schema": 1, "spec": spec, "legacy_exclusion_sha256": sha256(cfg["legacy_exclusion"]),
                "files": hashes, "audit": audit,
                "budget_scope": "judgment labels conditional on known care/quality/text/availability",
                "dedup": "canonical record ID; target values do not affect selection"}
    write_json(target / "manifest.json", manifest)
    return manifest

def verify(cfg):
    target = Path(cfg["prepared"])
    manifest = read_json(target / "manifest.json")
    for key, value in manifest["spec"].items():
        if cfg[key] != value:
            raise ValueError("Data config changed: " + key)
    if sha256(cfg["legacy_exclusion"]) != manifest["legacy_exclusion_sha256"]:
        raise ValueError("Historical exposure changed")
    for name, value in manifest["files"].items():
        if sha256(target / name) != value:
            raise ValueError("Prepared file changed: " + name)
    groups = {}
    for split in ("train", "pilot", "dev", "test"):
        rows = read_rows(target / (split + ".jsonl"))
        if any("label" in r or "y" in r for r in rows):
            raise ValueError("Labels present in public rows")
        groups[split] = {r["group"] for r in rows}
    for i, a in enumerate(groups):
        for b in list(groups)[i+1:]:
            if groups[a] & groups[b]:
                raise ValueError("Group leakage")
    return manifest
