"""Atomic metadata, identity checks, and external model storage."""
import contextlib
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time
import unicodedata

ROOT = Path(__file__).resolve().parents[1]

def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    separators=(",", ":")).encode()).hexdigest()

def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def norm(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())

def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))

def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix="." + path.name, dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)

def read_rows(path):
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]

def write_rows(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".partial")
    with tmp.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)

def seed_for(*items):
    return int(digest(items)[:8], 16) % (2**31)

def config(path):
    cfg = read_json(path)
    for key in ("prepared", "run_dir", "source", "legacy_exclusion"):
        p = Path(cfg[key]).expanduser()
        cfg[key] = str((ROOT / p).resolve() if not p.is_absolute() else p.resolve())
    for key in ("hf_cache", "weight_root"):
        cfg[key] = str(Path(cfg[key]).expanduser().resolve())
        if inside(cfg[key], ROOT) or inside(cfg[key], ROOT.parent):
            raise ValueError("Weights/cache must be outside the G4 project tree")
    if cfg["kind"] not in ("exploratory", "validation", "formal"):
        raise ValueError("Unknown experiment kind")
    n = cfg["pool_size"]
    budgets = [round(n * v) for v in cfg["fractions"]]
    if sorted(set(budgets)) != budgets or budgets[-1] >= n or budgets[0] < 2:
        raise ValueError("Fractions must be unique increasing budgets below 100%")
    if len(set(cfg["seeds"])) != len(cfg["seeds"]):
        raise ValueError("Repeated seeds")
    if cfg["model"]["backend"] == "tiny-bert" and cfg["kind"] != "validation":
        raise ValueError("Random tiny BERT is validation-only")
    if cfg["kind"] == "formal" and cfg["model"]["backend"] != "bert":
        raise ValueError("Formal protocol requires the specified pretrained BERT")
    return cfg

def inside(path, parent):
    try:
        Path(path).resolve().relative_to(Path(parent).resolve())
        return True
    except ValueError:
        return False

def weight_dir(cfg, *parts):
    root = Path(cfg["weight_root"]).resolve()
    dest = root.joinpath(*map(str, parts)).resolve()
    if not inside(dest, root) or inside(dest, ROOT.parent):
        raise ValueError("Unsafe weight destination")
    dest.parent.mkdir(parents=True, exist_ok=True)
    return dest

def code_hash():
    return digest({str(p.relative_to(ROOT)): sha256(p)
                   for p in sorted(list((ROOT / "g4").glob("*.py")) + [ROOT / "scripts" / n for n in ("cluster_worker.py","cluster_job.sh","gpu_acceptance.py") if (ROOT / "scripts" / n).exists()])})

def identity(cfg):
    manifest = read_json(Path(cfg["prepared"]) / "manifest.json")
    return digest({"config": cfg, "manifest": manifest, "code": code_hash()})

@contextlib.contextmanager
def process_lock(directory, blocking=False):
    import fcntl
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".process.lock").open("a") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
        except BlockingIOError:
            raise RuntimeError("Another process is using this run")
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)

def event(path, record):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"time": time.time(), **record}, allow_nan=False) + "\n")
        f.flush()
        os.fsync(f.fileno())
