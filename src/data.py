"""LibriSpeech loading from the official OpenSLR archives, with fixed, saved splits."""
import json
import os
import tarfile
import urllib.request
from collections import Counter

import numpy as np

from . import config
from .normalize import normalize


def ensure_split(split, root="data"):
    """Download and extract dev-clean / test-clean from openslr.org/12 if missing."""
    d = os.path.join(root, "LibriSpeech", config.SPLIT_DIRS[split])
    if os.path.isdir(d):
        return d
    os.makedirs(root, exist_ok=True)
    tar_path = os.path.join(root, os.path.basename(config.OPENSLR_URLS[split]))
    if not os.path.exists(tar_path):
        print(f"Downloading {config.OPENSLR_URLS[split]} ...")
        urllib.request.urlretrieve(config.OPENSLR_URLS[split], tar_path)
    print("Extracting ...")
    with tarfile.open(tar_path) as t:
        t.extractall(root)
    return d


def index_split(split, root="data"):
    """List every utterance: id, speaker, flac path, reference text."""
    base = ensure_split(split, root)
    items = []
    for spk in sorted(os.listdir(base)):
        for ch in sorted(os.listdir(os.path.join(base, spk))):
            cdir = os.path.join(base, spk, ch)
            with open(os.path.join(cdir, f"{spk}-{ch}.trans.txt")) as f:
                for line in f:
                    uid, text = line.strip().split(" ", 1)
                    items.append({"id": uid, "speaker": spk,
                                  "path": os.path.join(cdir, uid + ".flac"), "ref": text})
    return items


def read_audio(path):
    import soundfile as sf
    x, sr = sf.read(path, dtype="float32")
    assert sr == config.SAMPLE_RATE, f"expected 16 kHz, got {sr}"
    return x


def sample_ids(split, n, root="data", out_dir="splits"):
    """Choose n utterances (<= 30 s) with a fixed seed; save IDs so they are fixed forever."""
    import soundfile as sf
    path = os.path.join(out_dir, f"{split}_ids.json")
    if os.path.exists(path):
        return json.load(open(path))
    items = [it for it in index_split(split, root)
             if sf.info(it["path"]).duration <= config.MAX_DURATION_S]
    items.sort(key=lambda it: it["id"])
    rng = np.random.default_rng(config.SAMPLE_SEED)
    pick = sorted(rng.choice(len(items), size=n, replace=False).tolist())
    ids = [items[i]["id"] for i in pick]
    os.makedirs(out_dir, exist_ok=True)
    json.dump(ids, open(path, "w"), indent=1)
    return ids


def load_utterances(split, ids, root="data"):
    by_id = {it["id"]: it for it in index_split(split, root)}
    return [dict(by_id[i], audio=read_audio(by_id[i]["path"])) for i in ids]


def check_speaker_disjoint(root="data"):
    """Confirm dev-clean and test-clean share no speakers (no speaker leakage)."""
    dev = {it["speaker"] for it in index_split("dev", root)}
    test = {it["speaker"] for it in index_split("test", root)}
    overlap = dev & test
    assert not overlap, f"speaker overlap between dev and test: {sorted(overlap)}"
    return len(dev), len(test)


def dev_word_freq(root="data", out_dir="splits"):
    """Word frequencies over ALL dev-clean references (for the 'rare word' category)."""
    path = os.path.join(out_dir, "dev_word_freq.json")
    if os.path.exists(path):
        return json.load(open(path))
    c = Counter(w for it in index_split("dev", root) for w in normalize(it["ref"]))
    os.makedirs(out_dir, exist_ok=True)
    json.dump(dict(c), open(path, "w"))
    return dict(c)
