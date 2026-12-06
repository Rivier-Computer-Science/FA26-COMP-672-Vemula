"""Step 2: add noise, transcribe with Whisper, append to a resumable predictions file."""
import argparse, json, os, platform, sys, time, zlib
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from src import config, data
from src.noise import make_noise, mix_at_snr, measured_snr_db

ap = argparse.ArgumentParser()
ap.add_argument("--split", choices=["dev", "test"], required=True)
ap.add_argument("--model", default=config.PRIMARY_MODEL)
ap.add_argument("--n", type=int, default=None, help="use only the first n saved IDs (timing / secondary model)")
ap.add_argument("--noises", nargs="+", default=config.NOISE_TYPES)
ap.add_argument("--snrs", nargs="+", type=int, default=config.SNRS_DB)
ap.add_argument("--seeds", nargs="+", type=int, default=config.NOISE_SEEDS)
ap.add_argument("--data-root", default="data")
ap.add_argument("--out", default="results")
a = ap.parse_args()

ids = json.load(open(f"splits/{a.split}_ids.json"))
if a.n:
    ids = ids[:a.n]
utts = data.load_utterances(a.split, ids, a.data_root)
pool = [u["audio"] for u in utts] if "babble" in a.noises else None

from src.transcribe import Transcriber
tr = Transcriber(a.model, config.MODEL_REVISION)
short = a.model.split("/")[-1]
os.makedirs(a.out, exist_ok=True)
pred_path = f"{a.out}/predictions_{a.split}_{short}.jsonl"
done = set()
if os.path.exists(pred_path):
    for l in open(pred_path):
        p = json.loads(l); done.add((p["utt_id"], p["noise"], p["snr"], p["seed"]))

conds = [("clean", None, 0)] + [(n, s, sd) for n in a.noises for s in a.snrs for sd in a.seeds]
t0 = time.time(); new = 0
for noise, snr, seed in conds:
    todo = [u for u in utts if (u["id"], noise, snr, seed) not in done]
    for i in range(0, len(todo), config.BATCH_SIZE):
        batch = todo[i:i + config.BATCH_SIZE]
        audios = []
        for u in batch:
            if noise == "clean":
                audios.append(u["audio"]); continue
            rng = np.random.default_rng(zlib.crc32(f"{u['id']}|{noise}|{seed}".encode()))
            others = [x for x in pool if x is not u["audio"]] if pool else None
            nz = make_noise(noise, len(u["audio"]), rng, babble_pool=others)
            mixed, scaled = mix_at_snr(u["audio"], nz, snr)
            assert abs(measured_snr_db(u["audio"], scaled) - snr) < 0.1
            audios.append(mixed)
        hyps = tr(audios)
        with open(pred_path, "a") as f:
            for u, h in zip(batch, hyps):
                f.write(json.dumps(dict(model=a.model, split=a.split, utt_id=u["id"], noise=noise,
                                        snr=snr, seed=seed, ref=u["ref"], hyp=h,
                                        dur_s=round(len(u["audio"]) / config.SAMPLE_RATE, 2))) + "\n")
        new += len(batch)
    print(f"done {noise} snr={snr} seed={seed} | {new} new transcriptions, {time.time()-t0:.0f}s", flush=True)

import torch, transformers
info_path = f"{a.out}/run_info.json"
info = json.load(open(info_path)) if os.path.exists(info_path) else {}
info[f"{a.split}/{short}"] = dict(model=a.model, resolved_commit=tr.commit, device=tr.device,
    new_transcriptions=new, seconds=round(time.time() - t0), python=platform.python_version(),
    torch=torch.__version__, transformers=transformers.__version__, numpy=np.__version__,
    machine=platform.platform(), processor=platform.processor(),
    gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
json.dump(info, open(info_path, "w"), indent=1)
