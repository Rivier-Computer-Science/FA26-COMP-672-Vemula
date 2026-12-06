"""Cross-check of my own scorer against jiwer on real predictions (run after run_experiment).
Usage: python tests/validate_with_jiwer.py results/predictions_dev_whisper-tiny.jsonl"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import jiwer
from src.normalize import normalize
from src.score import align, counts

preds = [json.loads(l) for l in open(sys.argv[1])][:500]
mine = sum(sum(counts(align(normalize(p["ref"]), normalize(p["hyp"])))) for p in preds)
n = sum(len(normalize(p["ref"])) for p in preds)
theirs = jiwer.wer([" ".join(normalize(p["ref"])) for p in preds], [" ".join(normalize(p["hyp"])) for p in preds])
print(f"mine={mine / n:.5f} jiwer={theirs:.5f}")
assert abs(mine / n - theirs) < 1e-9, "scorers disagree"
