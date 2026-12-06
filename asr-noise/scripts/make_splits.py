"""Step 1: download LibriSpeech dev/test-clean, check no speaker overlap, fix utterance IDs."""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import config, data

ap = argparse.ArgumentParser()
ap.add_argument("--data-root", default="data")
a = ap.parse_args()

nd, nt = data.check_speaker_disjoint(a.data_root)
print(f"speakers: dev-clean={nd}, test-clean={nt}, overlap=0 (verified)")
print("dev ids:", len(data.sample_ids("dev", config.N_DEV, a.data_root)))
print("test ids:", len(data.sample_ids("test", config.N_TEST, a.data_root)))
print("dev word-frequency table:", len(data.dev_word_freq(a.data_root)), "word types")
print("Saved to splits/. Commit these files.")
