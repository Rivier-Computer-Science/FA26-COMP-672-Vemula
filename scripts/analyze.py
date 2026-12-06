"""Step 3: score predictions, bootstrap, categories, diagnostics, examples, figures."""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pandas as pd
from src import analysis, plots

ap = argparse.ArgumentParser()
ap.add_argument("--preds", required=True)
ap.add_argument("--tag", required=True, help="prefix for outputs, e.g. test_whisper-tiny")
ap.add_argument("--freq", default="splits/dev_word_freq.json")
ap.add_argument("--out", default="results")
ap.add_argument("--boot", type=int, default=10000)
a = ap.parse_args()

freq = json.load(open(a.freq))
preds = analysis.load_predictions(a.preds)
metrics, cats, scored, utts, arr = analysis.run_analysis(preds, freq, B=a.boot)
os.makedirs(f"{a.out}/figures", exist_ok=True)
metrics.to_csv(f"{a.out}/{a.tag}_metrics.csv", index=False)
cats.to_csv(f"{a.out}/{a.tag}_categories.csv", index=False)
summ = analysis.success_summary(metrics, cats)
json.dump(summ, open(f"{a.out}/{a.tag}_success_criterion.json", "w"), indent=1)

# error causes per condition (heuristic grouping)
rows = []
for (noise, snr) in sorted({k[:2] for k in scored}, key=lambda c: (c[0], -(c[1] or 0))):
    keys = [k for k in scored if k[:2] == (noise, snr)]
    ns = len({k[2] for k in keys})
    causes = {c: v / ns for c, v in analysis.error_causes(scored, keys).items()}
    rows.append(dict(noise=noise, snr=snr, **causes))
pd.DataFrame(rows).fillna(0).to_csv(f"{a.out}/{a.tag}_error_causes.csv", index=False)

for noise in sorted(set(metrics.noise) - {"clean"}):
    snr = int(metrics[metrics.noise == noise].snr.min())
    analysis.write_examples(scored, utts, f"{a.out}/{a.tag}_examples_{noise}_{snr}dB.md", noise, snr)
plots.plot_wer(metrics, f"{a.out}/figures/{a.tag}_wer_vs_snr.png")
plots.plot_categories(cats, f"{a.out}/figures/{a.tag}_categories.png")
plots.plot_sdi(metrics, f"{a.out}/figures/{a.tag}_error_types.png")

pd.set_option("display.width", 200)
print(metrics[["noise", "snr", "wer", "wer_ci_lo", "wer_ci_hi", "diff", "diff_ci_lo", "diff_ci_hi",
               "excludes_zero", "seed_wer_min", "seed_wer_max", "wer_minimal_norm"]].round(4).to_string(index=False))
print(json.dumps(summ, indent=1))
