"""End-to-end test of scoring -> bootstrap -> categories -> plots on FAKE predictions
(no Whisper, no data download). Fake error rates grow with noise and hit long words first."""
import os, sys, tempfile, unittest
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from src import analysis, plots
from src.categories import FUNCTION_WORDS

FUNC = sorted(FUNCTION_WORDS)[:30]
LONG = ["extraordinary", "melancholy", "incomprehensible", "philosopher", "countenance", "magnificent"]
COMMON = ["house", "river", "green", "stone", "water", "light", "road", "king"]
NUMS = ["two", "five", "ten", "twenty"]


def fake(nutt=60, seed=0):
    rng = np.random.default_rng(seed); preds = []
    p_err = {None: .02, 20: .03, 10: .08, 5: .2, 0: .45}
    for u in range(nutt):
        words = [str(rng.choice(FUNC + COMMON * 2 + LONG + NUMS)) for _ in range(15)]
        ref = " ".join(words).upper()
        conds = [("clean", None, [0])] + [(n, s, [0, 1, 2]) for n in ("white", "hum") for s in (20, 10, 5, 0)]
        for noise, snr, seeds in conds:
            for sd in seeds:
                r = np.random.default_rng(hash((u, noise, snr, sd)) % 2**32)
                out = []
                for w in words:
                    pe = p_err[snr] * (2.0 if w in LONG else 0.6 if w in FUNC else 1.0) * (0.5 if noise == "hum" else 1)
                    x = r.random()
                    if x < pe * .5: out.append("zzz")
                    elif x < pe * .8: pass
                    elif x < pe: out += [w, "uh"]
                    else: out.append(w)
                hyp = ("".join(out[:1]).capitalize() + " " + " ".join(out[1:]) + ".").replace("two", "2")
                preds.append(dict(model="fake", split="test", utt_id=f"u{u:03d}", noise=noise, snr=snr,
                                  seed=sd, ref=ref, hyp=hyp))
    return preds


class TestPipeline(unittest.TestCase):
    def test_end_to_end(self):
        preds = fake()
        freq = {w: 50 for w in COMMON}
        metrics, cats, scored, utts, arr = analysis.run_analysis(preds, freq, B=300)
        self.assertEqual(len(utts), 60)
        w = metrics[metrics.noise == "white"].set_index("snr").wer
        self.assertTrue(w[20] < w[10] < w[5] < w[0])                     # WER rises as SNR falls
        self.assertLess(metrics[metrics.noise == "clean"].wer.iloc[0], 0.08)  # digit '2' handled by normalization
        row0 = metrics[(metrics.noise == "white") & (metrics.snr == 0)].iloc[0]
        self.assertTrue(row0.excludes_zero and row0.diff_ci_lo > 0)
        self.assertGreater(row0.seed_wer_max, 0); self.assertLessEqual(row0.seed_wer_min, row0.seed_wer_max)
        self.assertGreater(row0.wer_minimal_norm, row0.wer)              # normalization diagnostic
        lr = cats[(cats.noise == "white") & (cats.snr == 0) & (cats.category == "long_rare")].error_rate.iloc[0]
        fn = cats[(cats.noise == "white") & (cats.snr == 0) & (cats.category == "function")].error_rate.iloc[0]
        self.assertGreater(lr, fn)                                        # long/rare fail more
        s = analysis.success_summary(metrics, cats)
        self.assertIn("white", s); self.assertTrue(s["white"]["ci_excludes_zero_at_noisiest"])
        with tempfile.TemporaryDirectory() as d:
            plots.plot_wer(metrics, f"{d}/a.png"); plots.plot_categories(cats, f"{d}/b.png")
            plots.plot_sdi(metrics, f"{d}/c.png")
            analysis.write_examples(scored, utts, f"{d}/ex.md", "white", 0)
            self.assertTrue(all(os.path.getsize(f"{d}/{f}") > 0 for f in ("a.png", "b.png", "c.png", "ex.md")))
        causes = analysis.error_causes(scored, [k for k in scored if k[:2] == ("white", 0)])
        self.assertGreater(sum(causes.values()), 0)


if __name__ == "__main__":
    unittest.main()
