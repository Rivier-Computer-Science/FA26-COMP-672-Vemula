import os, sys, tempfile, unittest
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from src.noise import make_noise, mix_at_snr, measured_snr_db
from src.normalize import normalize, minimal
from src.score import align, counts, wer_from_counts
from src.stats import paired_bootstrap_diff, bootstrap_rate_ci
from src.audio_guard import AudioError, prepare, load_clip


class TestNoise(unittest.TestCase):
    def test_snr_exact(self):
        rng = np.random.default_rng(0)
        speech = rng.standard_normal(16000 * 3) * 0.1
        for kind in ("white", "hum"):
            for snr in (20, 10, 5, 0):
                nz = make_noise(kind, 1000, np.random.default_rng(1))  # shorter -> must loop
                mixed, scaled = mix_at_snr(speech, nz, snr)
                self.assertAlmostEqual(measured_snr_db(speech, scaled), snr, delta=0.05)
                self.assertEqual(len(mixed), len(speech))

    def test_reproducible(self):
        a = make_noise("hum", 5000, np.random.default_rng(7))
        b = make_noise("hum", 5000, np.random.default_rng(7))
        self.assertTrue(np.array_equal(a, b))

    def test_hum_is_low_frequency(self):
        x = make_noise("hum", 16000, np.random.default_rng(0))
        spec = np.abs(np.fft.rfft(x)) ** 2; f = np.fft.rfftfreq(len(x), 1 / 16000)
        self.assertGreater(spec[f < 500].sum() / spec.sum(), 0.9)

    def test_babble(self):
        pool = [np.random.default_rng(i).standard_normal(8000) for i in range(6)]
        self.assertEqual(len(make_noise("babble", 12000, np.random.default_rng(0), babble_pool=pool)), 12000)


class TestNormalize(unittest.TestCase):
    def test_cases(self):
        self.assertEqual(normalize("Hello, World!"), ["hello", "world"])
        self.assertEqual(normalize("I have 2 dogs."), ["i", "have", "two", "dogs"])
        self.assertEqual(normalize("in 1850"), ["in", "eighteen", "fifty"])
        self.assertEqual(normalize("21"), ["twenty", "one"])
        self.assertEqual(normalize("1,000"), ["one", "thousand"])
        self.assertEqual(normalize("the 3rd time"), ["the", "third", "time"])
        self.assertEqual(normalize("3.5"), ["three", "point", "five"])
        self.assertEqual(normalize("Mr. Smith"), ["mister", "smith"])
        self.assertEqual(normalize("twenty-one"), ["twenty", "one"])
        self.assertEqual(normalize("don't 'quote'"), ["don't", "quote"])
        self.assertEqual(normalize("1905"), ["nineteen", "oh", "five"])
        self.assertEqual(normalize(""), [])

    def test_minimal(self):
        self.assertEqual(minimal("Hello, World"), ["hello,", "world"])


class TestScore(unittest.TestCase):
    def test_counts(self):
        self.assertEqual(counts(align("a b c d".split(), "a x c d e".split())), (1, 0, 1))
        self.assertEqual(counts(align("a b c".split(), "a c".split())), (0, 1, 0))
        self.assertEqual(counts(align("the cat sat".split(), "the cat sat down".split())), (0, 0, 1))
        self.assertEqual(counts(align(["a", "b"], [])), (0, 2, 0))       # empty hypothesis -> 100% WER
        self.assertEqual(wer_from_counts(2, 2), 1.0)
        self.assertEqual(counts(align([], ["a"])), (0, 0, 1))
        self.assertEqual(counts(align(["a"], ["a"])), (0, 0, 0))

    def test_matches_dynamic_programming_distance(self):
        rng = np.random.default_rng(0)
        for _ in range(200):
            r = list(rng.choice(list("abc"), rng.integers(0, 8)))
            h = list(rng.choice(list("abc"), rng.integers(0, 8)))
            s, d, i = counts(align(r, h))
            # independent edit-distance
            prev = list(range(len(h) + 1))
            for x in range(1, len(r) + 1):
                cur = [x]
                for y in range(1, len(h) + 1):
                    cur.append(min(prev[y] + 1, cur[-1] + 1, prev[y - 1] + (r[x - 1] != h[y - 1])))
                prev = cur
            self.assertEqual(s + d + i, prev[-1])


class TestStats(unittest.TestCase):
    def test_bootstrap(self):
        n = np.full(200, 10.0)
        clean = np.random.default_rng(0).binomial(10, 0.05, 200).astype(float)
        noisy = clean + 3
        d, lo, hi = paired_bootstrap_diff(noisy, clean, n, B=2000)
        self.assertAlmostEqual(d, 0.3); self.assertGreater(lo, 0.29)
        d, lo, hi = paired_bootstrap_diff(clean, clean, n, B=500)
        self.assertEqual((d, lo, hi), (0.0, 0.0, 0.0))
        r, lo, hi = bootstrap_rate_ci(clean, n, B=1000)
        self.assertTrue(lo <= r <= hi)


class TestGuards(unittest.TestCase):
    def test_invalid_audio(self):
        sr = 16000
        for bad in (np.zeros((0, 1), np.float32), np.zeros((sr, 1), np.float32),
                    np.full((sr, 1), np.nan, np.float32), np.ones((100, 1), np.float32) * .5,
                    np.ones((sr * 40, 1), np.float32) * .5):
            with self.assertRaises(AudioError):
                prepare(bad, sr)
        ok = prepare(np.random.default_rng(0).standard_normal((44100, 2)).astype(np.float32) * .1, 44100)
        self.assertEqual(ok.ndim, 1); self.assertEqual(len(ok), 16000)

    def test_bad_files(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(AudioError):
                load_clip(os.path.join(d, "missing.wav"))
            p = os.path.join(d, "corrupt.wav"); open(p, "wb").write(b"not audio at all")
            with self.assertRaises(AudioError):
                load_clip(p)
            p = os.path.join(d, "empty.wav"); open(p, "wb").write(b"")
            with self.assertRaises(AudioError):
                load_clip(p)


if __name__ == "__main__":
    unittest.main()
