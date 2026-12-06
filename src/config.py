"""All experiment settings live here so every number in the report is traceable.

Values below are FIXED BEFORE looking at test-clean results (pre-registration).
"""
SAMPLE_SEED = 42            # seed for choosing utterance IDs
N_DEV = 100                 # dev-clean utterances (development decisions only)
N_TEST = 250                # test-clean utterances (final evaluation)
MAX_DURATION_S = 30.0       # Whisper's window; longer clips are excluded
SAMPLE_RATE = 16000

SNRS_DB = [20, 10, 5, 0]    # plus "clean" (no added noise)
NOISE_TYPES = ["white", "hum"]   # add "babble" for the optional harder noise
NOISE_SEEDS = [0, 1, 2]

PRIMARY_MODEL = "openai/whisper-tiny"
SECONDARY_MODEL = "openai/whisper-base"
SECONDARY_N = 100           # smaller subset for the secondary model comparison
MODEL_REVISION = None       # None = latest; the resolved commit hash is saved in results/run_info.json
BATCH_SIZE = 16

BOOTSTRAP_B = 10000
BOOTSTRAP_SEED = 0
RARE_MAX_FREQ = 2           # dev-clean frequency <= this counts as "rare"
LONG_WORD_CHARS = 8         # >= this many letters counts as "long"

OPENSLR_URLS = {
    "dev": "https://www.openslr.org/resources/12/dev-clean.tar.gz",
    "test": "https://www.openslr.org/resources/12/test-clean.tar.gz",
}
SPLIT_DIRS = {"dev": "dev-clean", "test": "test-clean"}
