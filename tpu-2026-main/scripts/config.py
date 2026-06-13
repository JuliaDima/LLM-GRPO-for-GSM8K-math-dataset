"""Single source of truth for hyperparameters and paths.

Everything in this file is a knob you might tune. Other scripts import from here
so a change in one place propagates everywhere.
"""
import os

OUTPUT_ROOT = os.environ.get("OUTPUT_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "outputs", "stability_run")))
TPU_DRIVER_LOG_DIR = os.environ.get("TPU_DRIVER_LOG_DIR", os.path.join(OUTPUT_ROOT, "tpu_logs"))
os.makedirs(TPU_DRIVER_LOG_DIR, exist_ok=True)
os.environ.setdefault("TPU_LOG_DIR", TPU_DRIVER_LOG_DIR)
os.environ.setdefault("TPU_DRIVER_LOG_DIR", TPU_DRIVER_LOG_DIR)
os.environ.setdefault("GLOG_log_dir", TPU_DRIVER_LOG_DIR)

import jax


def _env_flag(name: str, default: str) -> bool:
    return os.environ.get(name, default).strip().lower() in {"1", "true", "yes", "on"}


# ====== Model ======
MODEL_ID = "google/gemma-3-1b-it"
GEMMA_TOKENIZER_PATH = "gs://gemma-data/tokenizers/tokenizer_gemma3.model"

# ====== Data ======
TRAIN_DATA_DIR = "./data/train"
TEST_DATA_DIR = "./data/test"
TRAIN_FRACTION = 0.9
DATA_SOURCE = os.environ.get("DATA_SOURCE", "tfds")  # "tfds" or "kaggle"

# ====== LoRA (parameter-efficient finetuning) ======
# Only the LoRA adapters are trained; the base model is frozen and shared with
# the reference model. Smaller rank => fewer trainable params, smaller KL drift.
RANK = 64
ALPHA = 64.0

# ====== Sharding (TPU mesh) ======
NUM_TPUS = len(jax.devices())
if NUM_TPUS == 8:
    MESH_COUNTS = (1, 4)
elif NUM_TPUS == 4:
    MESH_COUNTS = (1, 4)
elif NUM_TPUS == 1:
    MESH_COUNTS = (1, 1)
else:
    raise ValueError(f"Unsupported number of TPUs: {NUM_TPUS}")

MESH = [MESH_COUNTS, ("fsdp", "tp")]

# ====== Generation during GRPO rollouts ======
MAX_PROMPT_LENGTH = 256
TOTAL_GENERATION_STEPS = 768
TEMPERATURE = 0.7          # lower rollout randomness to reduce collapse risk
TOP_P = 0.95
TOP_K = 50
NUM_GENERATIONS = 2        # keep G fixed for a cleaner compute comparison

# ====== GRPO loss ======
NUM_ITERATIONS = 1         # mu — PPO-style inner optimisation passes per batch
BETA = float(os.environ.get("BETA", "0.10"))                # modestly stronger anchor to reference policy
EPSILON = float(os.environ.get("EPSILON", "0.2"))              # PPO-style clip range

# ====== Training ======
TRAIN_MICRO_BATCH_SIZE = 1
NUM_BATCHES = 3738
NUM_TEST_BATCHES = 64
EVAL_EVERY_N_STEPS = 64
NUM_EPOCHS = 1
DEFAULT_MAX_STEPS = int(NUM_BATCHES * NUM_ITERATIONS * TRAIN_FRACTION * NUM_EPOCHS)
MAX_STEPS = int(os.environ.get("MAX_STEPS", str(DEFAULT_MAX_STEPS)))
ENABLE_WALL_TIME_CAP = _env_flag("ENABLE_WALL_TIME_CAP", "1")
WALL_TIME_LIMIT_HOURS = float(os.environ.get("WALL_TIME_LIMIT_HOURS", "5.0"))

# ====== Optimiser ======
LEARNING_RATE = 1e-6
B1 = 0.9
B2 = 0.99
WEIGHT_DECAY = 0.1
WARMUP_STEPS = 0.1 * MAX_STEPS
MAX_GRAD_NORM = 0.1        # tight clipping keeps KL well-behaved

# ====== Reward shaping ======
FORMAT_TAG_REWARD = float(os.environ.get("FORMAT_TAG_REWARD", "0.5"))
FORMAT_TAG_PENALTY = float(os.environ.get("FORMAT_TAG_PENALTY", "0.15"))
SHORT_OUTPUT_PENALTY_WEIGHT = float(os.environ.get("SHORT_OUTPUT_PENALTY_WEIGHT", "1.5"))
SHORT_OUTPUT_MIN_WORDS = int(os.environ.get("SHORT_OUTPUT_MIN_WORDS", "20"))
SHORT_OUTPUT_PENALTY_MAX = float(os.environ.get("SHORT_OUTPUT_PENALTY_MAX", "1.5"))
LONG_OUTPUT_PENALTY_WEIGHT = float(os.environ.get("LONG_OUTPUT_PENALTY_WEIGHT", "0.75"))
LONG_OUTPUT_TARGET_WORDS = int(os.environ.get("LONG_OUTPUT_TARGET_WORDS", "220"))
LONG_OUTPUT_PENALTY_MAX = float(os.environ.get("LONG_OUTPUT_PENALTY_MAX", "1.0"))

# ====== Checkpointing ======
# NOTE: /tmp is volatile. For long runs, point this at persistent storage.
INTERMEDIATE_CKPT_DIR = os.environ.get("INTERMEDIATE_CKPT_DIR", os.path.join(OUTPUT_ROOT, "intermediate_ckpt"))
CKPT_DIR = os.environ.get("CKPT_DIR", os.path.join(OUTPUT_ROOT, "ckpts"))
TENSORBOARD_DIR = os.environ.get("TENSORBOARD_DIR", os.path.join(OUTPUT_ROOT, "tensorboard", "grpo"))
SAVE_INTERVAL_STEPS = 500
MAX_TO_KEEP = 8
SAVE_BEST_EVAL_CHECK_ANSWER = _env_flag("SAVE_BEST_EVAL_CHECK_ANSWER", "1")
BEST_CHECK_ANSWER_DIRNAME = os.environ.get("BEST_CHECK_ANSWER_DIRNAME", "best_check_answer")

# ====== Inference presets ======
GENERATION_CONFIGS = {
    "greedy":   {"temperature": None, "top_k": 1,    "top_p": None},
    "standard": {"temperature": 0.7,  "top_k": 50,   "top_p": 0.95},
    "liberal":  {"temperature": 0.85, "top_k": 2000, "top_p": 1.0},
}

# ====== W&B ======
# Set WANDB_RUN_ID in env to resume an existing run (e.g. "bnh9ttlt").
# Project + entity must match the existing run, otherwise wandb won't find it.
WANDB_PROJECT = os.environ.get("WANDB_PROJECT", "tunix")
WANDB_ENTITY = os.environ.get("WANDB_ENTITY")
WANDB_RUN_ID = os.environ.get("WANDB_RUN_ID", None)
