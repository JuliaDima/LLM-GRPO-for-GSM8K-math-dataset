"""Single source of truth for hyperparameters and paths.

Everything in this file is a knob you might tune. Other scripts import from here
so a change in one place propagates everywhere.
"""
import os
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
SHUFFLE_SEED = int(os.environ.get("SHUFFLE_SEED", "42"))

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
TEMPERATURE = float(os.environ.get("TEMPERATURE", "0.9"))
TOP_P = float(os.environ.get("TOP_P", "1.0"))
TOP_K = int(os.environ.get("TOP_K", "50"))
NUM_GENERATIONS = int(os.environ.get("NUM_GENERATIONS", "2"))  # G in the GRPO paper

# ====== GRPO loss ======
NUM_ITERATIONS = 1         # mu — PPO-style inner optimisation passes per batch
BETA = float(os.environ.get("BETA", "0.08"))                # KL penalty coefficient (anchors to reference model)
EPSILON = float(os.environ.get("EPSILON", "0.2"))              # PPO-style clip range
ADVANTAGE_ESTIMATOR = os.environ.get("ADVANTAGE_ESTIMATOR", "grpo")

# Optional reward-shaping variant. Zero weight preserves the baseline exactly.
LENGTH_PENALTY_WEIGHT = float(os.environ.get("LENGTH_PENALTY_WEIGHT", "0.0"))
LENGTH_PENALTY_TARGET_WORDS = int(os.environ.get("LENGTH_PENALTY_TARGET_WORDS", "220"))
LENGTH_PENALTY_MAX = float(os.environ.get("LENGTH_PENALTY_MAX", "2.0"))

# ====== Training ======
TRAIN_MICRO_BATCH_SIZE = 1
NUM_BATCHES = int(os.environ.get("NUM_BATCHES", "3738"))
NUM_TEST_BATCHES = int(os.environ.get("NUM_TEST_BATCHES", "64"))
EVAL_EVERY_N_STEPS = 64
NUM_EPOCHS = 1
DEFAULT_MAX_STEPS = int(NUM_BATCHES * NUM_ITERATIONS * TRAIN_FRACTION * NUM_EPOCHS)
MAX_STEPS = int(os.environ.get("MAX_STEPS", str(DEFAULT_MAX_STEPS)))
ENABLE_WALL_TIME_CAP = _env_flag("ENABLE_WALL_TIME_CAP", "1")
WALL_TIME_LIMIT_HOURS = float(os.environ.get("WALL_TIME_LIMIT_HOURS", "5.0"))

# ====== Optimiser ======
LEARNING_RATE = float(os.environ.get("LEARNING_RATE", "3e-6"))
B1 = 0.9
B2 = 0.99
WEIGHT_DECAY = 0.1
WARMUP_STEPS = 0.1 * MAX_STEPS
MAX_GRAD_NORM = 0.1        # tight clipping keeps KL well-behaved

# ====== Checkpointing ======
# NOTE: /tmp is volatile. For long runs, point this at persistent storage.
INTERMEDIATE_CKPT_DIR = "/tmp/content/intermediate_ckpt/"
CKPT_DIR = os.environ.get("CKPT_DIR", "/tmp/content/ckpts/")
TENSORBOARD_DIR = os.environ.get("TENSORBOARD_DIR", "/tmp/content/tmp/tensorboard/grpo")
SAVE_INTERVAL_STEPS = int(os.environ.get("SAVE_INTERVAL_STEPS", "500"))
MAX_TO_KEEP = int(os.environ.get("MAX_TO_KEEP", "4"))
SAVE_BEST_EVAL_CHECK_ANSWER = _env_flag("SAVE_BEST_EVAL_CHECK_ANSWER", "1")
BEST_CHECK_ANSWER_DIRNAME = os.environ.get("BEST_CHECK_ANSWER_DIRNAME", "best_check_answer")

# ====== Inference presets ======
GENERATION_CONFIGS = {
    "greedy":   {"temperature": None, "top_k": 1,    "top_p": None},
    "standard": {"temperature": 0.7,  "top_k": 50,   "top_p": 0.95},
    "liberal":  {"temperature": 0.85, "top_k": 2000, "top_p": 1.0},
}

# ====== W&B ======
# Set WANDB_RUN_ID in env to resume an existing run.
# Project + entity must match the existing run, otherwise wandb won't find it.
WANDB_PROJECT = os.environ.get("WANDB_PROJECT", "tunix")
WANDB_ENTITY = os.environ.get("WANDB_ENTITY")
WANDB_RUN_ID = os.environ.get("WANDB_RUN_ID", None)
WANDB_LOG_TRAIN_METRICS = os.environ.get("WANDB_LOG_TRAIN_METRICS", "1").lower() not in {
    "0", "false", "no",
}
