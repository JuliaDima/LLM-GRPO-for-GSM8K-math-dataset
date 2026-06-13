"""GRPO training entry point.

Run under tmux:
    tmux new -s tunix
    source ~/venvs/tunix/bin/activate
    cd ~/tpu-2026/scripts
    python train.py
    # detach: Ctrl-b d   # reattach: tmux attach -t tunix

Resuming a wandb run: set WANDB_RUN_ID in env (or pass --wandb-run-id).
Resuming from checkpoint: just point CKPT_DIR at the existing directory.
Tunix's RLCluster uses Orbax and will pick up the latest step in CKPT_DIR.
"""
import argparse
import inspect
import os
import time

import nest_asyncio
import optax
import wandb
from dotenv import load_dotenv

load_dotenv(os.path.expanduser("~/.env"))
load_dotenv()
from orbax import checkpoint as ocp
from tunix.rl import rl_cluster as rl_cluster_lib
from tunix.rl.grpo.grpo_learner import GRPOConfig, GRPOLearner
from tunix.rl.rollout import base_rollout
from tunix.sft import metrics_logger
from tunix.sft.checkpoint_manager import CheckpointManager

from config import (
    ADVANTAGE_ESTIMATOR,
    B1, B2,
    BEST_CHECK_ANSWER_DIRNAME,
    BETA,
    CKPT_DIR,
    DATA_SOURCE,
    ENABLE_WALL_TIME_CAP,
    EPSILON,
    EVAL_EVERY_N_STEPS,
    LEARNING_RATE,
    MAX_GRAD_NORM,
    MAX_PROMPT_LENGTH,
    MAX_STEPS,
    MAX_TO_KEEP,
    NUM_BATCHES,
    NUM_EPOCHS,
    NUM_GENERATIONS,
    NUM_ITERATIONS,
    NUM_TEST_BATCHES,
    SAVE_INTERVAL_STEPS,
    SAVE_BEST_EVAL_CHECK_ANSWER,
    TEMPERATURE,
    TENSORBOARD_DIR,
    TEST_DATA_DIR,
    TOP_K, TOP_P,
    TOTAL_GENERATION_STEPS,
    TRAIN_DATA_DIR,
    TRAIN_FRACTION,
    TRAIN_MICRO_BATCH_SIZE,
    WALL_TIME_LIMIT_HOURS,
    WANDB_ENTITY,
    WANDB_LOG_TRAIN_METRICS,
    WANDB_PROJECT,
    WANDB_RUN_ID,
    WARMUP_STEPS,
    WEIGHT_DECAY,
)
from data import build_train_val_test
from model import build_mesh, download_weights, load_base_model, get_lora_model, load_tokenizer
from rewards import REWARD_FNS


class WallTimeLimitReached(RuntimeError):
    """Raised when the configured wall-time budget has been exhausted."""


class TrainingControlHooks:
    """Shared training controls for time budget and best-checkpoint saving."""

    EVAL_CHECK_ANSWER_KEY = "rewards/eval/check_answer"

    def __init__(self):
        self._start_time = 0.0
        self._wall_time_seconds = WALL_TIME_LIMIT_HOURS * 60.0 * 60.0
        self._best_eval_check_answer = float("-inf")
        self._warned_missing_wandb = False
        self._best_checkpoint_manager = None

        if SAVE_BEST_EVAL_CHECK_ANSWER:
            best_ckpt_dir = os.path.join(CKPT_DIR, BEST_CHECK_ANSWER_DIRNAME)
            self._best_checkpoint_manager = CheckpointManager(
                root_directory=best_ckpt_dir,
                options=ocp.CheckpointManagerOptions(max_to_keep=1, save_interval_steps=1),
            )

    def on_train_start(self, trainer):
        self._start_time = time.perf_counter()

    def on_train_step_start(self, trainer):
        del trainer

    def on_eval_step_start(self, trainer):
        del trainer

    def on_train_end(self, trainer):
        del trainer

    def on_train_step_end(self, trainer, step, loss):
        del step, loss
        if not ENABLE_WALL_TIME_CAP:
            return
        elapsed_seconds = time.perf_counter() - self._start_time
        if elapsed_seconds < self._wall_time_seconds:
            return

        self._force_save_checkpoint(trainer, trainer.train_steps)
        raise WallTimeLimitReached(
            f"Reached wall-time cap of {WALL_TIME_LIMIT_HOURS:.2f} hours at "
            f"train step {trainer.train_steps}."
        )

    def on_eval_step_end(self, trainer, eval_loss):
        del eval_loss
        if not SAVE_BEST_EVAL_CHECK_ANSWER or self._best_checkpoint_manager is None:
            return

        eval_value = self._latest_eval_check_answer()
        if eval_value is None:
            return
        if eval_value <= self._best_eval_check_answer:
            return

        self._best_eval_check_answer = eval_value
        self._force_save_checkpoint(trainer, trainer.train_steps)
        self._best_checkpoint_manager.save(
            trainer.train_steps,
            trainer.model,
            trainer.optimizer,
            save_only_lora_params=getattr(trainer, "_lora_enabled", False),
            force=True,
            custom_metadata=trainer.custom_checkpoint_metadata(),
        )
        print(
            "Saved new best eval checkpoint: "
            f"step={trainer.train_steps} check_answer={eval_value:.4f}"
        )

    def close(self):
        if self._best_checkpoint_manager is not None:
            self._best_checkpoint_manager.close()

    def _force_save_checkpoint(self, trainer, step):
        trainer.checkpoint_manager.save(
            step,
            trainer.model,
            trainer.optimizer,
            save_only_lora_params=getattr(trainer, "_lora_enabled", False),
            force=True,
            custom_metadata=trainer.custom_checkpoint_metadata(),
        )

    def _latest_eval_check_answer(self):
        if wandb.run is None:
            if not self._warned_missing_wandb:
                print("W&B is unavailable; disabling best eval checkpoint tracking.")
                self._warned_missing_wandb = True
            return None

        metric = wandb.run.summary.get(self.EVAL_CHECK_ANSWER_KEY)
        if metric is None:
            return None
        try:
            return float(metric)
        except (TypeError, ValueError):
            return None


def login_services():
    load_dotenv(os.path.expanduser("~/.env"))
    load_dotenv()
    nest_asyncio.apply()  # tunix uses async; jupyter-style nesting helps in tmux too
    if os.environ.get("WANDB_API_KEY"):
        wandb.login(key=os.environ["WANDB_API_KEY"])
    if os.environ.get("HF_TOKEN"):
        os.system(f'hf auth login --token "{os.environ["HF_TOKEN"]}"')


def maybe_init_wandb(run_id: str | None):
    """Init wandb. If run_id is given we resume; otherwise a fresh run is created."""
    if not os.environ.get("WANDB_API_KEY"):
        print("WANDB_API_KEY not set — skipping wandb.")
        return None
    kwargs = {"project": WANDB_PROJECT}
    if WANDB_ENTITY:
        kwargs["entity"] = WANDB_ENTITY
    if run_id:
        # "allow" => resume if the run exists on the server, otherwise create
        # a new run with this id. "must" errors out if the run was never synced
        # (which is what happens if the previous training crashed before
        # wandb.init was reached).
        kwargs.update({"id": run_id, "resume": "allow"})
    return wandb.init(**kwargs)


def build_metrics_logging_options():
    kwargs = {"log_dir": TENSORBOARD_DIR, "flush_every_n_steps": 20}
    if WANDB_LOG_TRAIN_METRICS:
        kwargs.update(
            project_name=WANDB_PROJECT,
            backend_kwargs={"custom_backend": [ExistingWandbBackend]},
        )
    try:
        params = inspect.signature(metrics_logger.MetricsLoggerOptions).parameters
        supported = {k: v for k, v in kwargs.items() if k in params}
        return metrics_logger.MetricsLoggerOptions(**supported)
    except (TypeError, ValueError):
        return metrics_logger.MetricsLoggerOptions(
            log_dir=TENSORBOARD_DIR,
            flush_every_n_steps=20,
        )


def build_grpo_config():
    kwargs = {
        "num_generations": NUM_GENERATIONS,
        "num_iterations": NUM_ITERATIONS,
        "beta": BETA,
        "epsilon": EPSILON,
    }
    params = inspect.signature(GRPOConfig).parameters
    if "advantage_estimator" in params:
        kwargs["advantage_estimator"] = ADVANTAGE_ESTIMATOR
    elif ADVANTAGE_ESTIMATOR != "grpo":
        raise TypeError(
            "This Tunix GRPOConfig does not support ADVANTAGE_ESTIMATOR; "
            f"requested {ADVANTAGE_ESTIMATOR!r}."
        )
    return GRPOConfig(**kwargs)


def build_optimizer():
    schedule = optax.schedules.warmup_cosine_decay_schedule(
        init_value=0.0,
        peak_value=LEARNING_RATE,
        warmup_steps=WARMUP_STEPS,
        decay_steps=MAX_STEPS,
        end_value=0.0,
    )
    opt = optax.adamw(learning_rate=schedule, b1=B1, b2=B2, weight_decay=WEIGHT_DECAY)
    if MAX_GRAD_NORM is not None:
        opt = optax.chain(optax.clip_by_global_norm(max_norm=MAX_GRAD_NORM), opt)
    return opt


def build_cluster_config(mesh, optimizer, eos_tokens):
    return rl_cluster_lib.ClusterConfig(
        role_to_mesh={
            rl_cluster_lib.Role.ACTOR: mesh,
            rl_cluster_lib.Role.REFERENCE: mesh,
            rl_cluster_lib.Role.ROLLOUT: mesh,
        },
        rollout_engine="vanilla",
        offload_to_cpu=False,
        training_config=rl_cluster_lib.RLTrainingConfig(
            actor_optimizer=optimizer,
            eval_every_n_steps=EVAL_EVERY_N_STEPS,
            max_steps=MAX_STEPS,
            mini_batch_size=TRAIN_MICRO_BATCH_SIZE,
            train_micro_batch_size=TRAIN_MICRO_BATCH_SIZE,
            metrics_logging_options=build_metrics_logging_options(),
            checkpoint_root_directory=CKPT_DIR,
            checkpointing_options=ocp.CheckpointManagerOptions(
                save_interval_steps=SAVE_INTERVAL_STEPS, max_to_keep=MAX_TO_KEEP,
            ),
        ),
        rollout_config=base_rollout.RolloutConfig(
            max_tokens_to_generate=TOTAL_GENERATION_STEPS,
            max_prompt_length=MAX_PROMPT_LENGTH,
            kv_cache_size=MAX_PROMPT_LENGTH + TOTAL_GENERATION_STEPS + 256,
            temperature=TEMPERATURE, top_p=TOP_P, top_k=TOP_K,
            eos_tokens=eos_tokens,
        ),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default=DATA_SOURCE, choices=["tfds", "kaggle"])
    ap.add_argument("--wandb-run-id", default=WANDB_RUN_ID,
                    help="Pass an existing run id to resume.")
    args = ap.parse_args()

    login_services()
    # init wandb BEFORE the trainer because tunix sometimes hangs if wandb is
    # initialised mid-RLCluster construction (known bug).
    maybe_init_wandb(args.wandb_run_id)

    mesh = build_mesh()
    local_path, eos_tokens = download_weights()
    base, _ = load_base_model(local_path, mesh)
    lora = get_lora_model(base, mesh)
    tokenizer, eos_tokens = load_tokenizer(eos_tokens)

    train_ds, val_ds, _ = build_train_val_test(
        NUM_BATCHES, NUM_TEST_BATCHES, TRAIN_MICRO_BATCH_SIZE, TRAIN_FRACTION,
        NUM_EPOCHS, TRAIN_DATA_DIR, TEST_DATA_DIR, source=args.source,
    )
    print(f"Datasets: train={len(train_ds)} val={len(val_ds) if val_ds else 0}")

    optimizer = build_optimizer()
    cluster_cfg = build_cluster_config(mesh, optimizer, eos_tokens)
    grpo_cfg = build_grpo_config()

    rl_cluster = rl_cluster_lib.RLCluster(
        actor=lora, reference=base, tokenizer=tokenizer, cluster_config=cluster_cfg,
    )
    trainer = GRPOLearner(rl_cluster=rl_cluster, reward_fns=REWARD_FNS, algo_config=grpo_cfg)
    hooks = TrainingControlHooks()
    rl_cluster.actor_trainer.with_training_hooks(hooks)

    print(f"Starting GRPO training. CKPT_DIR={CKPT_DIR}  MAX_STEPS={MAX_STEPS}")
    interrupted = False
    try:
        trainer.train(train_ds, val_ds)
    except WallTimeLimitReached as exc:
        interrupted = True
        print(str(exc))
        rl_cluster.close()
    finally:
        hooks.close()

    if interrupted:
        print("Training stopped at the configured wall-time cap.")
    else:
        print("Training finished.")


if __name__ == "__main__":
    main()
