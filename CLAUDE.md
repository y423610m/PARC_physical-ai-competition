# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Workspace overview

Workspace for the PARC 2026 robot AI competition (Track 1: vision-language-action policy controlling a robot arm in LIBERO/MuJoCo simulation).

- `PARC2026_pre/` — the official self-evaluation kit distributed by the organizers (git repo). Reproduces the production Track 1 grading pipeline locally. Docs are in Japanese. Treat the pipeline/validator code as read-only reference; local change: `setup.sh` was converted from pip to **uv**.
- `train0/` — our training workspace: SmolVLA fine-tuning (`train.py`), rollout visualization (`visualize.py`), and the submission policy server (`policy_server.py` + `model_weights/`).
- Package management is **uv** (uv provisions Python 3.10 for the eval venv; no system 3.10 needed). **pixi** manages the workspace: `pixi.toml` at the root defines the day-to-day tasks, and `pixi global` supplies system libs (imagemagick, mesalib, ffmpeg).

## Commands

```bash
# Day-to-day tasks (from workspace root; extra args pass through after --)
pixi run train                 # LoRA train → merge into train0/model_weights/model
pixi run train -- --resume --steps 20000 --batch-size 4   # continue from existing weights
pixi run eval                  # start policy server + evaluate Track 1 (server auto-stopped)
pixi run eval -- --n-episodes 5 --tasks <task_id>
pixi run viz -- --task <task_id> --episodes 2    # rollout video + trajectory plots → train0/viz/
MODEL_DIR=$PWD/train0/outputs/base_model pixi run viz   # visualize different weights (also works for eval)
pixi run zip                   # build timestamped submission zip + static validation (submission-latest.zip symlink)
pixi run docker-eval           # end-to-end test of the latest zip in the production-parity Docker image
pixi run rl-loop               # automated RL self-improvement: (collect → build-dataset → train → eval) × N rounds with regression rollback
pixi run collect / build-dataset   # the individual RL-loop stages (see train0/README.md)
```

```bash
# One-time setup of the eval environment (venv/, LIBERO-plus clone+patch, assets; 10–20 min)
cd PARC2026_pre && bash setup.sh
source env.sh                      # every shell that runs evaluation (activates venv, sets PYTHONPATH/LIBERO_ROOT)

# Start a policy server (template returns random actions; train0 serves SmolVLA)
python submission_template/policy_server.py --port 8000
cd train0 && uv run policy_server.py --port 8000     # train0 has its own uv venv (Python 3.12, lerobot)

# Evaluate against a running server (from PARC2026_pre, inside env.sh venv)
python -m pipeline --server-url http://localhost:8000 --track track1 --n-episodes 2 --max-steps 600
python -m pipeline --server-url http://localhost:8000 --track track1 --tasks <task_id>   # single task
python -m pipeline --dry-run                          # random policy, no server needed

# Validate a submission (static checks + boot smoke test; run before submitting)
python validate_submission.py my_submission.zip            # or a directory
python validate_submission.py my_submission.zip --static   # static only, fast

# End-to-end zip evaluation (unzip → install deps → evaluate, same as production)
python evaluate.py my_submission.zip --n-episodes 2

# Harness unit tests
python -m pytest tests/ -x -q
python -m pytest tests/test_evaluate_result.py -q          # single file
```

Results land in `PARC2026_pre/results/<submission_id>.json` (success rate, steps, trajectory metrics).

## Architecture

Evaluation is a client-server split over HTTP:

1. `pipeline/cli.py` (`python -m pipeline`) builds an `EvaluationPipeline` (`pipeline/pipeline.py`) and a `RemotePolicyClient` (`pipeline/remote_policy.py`) pointing at the participant's policy server.
2. `EnvironmentManager` (`pipeline/environment.py`) registers the Track 1 suite `libero_t1` via `compe/t1/register.py` (task list in `compe/t1/T1_TASKS.csv`, tasks drawn from libero_spatial/object/goal with perturbations) and creates LIBERO-plus `OffScreenRenderEnv`s.
3. `RolloutExecutor` (`pipeline/rollout.py`) runs episodes: per step it sends the full env observation dict to the server's `/act` (msgpack) and applies the returned action. `policy.reset(instruction, seed)` is called at each episode start (`POST /reset`).
4. `Scorer` (`pipeline/scorer.py`) aggregates success rate + trajectory metrics (path length, jerk, SPARC).

The policy server (see `PARC2026_pre/submission_template/policy_server.py`) exposes `GET /health`, `POST /reset`, `POST /act`. Only the `MyPolicy` class may be edited; the FastAPI/serialization scaffolding is fixed. Observations include `agentview_image` and `robot0_eye_in_hand_image` (128×128×3 uint8), `robot0_joint_pos` (7), `robot0_eef_pos` (3), `robot0_eef_quat` (4), `robot0_gripper_qpos` (2). Action is float32 shape (7,): `[dx, dy, dz, droll, dpitch, dyaw, gripper]`.

Hard constraints (identical to production grading):

- **10 s per `/act`/`/reset` request** — a single overrun fails the whole track (score 0). Action-chunking policies only pay inference on the "heavy" request, so the real bound is one chunk inference ≤ 10 s.
- **Success = task goal reached AND no collision.** Any object other than the task's `:obj_of_interest` displaced > 1 mm (sum of |Δxyz|, max over the episode) fails the episode — even if moved back.
- Submission zip = `policy_server.py` + `requirements.txt` + optional `model_weights/`, ≤ 20 GB. `requirements.txt` must not use `git+`/`--index-url` (grading env blocks external network — put all weights in `model_weights/`).
- **The grader installs requirements and runs the server with Python 3.10** (`sys.executable` in `evaluate.py`), but `lerobot==0.6.0` requires Python ≥3.12 on PyPI. Solution in train0: lerobot 0.6.0 is **vendored** at `train0/vendor/lerobot` with small 3.10-compat patches (PEP 695 generics → `typing.Generic`/`TypeVar` in 4 files; 3.11+ `typing` names → `typing_extensions`); `requirements.txt` lists only lerobot's deps. `MyPolicy` prepends `vendor/` to `sys.path`.
- Offline gotcha: the model's saved `tokenizer_processor` step downloads from HF Hub by default — `MyPolicy` overrides `tokenizer_name` to the vendored `model_weights/vlm/`. Test offline behavior with `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1` and an empty `HF_HOME`.
- Production grading uses a **different, partly unpublished task set**; local success rates on the 4 example tasks are only a smoke signal.

## Machine-specific notes

- No system Python 3.10 (uv provisions it) and no sudo apt — system-level libs come from **pixi global** (`imagemagick` for LIBERO's wand dependency, `mesalib` for headless rendering).
- When `nvidia-smi` fails (GPU driver mismatch as of 2026-08-02), `setup.sh` writes a **Mesa software-EGL fallback** into `env.sh` (`MUJOCO_GL=egl` + mesalib paths + `MUJOCO_EGL_DEVICE_ID=<software device>`). After the GPU is fixed, re-run `bash setup.sh` (fast, idempotent) to regenerate `env.sh` without it.
- SmolVLA model conventions (verified against LeRobot source + model files): images must be rotated **180°** (`arr[::-1, ::-1]`, HuggingFaceVLA/libero camera convention, applied env-side by `LiberoProcessorStep` — NOT in the saved policy preprocessor); state = `[eef_pos(3), quat→axis-angle(3), gripper_qpos(2)]` (8-dim — the `(6,)` in config.json is a stale pretraining artifact, the normalizer stats tensors are 8-dim); input keys are the rename-map sources (`observation.images.front`/`wrist` for the base model); `task` is a list of strings.

## Training (train0/)

Based on `PARC2026_pre/examples/smolvla_libero_spatial_lora.ipynb`: start from `lerobot/smolvla_libero_plus` (LeRobot v0.6.0), LoRA fine-tune on episodes from the `lerobot/libero_plus` dataset via `lerobot-train`, then merge the LoRA adapter back into the base weights and save a plain LeRobot model that `MyPolicy` loads from `model_weights/model/`. The eval venv (Python 3.10, CPU torch) and the train0 venv (Python 3.12, GPU torch + lerobot) are deliberately separate — LIBERO's pinned deps conflict with lerobot's. `visualize.py` therefore runs in the *eval* venv and talks to the policy server over HTTP, mirroring production.
