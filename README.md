# PARC 2026 Track 1 — SmolVLA self-improvement pipeline

My entry for the **[Physical AI Competition (PARC 2026)](https://weblab.t.u-tokyo.ac.jp/physical-ai-competition)**,
hosted by the Matsuo Lab, University of Tokyo — a vision-language-action policy for the
preliminary round's Track 1 (robot manipulation in LIBERO / MuJoCo), together with the whole
training and serving pipeline used to build it.

The preliminary round has now concluded, so this repository is published in full: the code,
the trained models, and an unedited engineering log of what worked, what failed, and why.
Submissions were graded on a partly undisclosed task set by an
[official evaluation kit](https://github.com/matsuolab/PARC2026_pre), which is fetched at
setup time rather than vendored here.

**Final leaderboard score: 0.2355** — 4.7× the 0.05 obtained by the stock base model with the
kit's reference serving code, reached without changing the base model class (SmolVLA, 450 M params).

| Submission | Weights | Serving | Score |
|---|---|---|---|
| Stock base model, reference serving | `lerobot/smolvla_libero_plus` | 50-step chunk, raw | 0.05 |
| Base + action smoothing | base | 25-step replan + EMA | 0.148 |
| Self-imitation (RL v2) | self-collected rollouts | 25-step replan + EMA | 0.1495 |
| Self-imitation → DPO → self-imitation | SI/DPO loop | 25-step replan + EMA | 0.1945 |
| **Same weights + temporal ensembling** | **SI/DPO loop** | **overlapping-chunk ensemble** | **0.2355** |

Scoring counts an episode as successful only if the task goal is reached **and** no
non-target object is displaced by more than 1 mm; trajectory quality (jerk, SPARC, path
length) is also weighted.

## Method

Two independent axes turned out to matter, and both are reproducible here.

**1. Weights — alternating self-imitation and preference learning.**
The policy rolls out in the simulator across the full perturbation space; episodes are kept
only if they satisfy the grader's exact criterion (goal reached **and** zero collision), then
imitated. Because rejection sampling only *omits* collisions rather than penalising them, the
loop alternates with a DPO-style contrastive stage whose negatives are the
*goal-reached-but-collided* episodes — the behaviour worth punishing:

```
loss = softplus( β·[ (L_pos − L_pos_ref) − (L_neg − L_neg_ref) ] ) + α·L_pos
```

`L` is SmolVLA's per-sample flow-matching loss and the reference is a frozen copy of the
current weights, which bounds drift away from the base policy — empirically the single
largest cause of catastrophic failure on the hidden test set.

**2. Serving — temporal ensembling.** SmolVLA emits 50-step action chunks. Executing a chunk
open-loop means the last actions were computed from a 2.5-second-old observation, and every
chunk boundary is a discontinuity that shows up directly in the jerk/SPARC score terms.
Instead, a fresh chunk is predicted every `k` steps and all chunks covering the current
timestep are averaged with exponentially decaying weights. This alone was worth +21 % on the
leaderboard (0.1945 → 0.2355).

A local sweep on held-out perturbation variants found `k=3, m=0.15` (63.3 % clean success)
better still than the submitted `k=3, m=0.05` (56.7 %) — projecting to roughly 0.26 — but the
submission budget ran out before it could be verified. It is the highest-confidence
improvement left on the table.

## Repository layout

```
train0/, train1/          two identical workspaces (train0 = stable line, train1 = experiments)
  policy_server.py        the submission itself: FastAPI server + SmolVLA inference + serving layer
  collect.py              rollout collection, scored with the grader's success criterion
  build_dataset.py        rollouts → LeRobot dataset (with instruction paraphrasing)
  train.py                LoRA fine-tune → merge (bf16 restore, permission fixes)
  train_dpo.py            reference-anchored contrastive trainer (collision penalty)
  si_dpo_loop.py          the alternating loop, with held-out gates and auto-rollback
  rl_loop.py              pure self-imitation loop
  instruction_bank.py     curated instruction paraphrases (~10 per pattern)
  libero_naming.py        LIBERO-plus virtual task-name handling (see Findings)
  vendor/lerobot/         lerobot 0.6.0, patched for Python 3.10 (see vendor/README.md)
pixi.toml                 task runner: train / eval / viz / collect / rl-loop / tb / zip / docker-eval
FINDINGS.md               full engineering log: every submission, score, and root cause (Japanese)
REPORT.md                 competition report for the submitted model (Japanese)
```

## Quick start

Requires [pixi](https://pixi.sh), [uv](https://docs.astral.sh/uv/), an NVIDIA GPU, and the
[competition kit](https://github.com/matsuolab/PARC2026_pre) checked out at `PARC2026_pre/`
(not included here).

```bash
cd PARC2026_pre && bash setup.sh   # evaluation environment (one time, 10–20 min)

pixi run train                     # LoRA fine-tune → merged model
pixi run collect                   # collect collision-free rollouts with the current policy
pixi run rl-loop                   # self-imitation loop with held-out gating + rollback
pixi run eval                      # score against the kit's Track 1 tasks
pixi run zip                       # build a submission archive (blocks if validation fails)
pixi run docker-eval               # end-to-end check in a production-parity image
```

`pixi run zip` refuses to emit an archive that does not boot: it builds the zip, then starts
the server from it in an offline Python 3.10 venv and runs the `/health` → `/reset` → `/act`
smoke test. Two submissions were lost to unvalidated archives before this gate existed.

## Pretrained models

Model archives are attached to the [releases](../../releases) rather than committed, since
each is roughly 690 MB. Every archive is a complete, self-contained submission — policy
server, weights, vendored dependencies and offline tokenizer assets:

| Asset | Score | Notes |
|---|---|---|
| `submission_20260814_173519.zip` | **0.2355** | SI→DPO→SI weights + temporal ensembling |
| `submission_20260812_013431.zip` | 0.1495 | pure self-imitation lineage, no DPO stage |

```bash
unzip submission_20260814_173519.zip -d policy && cd policy
pip install -r requirements.txt
python policy_server.py --port 8000
```

## Findings worth carrying elsewhere

The detailed log is in [`FINDINGS.md`](FINDINGS.md); the parts that generalise:

- **The local proxy metric can anti-correlate with the real objective.** Optimising against
  the four public example tasks twice produced large local gains and real production losses.
  Only a held-out sweep over the full perturbation space (~90–180 episodes) tracked reality.
- **Fine-tuning damage concentrates where you cannot measure it.** Models that matched the
  base policy on 180 held-out episodes still scored exactly 0 on the hidden task set.
  Training anchored to the policy's *own* rollouts stayed safe; training toward foreign
  demonstrations, or with strong repulsion terms, did not.
- **The deployment environment deserves as much testing as the model.** Four separate
  zero-score submissions were caused by packaging, not policy: a Python version mismatch, an
  offline tokenizer fetch, a CUDA/CPU library conflict, and file permissions
  (`save_pretrained` writes `0600`; the grader runs the server as an unprivileged user).
- **Perturbations that appear to be missing may be synthesised at runtime.** Camera-viewpoint
  variants — 56 % of the task space — have no `.bddl` files and were silently skipped by an
  existence check for days. They are generated by the environment from the task name.

## License

Apache License 2.0 — see [`LICENSE`](LICENSE). Third-party components and the base model
weights are attributed in [`NOTICE`](NOTICE); the vendored lerobot copy and its modifications
are documented in [`train0/vendor/README.md`](train0/vendor/README.md).
