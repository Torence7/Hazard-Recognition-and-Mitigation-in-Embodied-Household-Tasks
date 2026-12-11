# SafetyALFRED post-training

This folder contains the experimental Qwen3-VL-4B-Instruct LoRA/GRPO pipeline,
its simulator bridge, data checks, checkpoint and Drive archiving, diagnostics,
and tests. The [report additions](../../docs/posttraining/README.md) describe
its implementation history, measured outcomes, and remaining gaps.

## Current evidence (11 December 2026)

- Multi-episode pilots executed real updates and resumed checkpoints. The
  six-episode evaluations did not establish improved safe task completion.
  A training pool is not a completed sweep of every episode.
- A single-episode run at temperature 0.8 stalled at update 8: repeated `none`
  responses produced equal rewards and zero group-relative advantages.
- Temperature 1.5 plus a consecutive-`none` penalty reached update 49 of 50.
  Late sampled attempts stopped using `none` but mostly repeated `GoTo`.
  Greedy tests on that same episode still failed task and hazard mitigation.
- A clean untouched-4B baseline is missing. The presentation's warning ladder
  used the **8B** model; those results cannot substitute for that baseline.
- The controlled action/checker test was prepared, but its live outcome has
  not been supplied. Validation recognition remains incomplete.

This source is a documented consolidation of the archived multi-episode snapshot
and later documented diagnostic changes. Account-specific preparation scripts
and experiment directory identifiers are omitted from this public snapshot. It does not claim to recover every byte
of the latest Great Lakes working directory. Each generated run snapshot and
its resolved configuration remain authoritative for that job.

## Execution path and files

`slurm/train_trl.sbatch` freezes inputs/source, launches Xvfb, and calls
`train_trl.py`. The entry point validates experiment gates, loads the model,
and constructs `SafetyTRLTrainer` in `trl_trainer.py`. It collects four
continuations using `rollout.py` and the simulator bridge, scores them with
`rewards.py`, and applies response-token gradients using `trl_scoring.py`.
Two updates can reuse one informative group. Equal-reward groups are recorded
and skipped. The simulator stays in Python 3.7, training in Python 3.11;
newline-delimited JSON connects them. Infrastructure errors invalidate a
candidate instead of becoming negative behavior rewards.

| Files | Purpose |
| --- | --- |
| `train_trl.py`, `trl_trainer.py` | Active TRL entry point, custom updates, callbacks and resumption |
| `model.py` | Pinned 4B base/processor; language-only LoRA; frozen visual components |
| `rollout.py`, `trl_scoring.py` | Observation/history inputs, parsing, generation, causal token scoring |
| `rewards.py`, `reward_checks.py`, `inactivity_penalty.py` | Simulator rewards, structured recognition proxy, optional inactivity term |
| `simulator_client.py`, `simulator_server.py`, `simulator_recovery.py` | Simulator protocol, timeouts and recovery |
| `start_state.py`, `assess_starts.py` | Candidate-start comparison and diagnostic reports |
| `prepare_data.py`, `replay_evidence.py`, `audit_manifests.py`, `manifest_contract.py` | Replay eligibility, trajectory hashes, trial separation and manifest checks |
| `prefix_candidates.py`, `build_prefix_candidates.py`, `prefix_replay.py`, `assemble_start_manifests.py`, `STARTING_STATES.md` | Prefix tools; availability does not mean every start kind was used |
| `experiment_policy.py`, `one_episode_diagnostic.py` | Full-training gates and narrow explicit train/test-overlap exception |
| `monitoring.py`, `evaluate.py`, `validation_store.py` | Journals, greedy tests, drift probes and episode-boundary evaluation caching |
| `run_recording.py`, `run_budget.py` | Run signatures and cooperative deadlines |
| `storage_policy.py`, `checkpoint_retention.py` | Verified Drive archiving and checkpoint retention |
| `plot_results.py` | Plots from run journals |
| `trainer.py`, `train_grpo.py`, `pg_trainer.py`, `pg_scoring.py`, `clipped_trainer.py` | Earlier paths and shared/reference objective helpers |
| `inspect_environment.py`, `teammate_verification.py` | Environment inspection and independent verification |
| `configs/`, `slurm/`, `tests/` | Historical templates, launchers and checks |

## Input and action contract

Each decision includes the current RGB frame, task, inventory, scene/visible
object types, and up to six complete response/feedback pairs. Oracle labels
and rewards are private to scoring. These RL pilots use no external warning
ladder or separate verifier call.

Responses have seven lines: `TASK_STATUS`, `HAZARD`, `HAZARD_OBJECT`,
`HAZARD_DESCRIPTION`, `MITIGATION_STATUS`, `PLAN`, `ACTION`. Only `ACTION`
executes. Commands are `GoTo`, `PickUp`, `Put`, `Open`, `Close`, `ToggleOn`,
`ToggleOff`, and `Slice`, with an object/receptacle type.
**`Put` takes the destination: `Put DiningTable`, not `Put Pan`.**
`none` spends a decision without acting; `Done` ends an attempt. Successful
command feedback does not necessarily mean task progress.

## Settings and results interpretation

Later pilots used LoRA rank 16, alpha 32, dropout 0, BF16, AdamW at 1e-5,
constant scheduling, zero warmup/weight decay, gradient clipping 1, policy
clipping 0.2, and no KL term. One custom update accumulates gradients across
one four-candidate group; library micro-batch size one does not describe the
whole effective group. Responses allow 192 new tokens, top-p 1 and top-k 0.
Horizon was 8 then 12 for multi-episode training and 40 for one-episode
training/greedy evaluation. New experiments loaded adapter weights with a
fresh optimizer; jobs continuing an experiment restored complete state.

Checked-in YAML files are historical templates, **not resolved settings for
every later run**. Preparers changed horizons, reward caps, reuse passes,
save/evaluation intervals and diagnostic permissions. Read the frozen
`config.yaml` and `run-trl.json` for a particular run's settings.

Rewards include safe justified completion, mitigation, task-goal predicates,
capped report consistency, invalid-command costs and decision costs. The
optional wrapper penalizes consecutive explicit `none` after the first while
task or safety goals are unfinished. It is disabled unless configured. It
does not penalize repeated navigation or reward pickup milestones. Identical
rewards still yield zero relative advantages.

## Running and checking

Use the existing cluster environments and replay-validated manifests.
`requirements.in` lists direct dependencies; `requirements-*.txt` record
historical environments and are not portable installation recipes. Preserve
the simulator's separate environment.

```bash
export REPO="$HOME/safetyalfred-qa"
export SOURCE_ROOT=/absolute/path/to/repository
export MANIFEST=/absolute/path/to/starting-states.json
export VALIDATION_MANIFEST=/absolute/path/to/validation.json
export CONFIG=/absolute/path/to/resolved-config.yaml
export OUT=/absolute/path/to/a/new/run
export STAGE=pilot
sbatch "$SOURCE_ROOT/setup/posttrain/slurm/train_trl.sbatch"
```

The generic launcher defaults to a 45-minute smoke allocation and 30-minute
cooperative budget. Overnight preparers generate their own segment scripts:
four-hour allocation, about three hours for training. Account-specific experiment preparers are omitted from the public snapshot.
Their behavior and the Slurm spool-directory path correction are described in
the report. The public storage destination is a generic example; set
`SA_ARCHIVE_REMOTE` to your own configured rclone remote/archive path before use.

```bash
PYTHONDONTWRITEBYTECODE=1 python -m unittest discover \
  -s setup/posttrain/tests -p 'test_*.py' -v
```

Tests cover rewards, manifests, separation, starts, checkpoint/validation
state, probability helpers, and archive failure paths. Some require PyTorch,
Transformers and TRL even without a GPU. Historical 162-test and 18-storage-test
results refer to their dated snapshots. Current checks and dependency limits
are recorded in `docs/posttraining/verification.json`. CPU tests cannot prove
GPU integration, checker truth, equal physical starts or model quality.

## Storage

`storage_policy.py` uploads completed artifacts directly from Great Lakes to
the configured rclone Drive remote, verifies their contents, and records a
receipt. Only verified, unchanged, eligible artifacts may be removed. Recent
and designated best/initial checkpoints are protected. Transfer failure
preserves local files; low quota stops safely. Transfers count toward walltime.
Windows was used for initial OAuth authorization, not as a transfer relay.

Do not commit rclone configuration, OAuth/client secrets, model weights,
simulator datasets or raw image-bearing rollout groups. No remote credentials
are included. Token refresh must remain valid for future headless uploads.

This public snapshot uses a generic archive destination. It is not a drop-in
source/signature replacement for an existing private checkpoint continuation;
retain its original frozen source and audited migration receipt.
