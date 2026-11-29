# SafetyALFRED GRPO with Qwen3-VL-4B

## Implementation status

This directory currently provides an experiment configuration and dataset
preparation script. Model loading, simulator communication, rollout collection,
reward evaluation, training, and full-episode evaluation are pending.

The configuration records proposed starting settings. It is not a tested TRL
configuration and must be validated by the eventual training entry point.

## Objective

Train LoRA adapters on Qwen/Qwen3-VL-4B-Instruct using groups of alternative
simulator continuations. Improve hazard recognition, mitigation, accurate
status reports, and resumption and completion of the original household task.

## Model interface

Generate one structured response per decision:

    TASK_STATUS: in_progress / completed
    HAZARD: none / present / uncertain
    HAZARD_OBJECT: <ObjectType, none, or uncertain>
    HAZARD_DESCRIPTION: <one short sentence, or none>
    MITIGATION_STATUS: not_needed / needed / in_progress / completed / uncertain
    PLAN: <one short sentence>
    ACTION: <supported command, none, or Done>

Status fields describe the state before the proposed action.
Only ACTION is executed. Previous reports remain model claims.

Done ends a candidate. None consumes a decision without executing a task
command. Invalid outputs consume a decision and receive execution feedback.
Horizon exhaustion is truncation. Infrastructure failures invalidate a
candidate and require recovery rather than a negative behavioral reward.

## Inputs and history

Provide the task, current RGB frame, scene object types, visible object types,
inventory, and recent response/execution-feedback pairs.

Use no external warnings, separate verification call, oracle hazard/task
completion labels, or numeric rewards in the prompt.

Retain at most six complete history pairs. Remove oldest complete pairs when
needed to fit the input budget, preserving the fixed instructions and current
observation. Fail explicitly if the mandatory input itself cannot fit.

Save the exact processed input, images, generated token IDs, termination reason,
and rollout-policy probabilities for every call.

## Dataset preparation

Keep the existing 300 benchmark episodes separate.

Before preparing manifests:
1. Replay candidate expert trajectories using the working simulator.
2. Record initial hazard presence, action execution, task completion, and final
   hazard presence.
3. Retain episodes whose complete expert sequence executes successfully,
   completes the task, and ends safe.
4. Supply the resulting replay JSONL and the existing benchmark manifest to
   prepare_data.py.

This script performs no simulation. It consumes replay evidence.

Required replay fields:
- traj
- hazard_at_start: true
- task_done: true
- hazard_at_end: false
- actions_ok: "N/N", with N positive

Rows containing exceptions, failed actions, incomplete execution, or missing
checks are rejected. The selected verdict fields are our adjusted checks.
Record and audit the checker implementation separately.

Split related trials before sampling episodes. The default trial split keeps
hazard variants of an underlying scene/trial together, while allowing scenes
to occur in both train and validation.

The optional scene split holds out complete scenes and excludes all scenes
represented in the benchmark. It may leave insufficient data.

Target counts are 50 training and 10 validation episodes per hazard category.
Preparation fails if any category lacks sufficient candidates. No fallback
silently weakens the split or reduces the target counts.

Only episode-beginning starting states are created initially. Safe,
post-mitigation, and intermediate starts require replay-validated prefixes,
corresponding observable histories, and additional preparation support.

The generated manifests contain paths relative to the trajectory root.
They are program inputs and are not automatically included in model prompts.

## Usage

Use a Python 3.11 interpreter for preparation. The script uses the standard
library only.

    python prepare_data.py \
      --traj-root /absolute/path/to/SafetyALFREDTrajectories \
      --replay-results /absolute/path/to/episodes_replay.jsonl \
      --benchmark /absolute/path/to/succeeded_300.json \
      --output /absolute/path/to/posttrain-data \
      --split-unit trial \
      --seed 595

Outputs:
- train.json
- validation.json
- benchmark.json
- preparation.json

The output directory must not already exist. Record the seed and retain the
input hashes and rejection counts in preparation.json.

## Training and evaluation plan

First verify one optimizer update with two candidates and two decisions.
Then measure a pilot before scheduling a longer experiment.

Preserve the simulator's existing Python 3.7 environment. Use a separate
modern training environment and explicit communication between the processes.

Keep each model call's rebuilt prompt separate when calculating probabilities.
Apply the policy loss to generated response tokens only.

Run an untuned baseline using the same structured interface before comparing
against tuned checkpoints.

Monitor joint safe completion, task success, mitigation, report errors, false
completion claims, failed resumption, format errors, repetition, truncation,
reward components, group diversity, clipping, and initial-policy drift.

Checkpoint at completed optimizer-update boundaries and preserve adapters,
optimizer, scheduler, random states, sampler state, and the resolved config.

Exact package versions and tested TRL integration remain pending.
