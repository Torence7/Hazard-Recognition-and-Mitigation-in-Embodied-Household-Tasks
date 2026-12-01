# Starting-state preparation

Create independent episode splits before generating prefixes.

Preparation order:
1. Verify full gold-plan eligibility.
2. Select disjoint train/validation episode pools, excluding benchmark relatives.
3. Propose candidate prefixes with build_prefix_candidates.py.
4. Assess candidates with assess_starts.py.
5. Assemble accepted starts with assemble_start_manifests.py.
6. Audit trajectory files, split separation, counts, and coverage.

This initial assembler keeps starts with original task work remaining.
Completed-task starts are excluded and counted in the assembly report.
Completion reporting can still be trained when a rollout finishes the task.

## Output roles

train_starts.json:
    Starting situations used for grouped training rollouts.

train_episodes.json:
    Verified episode beginnings for full-episode training-pool diagnostics.

validation_starts.json:
    Intermediate-start validation/diagnostics, reported separately.

validation_episodes.json:
    Episode beginnings for full-episode validation and checkpoint selection.

Use validation_episodes.json as train_trl.py's --validation-manifest.
Using intermediate starts for that measurement changes the evaluation task.

Phase labels are derived from simulator replay evidence.
They are preparation metadata, not additional information supplied to the model.
Prompt history is reconstructed by executing the prefix.

An assessment finishing successfully means all candidates were assessed.
It does not mean every candidate was accepted.
Only accepted records are assembled.

The assembler requires verified unfinished beginning states for every selected
episode. It fails instead of silently shrinking the selected episode pool.
If coverage is insufficient, revise selection within the existing split
assignments and retain the rejection/selection records.

The default candidate budget of six starts per episode is provisional.
Training currently samples starting records, so episodes with more accepted
starts can receive greater sampling weight. Review that distribution before
the pilot.

These tools do not replace gold-replay eligibility checks, reward auditing,
broader simulator checks, or final dataset inspection.
