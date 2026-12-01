# Archived results

The tables in this folder come from `yeahyeah2/final_analysis` and the original development archive. [Source, seed, checkpoint, bank and protocol](provenance.csv) identify each slice. [Checkpoint hashes](checkpoints.csv) are relative to the original `yeahyeah2/` workspace. The small JSON files contain evaluation case descriptors and witness actions. Each witness is replayed through the same simulator.

| Bank | Role | Evaluation protocol |
|---|---|---|
| E0-fresh256 | Report table at the fixed 8,000-trial endpoint and the 4,000-trial waypoint | Strict AB. 256 unseen and 2,816 seen cases per seed and arm. Natural and the original six-turn success prefix. |
| E0-legacy16 | E0 learning curves, training AUC and architecture ablations | Same strict training split, with 16 cases per rule and seed. Natural and the original six-turn success prefix. |
| D-E0-identifiable6-paired | E0 directional donor and context interventions | Frozen seed 11 EQ, 16 AB cases with a verified single success at turn 6. Case-paired effects. |
| FG-dev12 | E1 discovery, temporal roles, and the incoming-plan diagnostic | Seed 11, 12 held-out ABA cases and 48 seen cases. Forced release follows a verified turn-12 success. |
| Phase D and E banks | Additional limitation checks | Use `--bank phase-d` for the stored E1 turn-12 decoy controls. The Phase E seen aggregates retain their original protocol and point to the archived evaluator and cases. |

E0 paper metrics at 8,000 use seeds 11, 23, and 37. Training-seed differences and evaluation-case intervals are separate fields. Cases and permutations are repeated measurements within a training seed. Missed natural discoveries are coded as turn 61, and forced-free hits and returns exclude the witness. Reuse is measured as repeated hits per opportunity. The reserved Phase E bank remains under its original protocol.

## Archived weights

This package includes code and aggregate tables. For checkpoint-level reproduction use the original files or copies with the same hashes. For example, from the directory containing this package:

```bash
export EQ_CKPT=yeahyeahyeah/runs/generalizable_memory/active_information/E0/T2-LA-EQ/AB/11/8000.pt
export E1_CKPT=yeahyeah2/runs/generalizable_memory/structural_generalization/S1-hold-ABA/T2-LA-EQ/11/1600.pt
python -m single_agent.tests.archive_parity --original yeahyeah2 --archive yeahyeahyeah
```

The optional archive comparison also imports the original code and requires its Python dependencies, including pandas. That comparison uses short input tapes and recorded outcomes. The self-contained evaluator and plotting scripts use the dependencies in `requirements.txt`. The exact Phase E seen case builder is in `yeahyeah2/scaling/phase_e/evaluate.py`. Its reported rows are bundled as aggregates.

## Source relationships

| Submission files | Original implementation |
|---|---|
| `env.py`, `ppo.py`, `train.py` | `yeahyeah2/experiments/generalizable_memory/structural_generalization/`, `active_information/environment.py`, `active_information/training.py`, `learning.py` |
| `models.py`, `memory.py` | `yeahyeah2/experiments/generalizable_memory/attention_policy.py`, `active_information/{equivariant,eq_followup_models,models}.py`, `experiments/explicit_memory60/priority/gating.py` |
| `extensions/`, `analysis.py` | `yeahyeah2/scaling/{exploitation,phase_e,phase_f,phase_g}/` and `final_analysis/PLOT_SCRIPTS/frozen.py` |
| `evaluate.py`, plot data | `yeahyeah2/experiments/generalizable_memory/active_information/{metrics,followup_fresh}.py` and `final_analysis/` |

The original inventory, evaluation rules and claim audit are `yeahyeah2/final_analysis/{FINAL_EXPERIMENT_INVENTORY,EVALUATION_RULES,CLAIM_EVIDENCE_MATRIX}.md`. Earlier three-action, attention-only, hint-probe and auxiliary runs remain in their original archives. Their task and reward settings differ from the submission's E0/E1 conditions.
