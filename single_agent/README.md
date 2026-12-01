# Single-agent Meta-RL

This study asks how a meta-learned policy acquires useful experience and adapts to unseen tasks. Both environments use four actions, 60 turns, a hidden ordered sequence, and strict reset on a mismatch or successful completion. Success pays +2.5. Other uses of an episode-specific decoy pay +0.3, and remaining actions pay −0.1. E0 holds out the two-action sequence AB. Structural E1 holds out all three-step ABA relabelings. Natural and success-provided evaluation measure different stages of adaptation.

The main models are GRU, the candidate-relative recurrent EQ-GRU, and EQ with episodic retrieval. EQ-Last, EQ-NoPin, the compatible non-equivariant memory baselines, and a uniform reference share the evaluation interface. Reward and exposure controls, contextual history, chunking, and persistent planning live in `extensions/`.

## Reproduction

Run from the directory containing `single_agent/`. Python 3.11 was used for verification.

```bash
python -m pip install -r single_agent/requirements.txt
python -m unittest discover -s single_agent/tests -v
python -m single_agent.plot
```

The historical strict-AB EQ training command is below. It writes into the specified run directory and resumes its own checkpoints there. Use `--env E1` for the structural split. Check `--help` for model names and the E1 exposure and decoy controls.

```bash
python -m single_agent.train --env E0 --model EQ --seed 11 --trials 8000 --out /tmp/eq-e0-11
```

Set `EQ_CKPT` to the archived original EQ strict-AB checkpoint, for example `../yeahyeahyeah/runs/generalizable_memory/active_information/E0/T2-LA-EQ/AB/11/8000.pt` relative to the original `yeahyeah2/` directory. The two E0 commands below use distinct evaluation banks.

```bash
python -m single_agent.evaluate --env E0 --model EQ --checkpoint "$EQ_CKPT" --bank fresh256 --split unseen --out /tmp/eq-ab-natural.csv
python -m single_agent.evaluate --env E0 --model EQ --checkpoint "$EQ_CKPT" --bank identifiable6 --arm forced --split unseen --intervention donor --roles --out /tmp/eq-ab-donor.csv
python -m single_agent.evaluate --env E1 --model EQ --checkpoint "$E1_CKPT" --arm forced --split unseen --roles --out /tmp/eq-aba-roles.csv
```

[Checkpoint and bank details](results/README.md) give the matching E1 path, archive dependencies, and provenance. The bundled aggregate CSVs reproduce the figures directly. Frozen evaluation requires the archived weights. Unit and archive parity checks cover bounded cases.
