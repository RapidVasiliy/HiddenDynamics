# Hidden Dynamics

Cross-domain research project: limits of identifying hidden dynamics from observable trajectories in epidemiology and banking.

## Status

Exploratory code from the first pilots. The working hypothesis is that recoverability depends on the separation of competing stochastic mechanisms, the observation operator, and the observation horizon, rather than solely on the choice of ML algorithm. See [the experiment plan](EXPERIMENT_PLAN.md).

The repository is public. Do not commit proprietary transaction records, empirical transition matrices, unpublished numerical outputs, or the upstream archives. The pilots use the locally authorized copies of the upstream materials; this repository does not redistribute them.

## Reproduction

Use Python 3.11+ with a fresh virtual environment:

```bash
cd HiddenDynamics
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Place the two authorized, original source archives' extracted folders next to the scripts (ignored by Git): `SBERClientAnomalies-main/` and `topology_influences_on_disease_spread-main/`. The former is required for the exact S3 pilot; the latter contains the original shape-feature code. Only run with trusted local notebooks. The scripts do not need raw transaction records or city-level rows. For the empirical-matrix experiment, the aggregate matrix remains in the authorized local source folder and is not included here.

```bash
python bank_pilot.py
python bank_equal_marginals.py
python epi_pilot.py
```

The scripts write local CSV results and print diagnostics. These files are ignored by Git. Run each from a fresh environment. The original source snapshots and dependency versions need to be recorded before the next research stage.

## Pilot descriptions

- `bank_pilot.py`: reproduces the S3 benchmark and compares fixed-window likelihood-ratio scores; separately classifies pre-/post-change windows with a client-group split. Do not equate window ROC-AUC with event-week PR-AUC.
- `bank_equal_marginals.py`: compares stationary Markov mechanisms sharing the same stationary distribution (weakened dependence, independent states, time reversal). The likelihood-ratio oracle knows both matrices; it is a reference for simple hypotheses, not a deployable forecast. Use `--synthetic` for a standalone non-proprietary demonstration, or `--matrix PATH` for an explicitly authorized aggregate input.
- `epi_pilot.py`: adapts the SEIR transition law to sparse, vectorized simulation and generates standard BA/WS networks with independent seeds. Compares retrospective peak windows and causal prefixes on held-out graphs, with matched and unmatched mean degrees. This is a reduced-scale pilot, not a reproduction of the full preprint.

No claim of real-data validation or mathematical novelty is made at this stage.
