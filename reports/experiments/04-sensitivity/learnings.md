# Learnings · sensitivity runs

Numbers are in [experiment.md](experiment.md) (generated from `results/`).

- **The edge of the pilot grid mattered.** The preregistered pilot picked the largest learning rate it tried. Going one
  step further (lr × 3) still trained stably and raised G slightly, and in one of three seeds it produced the textbook
  previous-token → induction circuit that the main seeds lack. A pilot grid should extend past the best value, or the
  choice should be reported as an edge choice. We report it as a limitation.
- **The mechanism is less stable than the behaviour.** G changes little across the grid, but whether the textbook circuit
  forms changes between seeds and settings. Claims about "what training finds" need the sensitivity runs, not only
  the main seeds.
- **Shortformer positions alone do not prevent the textbook circuit.** One shortformer run on the grammar forms it.
  Together with addendum 1 (where attention-only + shortformer on random spans does not), this is consistent with the
  missing MLPs, rather than the positional scheme, preventing the circuit in A2. It is weak evidence (one run, on a
  different data set), and neither experiment tests it directly.
- **Scoring p_rep variants on the p_rep = 0.5 test split** measures transfer to another copy rate, not performance on
  their own training distribution. We kept the preregistered split and say so.
- **What went wrong.** The background evaluation chain stopped after training (the log ends without an error), and the
  stopped runs went unnoticed until the audit. The fix was to evaluate them on the CPU after a drift check, and to add a
  test (`tests/test_numbers_fresh.py`) that fails when any reported number is missing.
