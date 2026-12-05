# Learnings · addendum 1 (random spans, wider grammar model)

Numbers are in [experiment.md](experiment.md) (generated from `results/`).

- **A preregistered control answered the question the main study raised.** Because the 2×2 design and its
  interpretation rule were fixed before training, "the pipeline cannot detect a trained circuit" (M) could be rejected
  cleanly: the same architecture forms the textbook circuit on random spans, and the same metrics detect it.
- **Check what a source actually does before calling a setting "standard".** The addendum's motivation called repeated
  random tokens the standard task on which induction heads form. Olsson et al. 2022 and ARENA only *evaluate* on them;
  their models are trained on natural text. The erratum is in
  [preregistration-addendum-1-outcome.md](../../preregistration-addendum-1-outcome.md). The decisions do not depend on
  the sentence.
- **"Falsified" for the textbook circuit is not "no induction".** The attention-only + shortformer models (A2) find the
  copy target without a previous-token head. The selected layer-0 head matters more through their queries than their
  keys in every seed, but with all layer-0 writes removed the picture is mixed (audit 4 corrected an earlier "mostly
  through their queries"). In two seeds the induction mass is high only within a band of distances. A circuit criterion that names one mechanism can be failed by a model that solves the task another way;
  the per-seed table shows which way.
- **Varying two factors at once cost interpretability.** Attention-only and shortformer were changed together to match
  the best-known setting. The result (A2 falsified) cannot be attributed to either factor. A cleaner design varies one
  factor per family.
- **Select and score on different data.** A1/A2 heads were selected and scored on the same held-out spans. The
  split-half check (select on the first half, score on the second) gives the same verdicts, so this did not matter
  here, but it should be the default.
- **A Bayes reference is not always available.** For delimiter-free random spans the exact posterior needs a sum over
  segmentations, so the gain fraction G is undefined there; we report copy loss and top-1 accuracy instead.
