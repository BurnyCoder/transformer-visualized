# Learnings · pilot

- **The first launch crashed with out-of-memory errors.** Four CUDA worker processes committed ~3.6 GB each. Workers
  are now limited to 2, and one worker's failure no longer kills the pool (see ../learnings.md).
- **Learning-rate trend.** Higher learning rates were better throughout the grid. Small transformers can become unstable
  at high learning rates, for example through growing attention logits
  ([Wortsman et al. 2023](https://arxiv.org/abs/2309.14322)); with gradient clipping at 1.0 and warmup, 3e-3 trained
  smoothly without LayerNorm. The grid edge is a limitation: experiment 04 shows that lr × 3 raises G slightly in every paired seed and
  shows the textbook circuit in one of three seeds (vs none of five main seeds; not significant, review 4) ([04-sensitivity](../04-sensitivity/experiment.md)).
- **In-context gain appears early.** All pilot runs show it within the first ~1,000 steps (live val G ≈ 0.4–0.5 at
  step 1,000), so 20,000 steps were enough for every pilot setting to plateau.
