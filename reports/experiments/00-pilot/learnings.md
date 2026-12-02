# Learnings · pilot

- **The first launch crashed with out-of-memory errors.** Four CUDA worker processes committed ~3.6 GB each. Workers
  are now limited to 2, and one worker's failure no longer kills the pool (see ../learnings.md).
- **Learning-rate trend.** Higher learning rates were better throughout the grid. No-LayerNorm models are often feared
  to be unstable at high lr; with gradient clipping at 1.0 and warmup, 3e-3 trained smoothly. The grid edge is a
  limitation; experiment 04 tests lr × 3.
- **In-context gain appears early.** All pilot runs show it within the first ~1,000 steps (live val G ≈ 0.4–0.5 at
  step 1,000), so 20,000 steps were enough for every pilot setting to plateau.
