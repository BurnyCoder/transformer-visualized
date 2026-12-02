# Learnings · no-training models

- **Tuning trades sharp copying for fewer false positives.** Tuning the dials on overall likelihood raised the BOS-sink
  strength. The induction head then attends to a match less sharply (IS_gram well below its untuned value) but
  over-copies less on mask F.
- **The classic induction score depends on vocabulary size.** On repeated random words the classic single-diagonal
  score underestimated the hand-crafted head until the probe used distinct words. With 24 words, most random spans repeat
  a word, so attention splits between several valid targets.
- **The hand-crafted model barely copies ungrammatical continuations.** Its top-1 copy accuracy on random repeats is low
  because its unembedding adds the copy boost to the grammar log-probabilities, and impossible words sit at the floor
  (−10). Copying is therefore gated by grammar. The trained models turned out to behave similarly (experiment 02).
