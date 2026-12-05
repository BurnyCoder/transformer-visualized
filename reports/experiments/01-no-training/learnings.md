# Learnings · no-training models

- **Tuning trades sharp copying for fewer false positives.** Tuning the dials on overall likelihood raised the BOS-sink
  strength. The induction head then attends to a match less sharply (observed while tuning; the untuned IS_gram was not stored) but
  over-copies less on mask F.
- **The classic induction score depends on vocabulary size.** On repeated random words the classic single-diagonal
  score underestimated the hand-crafted head until the probe used distinct words. With 24 words, most random spans repeat
  a word, so attention splits between several valid targets.
- **The hand-crafted model barely copies ungrammatical continuations.** Its top-1 copy accuracy on random repeats is low
  because its unembedding adds the copy boost to the grammar log-probabilities, and impossible words sit at the floor
  (−10). In this model copying is gated by grammar by construction. The trained models also rarely copy
  ungrammatical continuations (experiment 02). Those probes have probability 0 under the training distribution
  (review 4, Y5), so no Bayes-optimal behaviour is defined there to compare with.
