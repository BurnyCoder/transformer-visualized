# Learnings · main model

- **Predictions from the literature do not transfer automatically to a new data distribution.** We preregistered the
  textbook mechanism because [Elhage et al. 2021](https://transformer-circuits.pub/2021/framework/index.html#induction-heads)
  reverse-engineered it in 2-layer attention-only models and
  [Olsson et al. 2022](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html) found
  induction heads also in small models with MLPs and in large models; the hand-crafted model shows it is implementable at
  this size. The trained models reach
  near-Bayes in-context performance, but only one of five seeds has a layer-0 head above the preregistered previous-token
  threshold (another is just below it; the other three are clearly below). The wire cut of a single
  layer-0 head changes layer-1 attention little (relative drop about 0.1 or less in four seeds, 0.3 in one). Treat "the induction circuit" as one solution among several, not as
  what training must find. We first suspected MLPs and learned positions; addendum 1 later showed that the same
  architecture forms the circuit on repeated random spans ([05-addendum1](../05-addendum1/experiment.md)), so the data,
  not the architecture, made the difference. The sensitivity runs show that the training configuration matters too
  ([04-sensitivity](../04-sensitivity/experiment.md)).
- **Behaviour and mechanism must be separated.** G (behaviour) and the circuit hypotheses (mechanism) dissociate: H2 is
  supported while H1, H4 and H5 are falsified. Without the mechanistic tests, a visualization would have told a
  confident but wrong story about the trained model. This is why the tour now shows the textbook circuit on the
  hand-crafted model and asks the viewer to compare it with the trained one.
- **Composition scores are weak evidence at d_model = 32.** The random baseline is ≈ 1/√d_model ≈ 0.18 (the
  baseline that [ARENA 1.2](https://learn.arena.education/chapter1_transformer_interp/02_intro_mech_interp/2-finding-induction-heads/)
  checks), and trained scores sit close to it (paper, Appendix G). The causal wire cut is the more informative test, as the design stress-test
  predicted.
- **The H3 head-selection rule is fragile when duty is split.** When two layer-1 heads share the work, selecting one head
  on val and mean-ablating it can remove less than half of the gain (one seed). This is a property of the preregistered
  rule, not evidence against causal involvement of layer 1. The per-head ablation tables show both heads.
- **The prefix-match precision analysis turned out uninformative.** In this grammar most one-token induction targets
  are also Bayes-optimal targets, so precision cannot separate one-token from whole-prefix matching (its output file
  was not kept, so this is qualitative). The extra gain of
  the trained models over the 1-word oracle probably comes from *calibration*: knowing how confident to be that the
  current sentence is a copy, which grows with the matched prefix length, rather than from choosing different targets.
  This is a hypothesis for future work.
- **A score that "passes" can still be the wrong test (independent audit).** IS_gram counts attention to the word after
  an earlier copy of the current word. In this grammar that word is always also an earlier word of the class that comes
  next, so 1-layer models, which cannot build a textbook induction head, score almost as high as 2-layer models. Before
  calling a head an induction head, check that the metric separates induction from the simplest alternative the data
  allow. The audit's class-successor oracle and ambiguous-position subset (check X1,
  [review 3](../../reviews/review-3.md)) are such checks.
- **Summaries of ablations need the per-seed numbers and the ablation baseline.** "Removes most of it in every seed"
  was wrong for one seed with zero-style cuts and depended on zero vs mean replacement for the key-vs-query comparison
  (check X3).
