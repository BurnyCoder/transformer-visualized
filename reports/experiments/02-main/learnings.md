# Learnings · main model

- **Predictions from the literature do not transfer automatically to a model with MLPs and learned positions at
  d_model = 32.** We preregistered the textbook mechanism because @elhage2021 and @olsson2022 found it in 2-layer
  *attention-only* models, and the hand-crafted model shows it is implementable at this size. The trained models reach
  near-Bayes in-context performance, but only one of five seeds has a layer-0 head above the preregistered previous-token
  threshold (another is just below it; the other three are clearly below). The wire cut of a single
  layer-0 head barely changes layer-1 attention. Treat "the induction circuit" as one solution among several, not as
  what training must find.
- **Behaviour and mechanism must be separated.** G (behaviour) and the circuit hypotheses (mechanism) dissociate: H2 is
  supported while H1, H4 and H5 are falsified. Without the mechanistic tests, a visualization would have told a
  confident but wrong story about the trained model. This is why the tour now shows the textbook circuit on the
  hand-crafted model and asks the viewer to compare it with the trained one.
- **Composition scores are weak evidence at d_model = 32.** The random baseline is about 0.175 (≈ 1/√32), and trained
  scores sit within about 2 sd of it. The causal wire cut is the more informative test, as the design stress-test
  predicted.
- **The H3 head-selection rule is fragile when duty is split.** When two layer-1 heads share the work, selecting one head
  on val and mean-ablating it can remove less than half of the gain (one seed). This is a property of the preregistered
  rule, not evidence against causal involvement of layer 1. The per-head ablation tables show both heads.
- **The prefix-match precision analysis turned out uninformative.** In this grammar, 97% of one-token induction targets
  are also Bayes-optimal targets, so precision cannot separate one-token from whole-prefix matching. The extra gain of
  the trained models over the 1-word oracle probably comes from *calibration*: knowing how confident to be that the
  current sentence is a copy, which grows with the matched prefix length, rather than from choosing different targets.
  This is a hypothesis for future work.
