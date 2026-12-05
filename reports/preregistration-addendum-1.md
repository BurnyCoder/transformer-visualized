# Preregistration addendum 1: when does the textbook induction circuit form? (control experiment)

**Author:** Libor "Burny" Burian · **Date:** 2026-12-02 · **Status:** written after the main results and **before**
any run below was trained. The original preregistration ([preregistration.md](preregistration.md), tag `prereg-v1`)
and all its decisions are unchanged. This addendum adds a control experiment.

## Motivation

On the toy grammar the trained models show induction-style attention in layer 1 (a head with ≥ 0.4 of its attention
on "the token after an earlier copy" in 4 of 5 seeds). They mostly lack the textbook *wiring*: a layer-0
previous-token head whose write the induction head's keys read directly (H1, H4, H5 falsified). A literature check
([literature-review.md](literature-review.md#addendum-conditions-for-induction-head-formation)) found that the settings
where the textbook circuit reliably forms differ from ours in several ways:
- they use positions that never enter the residual stream (shortformer; Olsson et al. 2022, ARENA);
- long contexts (≤ 16 tokens suppressed induction heads in 2-layer LM pretraining, arXiv 2511.16893);
- data without shortcuts (simpler solutions delay or replace induction: Edelman et al. 2024, Kawata et al. 2025);
- wide heads.

Absolute positions in the residual stream also make a second induction mechanism available (pointer arithmetic via
Q-composition; Olsson et al. 2022).

Two explanations predict different outcomes:
- **(D) Data and architecture invite another solution.** Then training on the standard synthetic task (repeated
  random tokens, no grammar) should produce the textbook circuit, especially in the canonical attention-only +
  shortformer setting, and our metrics should detect it.
- **(M) Our metrics or pipeline cannot detect a trained textbook circuit.** Then they fail there too.

The hand-crafted model already shows the metrics work on a circuit that is present by construction.

## Runs

| run family | architecture | data | seeds |
|---|---|---|---|
| `ind_spans` | main: 2 layers, attention + MLP, d_model 32, d_head 8, learned absolute positions | **random spans** | 0–4 |
| `ind_spans_attnonly_sf` | attention-only, **shortformer** positions (canonical Olsson/ARENA setting), otherwise main | random spans | 0–4 |
| `gram_attnonly_sf` | attention-only, shortformer | toy grammar (main data) | 0–2 |
| `gram_wide` | d_model 64, 2 heads × **d_head 32**, MLP 128, otherwise main | toy grammar | 0–2 |

- **Random spans** (`data.sample_random_spans`): repeated runs of 4–10 distinct uniformly random words, no grammar and
  no "." markers. Each later span is, with p = 0.5, a copy of an earlier one, so the data contain both repeated and
  unrepeated spans, and repeats start at varying positions.
- **Training:** identical to the main runs (lr 3e-3 from the pilot, AdamW, 20k steps, batch 256).
- **The 2×2 design:** together with the main runs (grammar, main architecture), these runs form
  {grammar, random spans} × {main, attention-only + shortformer}.

**Evaluation** (`src/tfviz/induction_check.py`), on a held-out random-span split (`SeedSequence(20261202,
spawn_key=(7,))`, 2,000 sequences; SHA-256 recorded in `results/induction_check.json`):
- *Copy positions:* positions whose next token is inside a copied span and is not its first token.
- *Previous-token head:* the layer-0 head with the highest previous-token score.
- *Induction head:* the layer-1 head with the most induction attention at copy positions.
- *Wire cut:* removing that previous-token head's write from that induction head's key input.
- Grammar-trained families are also evaluated on the main grammar test split by the usual pipeline.

## Hypotheses (decision rule as in the main study: supported if ≥ 4/5 seeds pass, falsified if ≤ 2/5)

A seed shows the **textbook circuit** if:
- its previous-token head scores ≥ 0.4;
- its induction head puts ≥ 0.4 of its attention on induction targets at copy positions;
- the wire cut lowers that induction attention by ≥ 50%.

- **A1.** `ind_spans` shows the textbook circuit.
- **A2.** `ind_spans_attnonly_sf` shows the textbook circuit.

**Interpretation rule, fixed now:**
- If A1 or A2 is supported, the pipeline detects trained textbook circuits, and the grammar result is attributed to
  data and/or architecture. Comparing the four cells tells which factor matters.
- If both are falsified, we do not interpret the grammar result as a data effect, and we review the metrics (M) and
  the width (`gram_wide`).

**Exploratory (no thresholds), reported for every family:**
- `gram_attnonly_sf` and `gram_wide` verdicts;
- a "distributed circuit" verdict: previous-token attention summed over layer-0 heads ≥ 0.4, induction ≥ 0.4, and
  removing all layer-0 writes (plus MLP0) from the keys drops induction attention by ≥ 50%;
- duplicate-token attention of layer-0 heads (the first step of pointer arithmetic);
- query-side cuts;
- the same measurements on the main seeds and the hand-crafted model.

## Additions before running

- 2026-12-02: after the literature check, the design was extended from two families with 3 seeds each to the 2×2 above,
  plus `gram_wide`. 5 seeds for A1 and A2. Added the summed previous-token, duplicate-token and distributed-circuit
  measurements. None of these runs had been trained.

## Deviations (appended after the outcome; nothing above was changed)

- **2026-12-05, audit 4.** The interpretation rule above attributes the grammar result to data and/or architecture
  when A1 is supported. Audit 4 ([reviews/review-4.md](reviews/review-4.md), check Y1) added two-sided Fisher exact
  tests of the seed counts. The A1-vs-main contrast is significant at the 5% level only narrowly, and the two arms also
  differ in metric and evaluation set, so the text now states the attribution as "points to the data", with counts,
  p-values and these confounds. The `gram_wide` family changes model width and head width together (as the table above
  states); downstream labels that called it "wide heads" were corrected. No decision changed.
