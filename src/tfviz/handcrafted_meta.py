"""Human-readable explanation of every part of the hand-crafted model (torch-free, single source of truth).

Global context: the web app shows these texts next to the numbers (Forward and Residual tabs, cell tooltips), so
every design detail of the hand-crafted model — what each residual dimension holds, who writes and reads it, and
*why* it is there — is explained where it appears. handcrafted.py builds the weights; this module documents them;
export_web.write_handcrafted_meta() writes them to web/src/data/handcrafted_meta.json. Keep both in sync.
Background for the bias trick: Elhage et al. 2021, "Model Simplifications" section
(https://transformer-circuits.pub/2021/framework/index.html#model-simplifications): a model with biases "can always
be simulated without them by folding them into the weights and creating a dimension that is always one".
"""

from __future__ import annotations

SUBSPACES = [
    {
        "name": "word barcode", "dims": list(range(0, 6)), "written_by": "embed",
        "read_by": ["L0H0 V", "L1H0 Q", "L1H0 V", "MLP0"],
        "short": "which word this is",
        "why": "Each of the 25 tokens other than <bos> (24 words and the full stop) gets its own pattern of six ±1 values with an even number of −1s. Any two different "
               "words then agree in at most 4 of the 6 places, so their dot product is at most 2, while a word with itself "
               "gives 6. That gap is what lets later parts test 'same word?' (6) against 'different word' (≤ 2). <bos> gets "
               "all zeros, so copying it writes nothing.",
    },
    {
        "name": "position", "dims": list(range(6, 10)), "written_by": "pos_embed",
        "read_by": ["L0H0 Q", "L0H0 K"],
        "short": "where the word is",
        "why": "Two (cos, sin) pairs that rotate by a fixed angle per position: a slow one (15° per step) and a fast one "
               "(141° per step). The previous-token head rotates its query back by one step, so the key one position "
               "back matches best. The fast pair makes neighbouring positions easy to tell apart, and the slow pair stops "
               "far-apart positions from looking alike.",
    },
    {
        "name": "previous word", "dims": list(range(10, 16)), "written_by": "L0H0",
        "read_by": ["L1H0 K"],
        "short": "barcode of the word one position back",
        "why": "Empty (zero) in the embedding. Head L0H0 writes the previous word's barcode here. This is what lets "
               "layer 1 ask 'at which earlier position was the word before it the same as my current word?'. Reading "
               "another head's output with the keys is called K-composition.",
    },
    {
        "name": "copied word", "dims": list(range(16, 22)), "written_by": "L1H0",
        "read_by": ["unembed"],
        "short": "the word that followed an earlier copy",
        "why": "Empty until layer 1. The induction head L1H0 writes here the barcode of the word that came right after an "
               "earlier occurrence of the current word. That is its guess for the next word if the sentence is a repeat. "
               "The unembedding turns it into a logit boost for that word.",
    },
    {
        "name": "next-class scores", "dims": list(range(22, 30)), "written_by": "MLP0",
        "read_by": ["unembed"],
        "short": "grammar: which word classes may come next",
        "why": "Empty until MLP 0. The one neuron that fires for the current word writes log P(next class | class of this "
               "word) for the 8 classes that can come next (e.g. after 'the': adjective or animal). Impossible classes get "
               "−10. This is the grammar rule, written as a lookup table.",
    },
    {
        "name": "constant 1", "dims": [30], "written_by": "embed",
        "read_by": ["MLP0 (threshold)", "L1H0 Q (sink)", "resting heads Q", "unembed (per-word offset)"],
        "short": "always 1: plays the role of bias terms",
        "why": "This model has no bias terms: like the paper, we set every bias to zero, so each layer is a pure matrix "
               "multiplication. A dimension that is always 1 gives the same effect back: any weight that reads it adds a "
               "fixed amount, exactly like a bias. It sits in every token's embedding because a bias must apply at every "
               "position whatever the word, and no later part writes to it, so it stays 1 all the way up. It is used three "
               "times: (1) MLP threshold: each neuron subtracts 4, so it fires only for its exact word (6 − 4 = 2 > 0), "
               "while a different word gives at most 2 − 4 < 0; (2) attention sink: the induction head's query always "
               "contains this fixed part, which meets <bos>'s flag in the keys and gives <bos> a baseline score that wins "
               "when no word matches; (3) per-word offset in the unembedding: −log(size of the word's class) turns 'the "
               "class is likely' into 'this word is likely', and −30 for <bos> makes sure it is never predicted.",
    },
    {
        "name": "is-BOS flag", "dims": [31], "written_by": "embed",
        "read_by": ["L1H0 K (sink)", "resting heads K", "MLP0 (<bos> neuron)"],
        "short": "5 at <bos>, 0 elsewhere: lets heads find the start token",
        "why": "Attention weights always sum to 1, so a head that should do nothing still has to look somewhere. Heads "
               "therefore 'park' their attention on <bos>, an attention sink. <bos>'s value is zero, so attending to it "
               "writes nothing. This flag is how keys recognise <bos>. It is 5 rather than 1 so that the sink score can be "
               "large without large weights. The MLP neuron for <bos> also reads it, because <bos> has no barcode.",
    },
]

HEAD_ROLES = {
    "L0H0": "previous-token head: copies the previous word's barcode",
    "L0H1": "resting head: attends to <bos>, writes nothing",
    "L1H0": "induction head: finds an earlier copy of the current word, copies the word after it",
    "L1H1": "resting head: attends to <bos>, writes nothing",
}

COMPONENT_NOTES = [
    {"part": "W_E (embedding)",
     "how": "dims 0–5 ← the word's barcode; dim 30 ← 1 for every word; dim 31 ← 5 for <bos> only; everything else 0.",
     "why": "Leaves dims 10–29 empty so that later layers can write their results there without overwriting anything."},
    {"part": "W_pos (positions)",
     "how": "dims 6–9 ← (cos, sin) at 15° per position and (cos, sin) at 141° per position.",
     "why": "Gives the previous-token head something it can rotate: 'one step back' becomes a fixed rotation."},
    {"part": "L0H0 (previous-token head)",
     "how": "Query = position rotated back one step, key = position, so the score peaks at the key one position back "
            "(about 0.98 of the attention). Value/output copy dims 0–5 (barcode) into dims 10–15.",
     "why": "After this, every position also knows which word came just before it."},
    {"part": "L0H1 and L1H1 (resting heads)",
     "how": "Query reads the constant-1 dim, key reads the is-BOS flag, so all attention goes to <bos>. Value/output are zero.",
     "why": "Both layers have 2 heads (the shared architecture), and this model needs only one per layer. Parking "
            "attention on <bos> is how a head does nothing."},
    {"part": "L1H0 (induction head)",
     "how": "Query = current barcode, key = previous-word barcode (dims 10–15, written by L0H0). Score = λ × their dot "
            "product, i.e. 6λ for a match and at most 2λ otherwise, plus a fixed sink score σ for <bos>. Value/output copy "
            "the attended position's barcode (the word after the match) into dims 16–21.",
     "why": "Implements 'find where my word appeared before and look at what came next', the induction mechanism of "
            "the Framework paper, built on K-composition with L0H0."},
    {"part": "MLP0 (grammar lookup)",
     "how": "Neuron w reads the barcode (score 6 for word w, at most 2 otherwise) minus 4 from the constant dim, so only the "
            "current word's neuron is positive (2). It writes log P(next class | class of w) into dims 22–29. The <bos> "
            "neuron reads the flag instead. MLP1 is all zeros.",
     "why": "The ReLU threshold turns a fuzzy similarity into an exact 'is it this word?' test. That is a real nonlinear "
            "job, which a linear layer could not do with these codes."},
    {"part": "W_U (unembedding)",
     "how": "logit(w) = next-class score of w's class − log(size of w's class) + α × (copied barcode · w's barcode) / 6.",
     "why": "Without a copy the logits are exactly the grammar's log-probabilities. With a copy, the copied word gets a "
            "boost α, which mixes 'grammar' and 'copy'. For the right α this is exactly the Bayes-optimal mixture. The "
            "10 dials (λ, σ and 8 values of α) were tuned on validation data."},
]


def phase_export_meta(force: bool = False, **_) -> None:
    """Write web/src/data/handcrafted_meta.json (torch-free, so it can run while training occupies memory)."""
    import json

    from tfviz.paths import WEB_DATA

    WEB_DATA.mkdir(parents=True, exist_ok=True)
    out = {"subspaces": SUBSPACES, "head_roles": HEAD_ROLES, "components": COMPONENT_NOTES}
    text = json.dumps(out, indent=1, ensure_ascii=False) + "\n"
    (WEB_DATA / "handcrafted_meta.json").write_text(text, encoding="utf-8", newline="\n")
    # The glossary shares this torch-free export step (web Glossary tab + docs/glossary.md).
    from tfviz.glossary import GLOSSARY, write_glossary_md
    from tfviz.paths import DOCS

    gtext = json.dumps(GLOSSARY, indent=1, ensure_ascii=False) + "\n"
    (WEB_DATA / "glossary.json").write_text(gtext, encoding="utf-8", newline="\n")
    write_glossary_md(DOCS / "glossary.md")
