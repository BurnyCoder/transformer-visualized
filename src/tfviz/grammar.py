"""Toy word grammar: vocabulary, word classes, bigram transitions and the full sentence table.

Global context
--------------
The models in this project read short "sentences" such as ``the big cat sat on my rug .``.
The grammar is deliberately an *exact first-order Markov chain over words*: every word class has
exactly one grammatical role, and the next class depends only on the current word's class, with
the word chosen uniformly inside its class. That makes the word-level bigram predictor an exact
oracle for fresh sentences (oracles.py), which in turn makes the in-context gain from copying
(induction heads, Olsson et al. 2022, https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html)
measurable against a known ceiling. Design follows the "bigram + in-context copying" data of
Bietti et al. 2023 (https://arxiv.org/abs/2306.00802), adapted to readable words.

Classes and transitions (plan section 2):

    BOS / "."  -> DET_S 1.0
    DET_S      -> ADJ 0.4 | ANIMAL 0.6
    ADJ        -> ANIMAL 1.0
    ANIMAL     -> VERB 1.0
    VERB       -> "." 0.4 | PREP 0.6
    PREP       -> DET_O 1.0
    DET_O      -> PLACE 1.0
    PLACE      -> "." 1.0
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from itertools import product

import numpy as np

# ---------------------------------------------------------------------------------------------
# Vocabulary. Order matters: ids are shared with the trained weights and the web app.
# ---------------------------------------------------------------------------------------------

# Class names, in the order used for class ids (BOS first so it is id 0, like its token).
CLASSES: list[str] = ["BOS", "END", "DET_S", "ADJ", "ANIMAL", "VERB", "PREP", "DET_O", "PLACE"]

# Human-readable class labels for the UI and the paper.
CLASS_LABELS: dict[str, str] = {
    "BOS": "start",
    "END": "full stop",
    "DET_S": "subject determiner",
    "ADJ": "adjective",
    "ANIMAL": "animal",
    "VERB": "verb",
    "PREP": "preposition",
    "DET_O": "object determiner",
    "PLACE": "place",
}

# Words of each class. "hen" replaces "owl" so that "a" never precedes a vowel sound ("a owl").
_CLASS_WORDS: dict[str, list[str]] = {
    "BOS": ["<bos>"],
    "END": ["."],
    "DET_S": ["the", "a"],
    "ADJ": ["big", "small", "happy"],
    "ANIMAL": ["cat", "dog", "fox", "pig", "hen"],
    "VERB": ["sat", "ran", "hid", "slept"],
    "PREP": ["on", "under", "near"],
    "DET_O": ["my", "your"],
    "PLACE": ["bed", "box", "rug", "log", "mat"],
}

# Flat vocabulary: concatenating class word lists in class order gives BOS=0, "."=1, then words.
VOCAB: list[str] = [w for c in CLASSES for w in _CLASS_WORDS[c]]

# Convenience ids used throughout the code base.
BOS: int = VOCAB.index("<bos>")
END: int = VOCAB.index(".")

# TOKEN_CLASS[token_id] -> class id; CLASS_TOKENS[class_id] -> list of token ids.
TOKEN_CLASS: list[int] = [CLASSES.index(c) for c in CLASSES for _ in _CLASS_WORDS[c]]
CLASS_TOKENS: list[list[int]] = [[VOCAB.index(w) for w in _CLASS_WORDS[c]] for c in CLASSES]

# Class-level transition probabilities P(next class | current class). BOS behaves like ".".
CLASS_TRANSITIONS: dict[str, dict[str, float]] = {
    "BOS": {"DET_S": 1.0},
    "END": {"DET_S": 1.0},
    "DET_S": {"ADJ": 0.4, "ANIMAL": 0.6},
    "ADJ": {"ANIMAL": 1.0},
    "ANIMAL": {"VERB": 1.0},
    "VERB": {"END": 0.4, "PREP": 0.6},
    "PREP": {"DET_O": 1.0},
    "DET_O": {"PLACE": 1.0},
    "PLACE": {"END": 1.0},
}

# Classes that can be prediction targets (everything but BOS), used for the "next-class" readout
# subspace of the hand-crafted model (8 classes -> 8 residual dimensions, plan section 3).
TARGET_CLASSES: list[str] = [c for c in CLASSES if c != "BOS"]


@lru_cache(maxsize=1)
def class_transition_matrix() -> np.ndarray:
    """Return T[c, c'] = P(next class c' | current class c) as a dense (9, 9) float64 array."""
    T = np.zeros((len(CLASSES), len(CLASSES)))  # rows: current class, cols: next class
    for c, row in CLASS_TRANSITIONS.items():  # fill each row from the dictionary above
        for c2, p in row.items():
            T[CLASSES.index(c), CLASSES.index(c2)] = p
    T.setflags(write=False)  # cached arrays are shared, so make them read-only
    return T


@lru_cache(maxsize=1)
def bigram_matrix() -> np.ndarray:
    """Return P[t, t'] = P(next token t' | current token t), shape (26, 26), float64.

    P(t' | t) = P(class(t') | class(t)) / |class(t')|: the class transition, then a uniform word
    choice inside the next class. Because each class has one role this is the exact conditional
    distribution of the next token inside a *fresh* sentence (oracles.bigram_probs uses it directly).
    """
    T = class_transition_matrix()
    V = len(VOCAB)
    P = np.zeros((V, V))
    for t in range(V):  # current token
        for t2 in range(V):  # candidate next token
            c, c2 = TOKEN_CLASS[t], TOKEN_CLASS[t2]
            P[t, t2] = T[c, c2] / len(CLASS_TOKENS[c2])  # class transition x uniform word choice
    P.setflags(write=False)
    return P


@lru_cache(maxsize=1)
def bigram_entropy() -> np.ndarray:
    """Return H[t] = entropy (nats) of P(. | t): used by the evaluation masks (H_t > 0)."""
    P = bigram_matrix()
    with np.errstate(divide="ignore", invalid="ignore"):  # 0 * log 0 is treated as 0 below
        H = -np.where(P > 0, P * np.log(P), 0.0).sum(axis=1)
    H.setflags(write=False)
    return H


@dataclass(frozen=True)
class SentenceTable:
    """All 4,960 possible sentences, padded, with their probabilities under the grammar.

    tokens:  (N, 8) int64, padded with -1 after the final "."
    lengths: (N,) int64, number of tokens including the final "."
    probs:   (N,) float64, probability of each sentence for a fresh draw (sums to 1)
    """

    tokens: np.ndarray
    lengths: np.ndarray
    probs: np.ndarray


@lru_cache(maxsize=1)
def sentence_table() -> SentenceTable:
    """Enumerate every sentence the grammar can produce, with exact probabilities.

    Enumeration mirrors the transition structure: subject NP = DET_S [ADJ] ANIMAL, then VERB,
    then either "." or PREP DET_O PLACE ".". Sampling fresh sentences from this table (data.py)
    is fully vectorised, which is why the table exists at all.
    """
    T = class_transition_matrix()
    ci = CLASSES.index  # short alias for readability below
    w = {c: CLASS_TOKENS[ci(c)] for c in CLASSES}  # class name -> token ids
    rows: list[list[int]] = []
    probs: list[float] = []
    for use_adj, use_pp in product([False, True], [False, True]):  # the 4 sentence shapes
        # Probability of the class path for this shape (word choices are uniform inside classes).
        p_shape = T[ci("END"), ci("DET_S")]
        p_shape *= T[ci("DET_S"), ci("ADJ")] * T[ci("ADJ"), ci("ANIMAL")] if use_adj else T[ci("DET_S"), ci("ANIMAL")]
        p_shape *= T[ci("ANIMAL"), ci("VERB")]
        if use_pp:
            p_shape *= T[ci("VERB"), ci("PREP")] * T[ci("PREP"), ci("DET_O")]
            p_shape *= T[ci("DET_O"), ci("PLACE")] * T[ci("PLACE"), ci("END")]
        else:
            p_shape *= T[ci("VERB"), ci("END")]
        # Class sequence for this shape.
        classes = ["DET_S"] + (["ADJ"] if use_adj else []) + ["ANIMAL", "VERB"]
        classes += ["PREP", "DET_O", "PLACE"] if use_pp else []
        n_combos = int(np.prod([len(w[c]) for c in classes]))  # number of word choices
        for words in product(*[w[c] for c in classes]):  # every word combination
            rows.append(list(words) + [END])
            probs.append(p_shape / n_combos)  # uniform within classes
    L = max(len(r) for r in rows)  # = 8
    tokens = np.full((len(rows), L), -1, dtype=np.int64)  # -1 padding marks "no token"
    for i, r in enumerate(rows):
        tokens[i, : len(r)] = r
    lengths = np.array([len(r) for r in rows], dtype=np.int64)
    probs_arr = np.array(probs, dtype=np.float64)
    for a in (tokens, lengths, probs_arr):
        a.setflags(write=False)
    return SentenceTable(tokens=tokens, lengths=lengths, probs=probs_arr)


def decode(tokens) -> str:
    """Turn a sequence of token ids into a space-separated string (for logs and examples)."""
    return " ".join(VOCAB[int(t)] for t in tokens)


def encode(text: str) -> list[int]:
    """Turn a space-separated string into token ids; raises KeyError-like ValueError on unknown words."""
    return [VOCAB.index(w) for w in text.split()]
