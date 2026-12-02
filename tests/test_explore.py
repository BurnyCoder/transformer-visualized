"""Tests for the exploratory prefix-match target sets (src/tfviz/explore.py).

Global context: the exploratory analysis asks whether layer-1 heads attend to the Bayes-optimal copy target
(the token after an earlier sentence whose prefix equals the current partial sentence) rather than to any
token that followed an earlier occurrence of the current word. The target sets must be exactly right.
"""

import numpy as np

from tfviz import explore as ex
from tfviz import grammar as g


def test_bayes_targets_subset_of_one_token_targets():
    # sentences: "the cat sat ." (pos 1-4), "a dog sat ." (5-8), "the cat sat ." (9-12, a copy), then "the"
    toks = np.array([[g.BOS] + g.encode("the cat sat . a dog sat . the cat sat . the")])
    T = toks.shape[1]
    E = np.ones((1, T - 1), dtype=bool)
    bayes, one = ex.bayes_targets(toks, E)
    # Query at position 10 ("cat" in the third sentence, prefix "the cat"): the Bayes target is position 3
    # ("sat" after the first sentence's "the cat"); the one-token targets are positions after earlier "cat" (3).
    assert bayes[0, 10, 3] and one[0, 10, 3]
    # Query at position 11 ("sat", prefix "the cat sat"): Bayes target = position 4 (".") of sentence 1 only;
    # one-token targets = positions after every earlier "sat": 4 and 8.
    assert bayes[0, 11].nonzero()[0].tolist() == [4]
    assert sorted(one[0, 11].nonzero()[0].tolist()) == [4, 8]
    # Bayes targets are always one-token targets.
    assert not (bayes & ~one).any()


def test_offset_profile_of_perfect_previous_token_head():
    T = 10
    pat = np.zeros((1, T, T))
    pat[0, 0, 0] = 1
    for t in range(1, T):
        pat[0, t, t - 1] = 1
    prof = ex.offset_profile(pat)
    assert prof[1] == 1.0 and prof[0] < 0.2
