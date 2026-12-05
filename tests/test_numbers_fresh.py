"""Every number the paper and the generated documents quote exists, and the committed outputs are up to date.

Global context: no result is typed by hand (numbers.py). These tests fail when a paper `num("key")` or a template
`{{key}}` has no value in the results on disk (it would print "pending"), or when results/numbers.json, README.md or
reports/experiments/experiments.md were not regenerated after the results changed. They read only committed JSON files,
so they run in CI.
"""

import json
import re

import pytest

from tfviz import numbers
from tfviz.paths import RESULTS, REPORTS


@pytest.fixture(scope="module")
def fresh() -> dict[str, str]:
    return numbers.collect()


def _paper_keys() -> set[str]:
    keys = set()
    for p in (REPORTS / "paper").glob("*.typ"):
        keys |= set(re.findall(r'num\("([^"]+)"\)', p.read_text(encoding="utf-8")))
    return keys


def _template_keys() -> set[str]:
    keys = set()
    for tpl, _ in numbers.TEMPLATES:
        keys |= set(re.findall(r"\{\{(\w+)\}\}", tpl.read_text(encoding="utf-8")))
    return keys


def test_every_paper_key_has_a_value(fresh):
    missing = sorted(_paper_keys() - set(fresh))
    assert not missing, f"paper keys without a value (would print 'pending'): {missing}"


def test_every_template_key_has_a_value(fresh):
    missing = sorted(_template_keys() - set(fresh))
    assert not missing, f"template keys without a value (would print 'pending'): {missing}"


def test_committed_numbers_are_fresh(fresh):
    stored = json.loads((RESULTS / "numbers.json").read_text(encoding="utf-8"))
    stale = sorted(k for k in set(fresh) | set(stored) if fresh.get(k) != stored.get(k))
    assert not stale, f"results/numbers.json is stale; run `uv run tfviz numbers` ({len(stale)} keys, e.g. {stale[:5]})"


def test_rendered_documents_are_fresh(fresh):
    for tpl, out in numbers.TEMPLATES:
        want = re.sub(r"\{\{(\w+)\}\}", lambda m: fresh.get(m.group(1), "pending"), tpl.read_text(encoding="utf-8"))
        assert out.read_text(encoding="utf-8") == want, f"{out.name} is stale; run `uv run tfviz numbers`"
