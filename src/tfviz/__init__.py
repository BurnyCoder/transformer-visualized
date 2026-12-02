"""tfviz: data, models, evaluation and export for the transformer-visualized project.

Global context: the Python package produces everything the Svelte web app (web/) shows:
a toy word grammar (grammar.py), sequences with in-context repeats (data.py), exact reference
predictors (oracles.py), tiny 2-layer transformers (model.py, handcrafted.py, train.py), metrics
and circuit analyses (metrics.py, circuits.py, ablations.py), and the JSON bundle (export_web.py).
The single entry point is `uv run tfviz <phase>` (cli.py).
"""

__version__ = "0.1.0"
