// Conclusion (included from main.typ).
#let n = json("../../results/numbers.json")
#let num(key) = if key in n { n.at(key) } else { "pending" }

We built a verified, interactive view of a complete two-layer transformer. It covers the residual stream as an exact sum, QK/OV circuits, composition, autoregressive decoding with a KV cache, and a path expansion. We paired it with a toy task whose optimal predictor is known, and with a hand-crafted model of identical shape.

A preregistered study showed that the trained models solve the task almost optimally ($G =$ #num("main_G_ci")). They rely causally on a layer-1 head, but in the main configuration mostly not on the textbook previous-token → induction circuit, which the hand-crafted model implements exactly. The same architecture does form that circuit when trained on repeated random spans (#num("a1_textbook_k")/5 seeds), and it appears in #num("x5_all_sensitivity_textbook_on_grammar") of #num("x5_all_sensitivity_n") sensitivity runs on the grammar. Which circuit a small transformer learns therefore depends on what the data reward and on the training configuration. An independent audit also showed that our in-distribution induction score could not tell induction from attention to grammatically appropriate earlier words. For explanations and education, the lesson is to show mechanisms where they are known to hold, and to test, with metrics that can tell the candidate mechanisms apart, before attributing a mechanism to a trained network.

Code, site, data, weights and every number are open: #link("https://github.com/BurnyCoder/transformer-visualized")[github.com/BurnyCoder/transformer-visualized].
