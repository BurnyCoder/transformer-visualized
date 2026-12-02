// Conclusion (included from main.typ).
#let n = json("../../results/numbers.json")
#let num(key) = if key in n { n.at(key) } else { "pending" }

We built a verified, interactive view of a complete two-layer transformer. It covers the residual stream as an exact sum, QK/OV circuits, composition, autoregressive decoding with a KV cache, and a path expansion. We paired it with a toy task whose optimal predictor is known, and with a hand-crafted model of identical shape.

A preregistered study showed that the trained models solve the task almost optimally ($G =$ #num("main_G_ci")). They rely causally on a layer-1 head, but mostly not on the textbook previous-token → induction circuit, which the hand-crafted model implements exactly. For explanations and education, the lesson is to show mechanisms where they are known to hold, and to test before attributing a mechanism to a trained network.

Code, site, data, weights and every number are open: #link("https://github.com/BurnyCoder/transformer-visualized")[github.com/BurnyCoder/transformer-visualized].
