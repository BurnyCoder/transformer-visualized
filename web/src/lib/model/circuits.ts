// Weight-based circuits (Elhage et al. 2021) and the exact path expansion of the logits.
//
// Global context: the Circuits tab shows, for each head, its full QK circuit (which query word wants to
// attend to which key word), its positional QK circuit, its full OV circuit (how attending to a word
// changes the output logits), composition scores between layers, and the K-composition circuit that
// makes an induction head. All in TransformerLens's row-vector convention (see docs/model-math.md):
//   QK = W_Q W_K^T / sqrt(d_head),  OV = W_V W_O,
//   full QK = W_E QK W_E^T,  full OV = W_E OV W_U,  K-comp = W_E QK1 (W_E OV0)^T.
// Eigenvalue-based copying scores need a non-symmetric eigensolver and are precomputed in Python.

import { add, frob, mat, matmul, relu, scale, transpose, type Mat } from "./tensor";
import type { Cache } from "./forward";
import type { Model } from "./weights";

/** Residual-space QK bilinear form of head (l, h), including the 1/sqrt(d_head) score scale. */
export function qkForm(m: Model, l: number, h: number): Mat {
  return scale(matmul(m.layers[l].WQ[h], transpose(m.layers[l].WK[h])), 1 / Math.sqrt(m.arch.d_head));
}

/** Residual-space OV map of head (l, h): written vector = x_src @ OV. */
export function ovMap(m: Model, l: number, h: number): Mat {
  return matmul(m.layers[l].WV[h], m.layers[l].WO[h]);
}

/** Full QK circuit [query word, key word] of pre-softmax scores (token part only). */
export function fullQK(m: Model, l: number, h: number): Mat {
  return matmul(matmul(m.WE, qkForm(m, l, h)), transpose(m.WE));
}

/** Positional QK circuit [query position, key position] (layer 0 with standard positions). */
export function posQK(m: Model, l: number, h: number): Mat {
  return matmul(matmul(m.Wpos, qkForm(m, l, h)), transpose(m.Wpos));
}

/** Full OV circuit [attended word, output logit]. */
export function fullOV(m: Model, l: number, h: number): Mat {
  return matmul(matmul(m.WE, ovMap(m, l, h)), m.WU);
}

/** K-composition circuit [query word, word read by layer-0 head h0 at the key position]. */
export function kcompCircuit(m: Model, h0: number, h1: number): Mat {
  const left = matmul(m.WE, qkForm(m, 1, h1));
  return matmul(left, transpose(matmul(m.WE, ovMap(m, 0, h0))));
}

/** Q/K/V composition scores ||A B||_F / (||A||_F ||B||_F) from layer-0 heads (rows) to layer-1 heads (cols). */
export function compositionScores(m: Model): Record<"Q" | "K" | "V", (number | null)[][]> {
  const H = m.arch.n_heads;
  const out = { Q: [] as (number | null)[][], K: [] as (number | null)[][], V: [] as (number | null)[][] };
  for (let a = 0; a < H; a++) {
    const A = ovMap(m, 0, a);
    const rq: (number | null)[] = [], rk: (number | null)[] = [], rv: (number | null)[] = [];
    for (let b = 0; b < H; b++) {
      const QK = qkForm(m, 1, b);
      const pairs: [Mat, (number | null)[]][] = [[QK, rq], [transpose(QK), rk], [ovMap(m, 1, b), rv]];
      for (const [B, arr] of pairs) {
        const den = frob(A) * frob(B);
        arr.push(den > 1e-12 ? frob(matmul(A, B)) / den : null); // undefined for an all-zero circuit
      }
    }
    out.Q.push(rq); out.K.push(rk); out.V.push(rv);
  }
  return out;
}

/** One term of the path expansion: a chain of components applied to the embedding, read by W_U. */
export interface PathTerm {
  name: string; // "direct", "L0H0", "L0H0->L1H0", "MLP0->L1H1", ...
  order: number; // number of components on the path
  logits: Mat; // T x V contribution
}

/** Exact expansion of the logits into paths, with attention patterns and ReLU gates frozen from `c`.
 *  logits = W_U (1 + M1)(1 + A1)(1 + M0)(1 + A0) x0 -> 36 terms for our 2-layer model (sum = logits).
 *  Freezing the ReLU gates is our extension of the paper's attention-only expansion. */
export function pathExpansion(m: Model, c: Cache): PathTerm[] {
  const T = c.tokens.length;
  const x0 = m.arch.positional_embedding_type === "standard" ? add(c.embed, c.pos) : c.embed;
  type Fn = { name: string; f: (x: Mat) => Mat };
  const stages: Fn[][] = [];
  for (let l = 0; l < m.arch.n_layers; l++) {
    const L = m.layers[l];
    stages.push(
      Array.from({ length: m.arch.n_heads }, (_, h) => ({
        name: `L${l}H${h}`,
        f: (x: Mat) => matmul(matmul(c.pattern[l][h], matmul(x, L.WV[h])), L.WO[h]), // frozen pattern
      })),
    );
    if (L.Win && L.Wout) {
      const pre = c.mlpPre[l]!;
      const gate = mat(pre.rows, pre.cols);
      for (let i = 0; i < pre.data.length; i++) gate.data[i] = pre.data[i] > 0 ? 1 : 0; // frozen ReLU gate
      stages.push([{
        name: `MLP${l}`,
        f: (x: Mat) => {
          const h = matmul(x, L.Win!);
          for (let i = 0; i < h.data.length; i++) h.data[i] *= gate.data[i];
          return matmul(h, L.Wout!);
        },
      }]);
    }
  }
  const terms: PathTerm[] = [];
  const rec = (s: number, x: Mat, names: string[]) => {
    if (s === stages.length) {
      terms.push({ name: names.length ? names.join("->") : "direct", order: names.length, logits: matmul(x, m.WU) });
      return;
    }
    rec(s + 1, x, names); // skip this stage (the residual connection)
    for (const fn of stages[s]) rec(s + 1, fn.f(x), [...names, fn.name]);
  };
  rec(0, x0, []);
  void T;
  void relu;
  return terms;
}
