// The transformer forward pass, keeping every intermediate tensor (the "activation cache").
//
// Global context: this mirrors TransformerLens's HookedTransformer (v3.9.0) for our bias-free,
// LayerNorm-free models, including the hook names, so the UI can label every number with the name a
// mech-interp researcher would use, and so tests can compare it to a float64 run_with_cache dump:
//   x0 = W_E[t] + W_pos[i]                     hook_embed + hook_pos_embed  (standard positions)
//   q,k,v = x @ W_Q/W_K/W_V                    blocks.l.attn.hook_q/k/v
//   scores = q.k / sqrt(d_head), causal mask   blocks.l.attn.hook_attn_scores
//   pattern = softmax(scores)                  blocks.l.attn.hook_pattern
//   z = pattern @ v; head_out = z @ W_O        blocks.l.attn.hook_z (+ W_O)
//   resid_mid = x + sum_h head_out             blocks.l.hook_attn_out, hook_resid_mid
//   resid_post = mid + relu(mid W_in) W_out    blocks.l.mlp.hook_pre/post, hook_mlp_out, hook_resid_post
//   logits = x_final @ W_U
// Shortformer models add the positional embedding only to the query/key inputs of every layer
// (TL transformer_block.py), not to the residual stream or the values.
// References: Elhage et al. 2021, https://transformer-circuits.pub/2021/framework/index.html

import { add, gatherRows, headRows, mat, matmul, relu, scale, softmaxRows, sub, type Mat } from "./tensor";
import type { Model } from "./weights";

/** Everything computed in one forward pass. Index order: [layer][head] where relevant. */
export interface Cache {
  tokens: number[];
  embed: Mat; // T x D   hook_embed
  pos: Mat; // T x D     hook_pos_embed
  residPre: Mat[]; // [l] T x D
  q: Mat[][]; // [l][h] T x Dh
  k: Mat[][];
  v: Mat[][];
  scores: Mat[][]; // [l][h] T x T, masked entries = -Infinity
  pattern: Mat[][]; // [l][h] T x T
  z: Mat[][]; // [l][h] T x Dh
  headOut: Mat[][]; // [l][h] T x D  (z @ W_O): what each head writes into the residual stream
  attnOut: Mat[]; // [l] T x D
  residMid: Mat[]; // [l] T x D
  mlpPre: (Mat | null)[]; // [l] T x M
  mlpPost: (Mat | null)[];
  mlpOut: (Mat | null)[]; // [l] T x D
  residPost: Mat[]; // [l] T x D
  logits: Mat; // T x V
}

/** Optional causal interventions applied during the pass. */
export interface Interventions {
  /** Components to ablate: "L1H0", "MLP0", ... */
  ablate?: string[];
  /** zero: replace output by 0; mean: by its per-position mean on validation data. */
  mode?: "zero" | "mean";
  /** Cut the K-composition wire: remove layer-0 head `l0` output from layer-1 head `l1`'s key input only. */
  kwire?: { l0: number; l1: number } | null;
}

/** Scaled, causally masked attention scores q_i . k_j / sqrt(d_head) for j <= i (others -Infinity). */
export function attnScores(q: Mat, k: Mat, dHead: number): Mat {
  const T = q.rows;
  const s = mat(T, k.rows);
  const inv = 1 / Math.sqrt(dHead);
  for (let i = 0; i < T; i++)
    for (let j = 0; j < k.rows; j++) {
      if (j > i) {
        s.data[i * k.rows + j] = -Infinity; // causal mask: a position cannot look at the future
        continue;
      }
      let dot = 0;
      for (let c = 0; c < q.cols; c++) dot += q.data[i * q.cols + c] * k.data[j * k.cols + c];
      s.data[i * k.rows + j] = dot * inv;
    }
  return s;
}

/** Run the model on `tokens` (first token should be BOS) and return the full cache. */
export function forward(model: Model, tokens: number[], iv: Interventions = {}): Cache {
  const { arch } = model;
  const T = tokens.length;
  const ablate = new Set(iv.ablate ?? []);
  const mode = iv.mode ?? "zero";
  const shortformer = arch.positional_embedding_type === "shortformer";
  const embed = gatherRows(model.WE, tokens);
  const pos = headRows(model.Wpos, T);
  let x = shortformer ? embed : add(embed, pos); // residual stream entering layer 0
  const c: Cache = {
    tokens: [...tokens], embed, pos, residPre: [], q: [], k: [], v: [], scores: [], pattern: [], z: [], headOut: [],
    attnOut: [], residMid: [], mlpPre: [], mlpPost: [], mlpOut: [], residPost: [], logits: mat(0, 0),
  };
  for (let l = 0; l < arch.n_layers; l++) {
    const L = model.layers[l];
    c.residPre.push(x);
    const qkIn = shortformer ? add(x, pos) : x; // shortformer: positions only enter queries/keys
    const qs: Mat[] = [], ks: Mat[] = [], vs: Mat[] = [], ss: Mat[] = [], ps: Mat[] = [], zs: Mat[] = [], outs: Mat[] = [];
    for (let h = 0; h < arch.n_heads; h++) {
      let kIn = qkIn;
      if (iv.kwire && l === 1 && h === iv.kwire.l1) kIn = sub(qkIn, c.headOut[0][iv.kwire.l0]); // cut K-composition
      const q = matmul(qkIn, L.WQ[h]);
      const k = matmul(kIn, L.WK[h]);
      const v = matmul(x, L.WV[h]);
      const s = attnScores(q, k, arch.d_head);
      const p = softmaxRows(s);
      let z = matmul(p, v);
      if (ablate.has(`L${l}H${h}`)) z = mode === "zero" ? mat(T, arch.d_head) : headRows(model.meanZ[l][h], T);
      qs.push(q); ks.push(k); vs.push(v); ss.push(s); ps.push(p); zs.push(z);
      outs.push(matmul(z, L.WO[h])); // this head's write into the residual stream
    }
    c.q.push(qs); c.k.push(ks); c.v.push(vs); c.scores.push(ss); c.pattern.push(ps); c.z.push(zs); c.headOut.push(outs);
    const attnOut = add(...outs);
    c.attnOut.push(attnOut);
    const mid = add(x, attnOut);
    c.residMid.push(mid);
    if (L.Win && L.Wout) {
      const pre = matmul(mid, L.Win);
      const post = relu(pre);
      let out = matmul(post, L.Wout);
      if (ablate.has(`MLP${l}`)) out = mode === "zero" ? mat(T, arch.d_model) : headRows(model.meanMlp[l]!, T);
      c.mlpPre.push(pre); c.mlpPost.push(post); c.mlpOut.push(out);
      x = add(mid, out);
    } else {
      c.mlpPre.push(null); c.mlpPost.push(null); c.mlpOut.push(null);
      x = mid;
    }
    c.residPost.push(x);
  }
  c.logits = matmul(x, model.WU);
  return c;
}

/** The residual stream at the end, as the exact sum of component writes (no LayerNorm). */
export function componentWrites(model: Model, c: Cache): { name: string; m: Mat }[] {
  const out: { name: string; m: Mat }[] = [{ name: "embed", m: c.embed }];
  if (model.arch.positional_embedding_type === "standard") out.push({ name: "pos", m: c.pos });
  for (let l = 0; l < model.arch.n_layers; l++) {
    for (let h = 0; h < model.arch.n_heads; h++) out.push({ name: `L${l}H${h}`, m: c.headOut[l][h] });
    if (c.mlpOut[l]) out.push({ name: `MLP${l}`, m: c.mlpOut[l]! });
  }
  return out;
}

/** Scaled copy helper re-exported for UI code that animates partial sums. */
export const scaled = scale;
