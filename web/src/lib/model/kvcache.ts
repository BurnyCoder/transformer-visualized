// Autoregressive decoding with a KV cache: append one token and compute only the new position.
//
// Global context: with a causal mask, position i never depends on positions j > i, so after appending
// a token every earlier residual vector, key and value is unchanged. Real inference engines therefore
// cache K and V per layer and head and, for each new token, compute only its own q, k, v and attention
// row over the cached keys. `extend` does exactly that and returns a Cache identical (to rounding) to a
// full recomputation (checked in tests/unit/kvcache.test.ts), so the UI can show "1 column computed,
// T reused" without approximating anything.

import { appendRow, mat, matmul, relu, softmaxRows, type Mat } from "./tensor";
import type { Cache, Interventions } from "./forward";
import type { Model } from "./weights";

/** Row vector (1 x n) helper. */
function rowMat(m: Mat, r: number): Mat {
  return { rows: 1, cols: m.cols, data: m.data.slice(r * m.cols, (r + 1) * m.cols) };
}

/** Grow a T x T masked matrix to (T+1) x (T+1): old rows get a masked last column, then `newRow`. */
function growSquare(m: Mat, newRow: ArrayLike<number>, fill: number): Mat {
  const T = m.rows;
  const out = mat(T + 1, T + 1);
  for (let i = 0; i < T; i++) {
    out.data.set(m.data.subarray(i * T, (i + 1) * T), i * (T + 1));
    out.data[i * (T + 1) + T] = fill; // old queries can never attend to the new (future) key
  }
  out.data.set(newRow, T * (T + 1));
  return out;
}

/** Add two 1 x n row vectors. */
function addRow(a: Mat, b: Mat): Mat {
  const out = mat(1, a.cols);
  for (let i = 0; i < a.cols; i++) out.data[i] = a.data[i] + b.data[i];
  return out;
}

/** Append `token` to the sequence in `prev`, computing only position T = prev.tokens.length. */
export function extend(model: Model, prev: Cache, token: number, iv: Interventions = {}): Cache {
  const { arch } = model;
  const T = prev.tokens.length; // index of the new position
  if (T >= arch.n_ctx) throw new Error("context is full");
  const ablate = new Set(iv.ablate ?? []);
  const mode = iv.mode ?? "zero";
  const shortformer = arch.positional_embedding_type === "shortformer";
  const e = rowMat(model.WE, token);
  const p = rowMat(model.Wpos, T);
  let x = shortformer ? e : addRow(e, p); // new residual row entering layer 0
  const c: Cache = {
    tokens: [...prev.tokens, token], embed: appendRow(prev.embed, e.data), pos: appendRow(prev.pos, p.data),
    residPre: [], q: [], k: [], v: [], scores: [], pattern: [], z: [], headOut: [], attnOut: [], residMid: [],
    mlpPre: [], mlpPost: [], mlpOut: [], residPost: [], logits: prev.logits,
  };
  const newHeadOut0: Mat[] = []; // layer-0 head writes at the new position (needed for the K-wire cut)
  for (let l = 0; l < arch.n_layers; l++) {
    const L = model.layers[l];
    c.residPre.push(appendRow(prev.residPre[l], x.data));
    const qkIn = shortformer ? addRow(x, p) : x;
    const qs: Mat[] = [], ks: Mat[] = [], vs: Mat[] = [], ss: Mat[] = [], ps: Mat[] = [], zs: Mat[] = [], outs: Mat[] = [];
    let attnRow = mat(1, arch.d_model);
    for (let h = 0; h < arch.n_heads; h++) {
      let kIn = qkIn;
      if (iv.kwire && l === 1 && h === iv.kwire.l1) {
        kIn = mat(1, arch.d_model);
        for (let i = 0; i < arch.d_model; i++) kIn.data[i] = qkIn.data[i] - newHeadOut0[iv.kwire.l0].data[i];
      }
      const qNew = matmul(qkIn, L.WQ[h]); // only the new query ...
      const K = appendRow(prev.k[l][h], matmul(kIn, L.WK[h]).data); // ... and one new key/value row
      const V = appendRow(prev.v[l][h], matmul(x, L.WV[h]).data);
      const sRow = mat(1, T + 1);
      for (let j = 0; j <= T; j++) {
        let dot = 0;
        for (let d = 0; d < arch.d_head; d++) dot += qNew.data[d] * K.data[j * arch.d_head + d];
        sRow.data[j] = dot / Math.sqrt(arch.d_head);
      }
      const pRow = softmaxRows(sRow);
      let zRow = matmul(pRow, V); // attend over cached + new values
      if (ablate.has(`L${l}H${h}`)) zRow = mode === "zero" ? mat(1, arch.d_head) : rowMat(model.meanZ[l][h], T);
      const outRow = matmul(zRow, L.WO[h]);
      if (l === 0) newHeadOut0.push(outRow);
      qs.push(appendRow(prev.q[l][h], qNew.data)); ks.push(K); vs.push(V);
      ss.push(growSquare(prev.scores[l][h], sRow.data, -Infinity));
      ps.push(growSquare(prev.pattern[l][h], pRow.data, 0));
      zs.push(appendRow(prev.z[l][h], zRow.data));
      outs.push(appendRow(prev.headOut[l][h], outRow.data));
      attnRow = addRow(attnRow, outRow);
    }
    c.q.push(qs); c.k.push(ks); c.v.push(vs); c.scores.push(ss); c.pattern.push(ps); c.z.push(zs); c.headOut.push(outs);
    c.attnOut.push(appendRow(prev.attnOut[l], attnRow.data));
    const mid = addRow(x, attnRow);
    c.residMid.push(appendRow(prev.residMid[l], mid.data));
    if (L.Win && L.Wout) {
      const pre = matmul(mid, L.Win);
      const post = relu(pre);
      let out = matmul(post, L.Wout);
      if (ablate.has(`MLP${l}`)) out = mode === "zero" ? mat(1, arch.d_model) : rowMat(model.meanMlp[l]!, T);
      c.mlpPre.push(appendRow(prev.mlpPre[l]!, pre.data));
      c.mlpPost.push(appendRow(prev.mlpPost[l]!, post.data));
      c.mlpOut.push(appendRow(prev.mlpOut[l]!, out.data));
      x = addRow(mid, out);
    } else {
      c.mlpPre.push(null); c.mlpPost.push(null); c.mlpOut.push(null);
      x = mid;
    }
    c.residPost.push(appendRow(prev.residPost[l], x.data));
  }
  c.logits = appendRow(prev.logits, matmul(x, model.WU).data);
  return c;
}
