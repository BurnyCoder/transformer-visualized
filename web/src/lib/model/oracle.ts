// The Bayes-optimal "ideal reader" for the toy data, ported from src/tfviz/oracles.py.
//
// Global context: next to the model's prediction the UI shows what a perfect predictor that knows the
// data-generating process would say. Each sentence after the first is, with probability rho, a copy of
// a uniformly chosen earlier sentence. Given the completed sentences s_1..s_K and the current partial
// sentence u (length L), the posterior weights are
//   w_fresh ∝ (1 - rho [K>=1]) * prod_m P(u_m | u_{m-1}),   w_j ∝ (rho / K) * 1[s_j starts with u]
// and the prediction is w_fresh * P(. | x_t) + sum_j w_j * onehot(s_j[L]). pi = 1 - w_fresh is the
// belief that the current sentence is a copy. Derivation: docs/model-math.md section 3.

export interface OracleOut {
  probs: number[][]; // [t] distribution over the next token, for t = 0..T-1
  pi: number[]; // [t] posterior probability that the current sentence is a copy
}

/** Closed-form Bayes predictor. `bigram[a][b]` = P(next = b | current = a); BOS = 0, "." = 1. */
export function bayes(tokens: number[], bigram: number[][], pRep: number, BOS = 0, END = 1): OracleOut {
  const V = bigram.length;
  const sentences: number[][] = [];
  let partial: number[] = [];
  let likFresh = 1;
  let matching: number[] = [];
  const probs: number[][] = [];
  const pis: number[] = [];
  for (let t = 0; t < tokens.length; t++) {
    const x = tokens[t];
    if (x === BOS) {
      partial = []; likFresh = 1; matching = [];
    } else if (x === END) {
      sentences.push([...partial, x]); // a sentence just ended
      partial = []; likFresh = 1;
      matching = sentences.map((_, j) => j); // every earlier sentence matches the empty prefix
    } else {
      const prev = partial.length ? partial[partial.length - 1] : END;
      likFresh *= bigram[prev][x];
      const L = partial.length;
      matching = matching.filter((j) => sentences[j].length > L && sentences[j][L] === x);
      partial.push(x);
    }
    const K = sentences.length;
    const wFresh = (1 - pRep * (K >= 1 ? 1 : 0)) * likFresh;
    const wCopy = K ? pRep / K : 0;
    const Z = wFresh + wCopy * matching.length;
    const p = new Array<number>(V).fill(0);
    if (Z > 0) {
      for (let w = 0; w < V; w++) p[w] = (wFresh / Z) * bigram[x][w]; // fresh: follow the grammar
      for (const j of matching) p[sentences[j][partial.length]] += wCopy / Z; // copy j: its next word
      pis.push(1 - wFresh / Z);
    } else {
      for (let w = 0; w < V; w++) p[w] = bigram[x][w]; // ungrammatical input: fall back to the grammar
      pis.push(0);
    }
    probs.push(p);
  }
  return { probs, pi: pis };
}
