// Turning logits into a next token: softmax with temperature, greedy argmax, seeded sampling.
//
// Global context: "Generate" in the UI appends one token at a time (autoregression). A seeded PRNG
// (mulberry32, a small well-known 32-bit generator) makes sampled generations reproducible for a given
// seed, which the guided tour relies on.

/** mulberry32 PRNG: returns a function producing uniform floats in [0, 1). */
export function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Softmax of logits / temperature (temperature -> 0 approaches argmax). */
export function softmaxT(logits: number[], temperature = 1): number[] {
  const t = Math.max(temperature, 1e-6);
  const mx = Math.max(...logits);
  const e = logits.map((v) => Math.exp((v - mx) / t));
  const s = e.reduce((a, b) => a + b, 0);
  return e.map((v) => v / s);
}

/** Index of the largest value. */
export function argmax(v: number[]): number {
  let best = 0;
  for (let i = 1; i < v.length; i++) if (v[i] > v[best]) best = i;
  return best;
}

/** Draw an index from a probability vector using `rand()` in [0, 1). */
export function sample(probs: number[], rand: () => number): number {
  const r = rand();
  let acc = 0;
  for (let i = 0; i < probs.length; i++) {
    acc += probs[i];
    if (r < acc) return i;
  }
  return probs.length - 1;
}
