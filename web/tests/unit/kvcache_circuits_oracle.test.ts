// KV-cache decoding, circuits, path expansion, interventions and the Bayes oracle.
//
// Global context: the Generate button uses kvcache.extend (only the new position is computed) and the
// page claims the result is identical to recomputing everything; the Circuits tab claims the 36 path
// terms sum exactly to the logits; the "ideal reader" claims to be the Python Bayes oracle. Each claim
// is checked here.
import { describe, expect, it } from "vitest";
import { forward } from "../../src/lib/model/forward";
import { extend } from "../../src/lib/model/kvcache";
import { compositionScores, fullOV, pathExpansion } from "../../src/lib/model/circuits";
import { bayes } from "../../src/lib/model/oracle";
import { add } from "../../src/lib/model/tensor";
import { fixture, flat, loadBundle, loadModels, maxDiff } from "./helpers";

const bundle = loadBundle();
const models = loadModels();
const tokens: number[] = bundle.presets[0].tokens.slice(0, 20);

function close(a: Float64Array, b: Float64Array, tol = 1e-10): boolean {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) {
    if (a[i] === b[i]) continue; // also covers -Infinity === -Infinity
    if (Math.abs(a[i] - b[i]) > tol) return false;
  }
  return true;
}

for (const model of models) {
  describe(`${model.id}`, () => {
    it("incremental KV-cache decoding equals full recomputation", () => {
      let c = forward(model, tokens.slice(0, 5));
      for (let t = 5; t < tokens.length; t++) c = extend(model, c, tokens[t]);
      const full = forward(model, tokens);
      expect(close(c.logits.data, full.logits.data)).toBe(true);
      for (let l = 0; l < model.arch.n_layers; l++) {
        for (let h = 0; h < model.arch.n_heads; h++) {
          expect(close(c.k[l][h].data, full.k[l][h].data)).toBe(true);
          expect(close(c.v[l][h].data, full.v[l][h].data)).toBe(true);
          expect(close(c.pattern[l][h].data, full.pattern[l][h].data)).toBe(true);
          expect(close(c.scores[l][h].data, full.scores[l][h].data)).toBe(true);
        }
        expect(close(c.residPost[l].data, full.residPost[l].data)).toBe(true);
      }
    });

    it("KV-cache decoding also matches under ablation and a K-wire cut", () => {
      const iv = { ablate: ["L0H1", "MLP0"], mode: "mean" as const, kwire: { l0: 0, l1: 0 } };
      let c = forward(model, tokens.slice(0, 7), iv);
      for (let t = 7; t < tokens.length; t++) c = extend(model, c, tokens[t], iv);
      expect(close(c.logits.data, forward(model, tokens, iv).logits.data)).toBe(true);
    });

    it("path expansion terms sum exactly to the logits", () => {
      const c = forward(model, tokens);
      const terms = pathExpansion(model, c);
      expect(terms.length).toBe(36);
      const total = add(...terms.map((t) => t.logits));
      expect(close(total.data, c.logits.data, 1e-9)).toBe(true);
    });

    it("composition scores match the Python precomputation", () => {
      const pre = bundle.models.find((m: any) => m.id === model.id).precomputed.composition;
      const ours = compositionScores(model);
      for (const k of ["Q", "K", "V"] as const)
        for (let a = 0; a < 2; a++)
          for (let b = 0; b < 2; b++) {
            const p = pre[k][a][b];
            if (p === null) expect(ours[k][a][b]).toBeNull();
            else expect(Math.abs((ours[k][a][b] ?? NaN) - p)).toBeLessThan(1e-6);
          }
    });

    it("zero-ablating every head leaves only embeddings + MLPs", () => {
      const c = forward(model, tokens, { ablate: ["L0H0", "L0H1", "L1H0", "L1H1"], mode: "zero" });
      for (let l = 0; l < 2; l++) expect(c.attnOut[l].data.every((v) => v === 0)).toBe(true);
    });
  });
}

describe("hand-crafted model circuits", () => {
  const hc = models.find((m) => m.id === "handcrafted")!;
  it("the induction head's full OV circuit copies (diagonal is the row maximum for most words)", () => {
    const ov = fullOV(hc, 1, 0);
    let hits = 0;
    for (let w = 1; w < ov.rows; w++) {
      let best = 1;
      for (let j = 1; j < ov.cols; j++) if (ov.data[w * ov.cols + j] > ov.data[w * ov.cols + best]) best = j;
      if (best === w) hits++;
    }
    expect(hits).toBeGreaterThan(20);
  });
});

describe("Bayes oracle matches Python", () => {
  for (const id of ["handcrafted"]) {
    const fx = fixture(id);
    it.skipIf(!fx)("probs and pi", () => {
      fx.tokens.forEach((t: number[], b: number) => {
        const o = bayes(t, bundle.grammar.bigram, bundle.grammar.p_rep);
        expect(maxDiff(Float64Array.from(o.probs.slice(0, t.length - 1).flat()), flat(fx.bayes.probs[b]))).toBeLessThan(1e-12);
        expect(maxDiff(Float64Array.from(o.pi.slice(0, t.length - 1)), flat(fx.bayes.pi[b]))).toBeLessThan(1e-12);
      });
    });
  }
});
