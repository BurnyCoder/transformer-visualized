// The TypeScript forward pass must reproduce TransformerLens's run_with_cache for every UI model.
//
// Global context: everything the page animates (q, k, v, scores, patterns, head writes, MLP neurons,
// residual stream, logits) comes from src/lib/model/forward.ts. These tests compare each tensor with the
// float64 TransformerLens cache exported by src/tfviz/export_web.py on the same tokens.
import { describe, expect, it } from "vitest";
import { forward } from "../../src/lib/model/forward";
import { fixture, flat, loadModels, maxDiff } from "./helpers";

const TOL = 1e-8;

for (const model of loadModels()) {
  const fx = fixture(model.id);
  describe.skipIf(!fx)(`forward pass matches TransformerLens: ${model.id}`, () => {
    fx.tokens.forEach((tokens: number[], b: number) => {
      const c = forward(model, tokens);
      const cache = fx.cache;
      const H = model.arch.n_heads;
      it(`sequence ${b}: embeddings and logits`, () => {
        expect(maxDiff(c.embed.data, flat(cache["hook_embed"][b]))).toBeLessThan(TOL);
        expect(maxDiff(c.pos.data, flat(cache["hook_pos_embed"][b]))).toBeLessThan(TOL);
        expect(maxDiff(c.logits.data, flat(fx.logits[b]))).toBeLessThan(1e-7);
      });
      for (let l = 0; l < model.arch.n_layers; l++) {
        it(`sequence ${b}: layer ${l} attention`, () => {
          for (let h = 0; h < H; h++) {
            // TL q/k/v/z are [pos, head, d_head]; select head h.
            const sel = (name: string) => cache[`blocks.${l}.attn.${name}`][b].map((r: number[][]) => r[h]);
            expect(maxDiff(c.q[l][h].data, flat(sel("hook_q")))).toBeLessThan(TOL);
            expect(maxDiff(c.k[l][h].data, flat(sel("hook_k")))).toBeLessThan(TOL);
            expect(maxDiff(c.v[l][h].data, flat(sel("hook_v")))).toBeLessThan(TOL);
            expect(maxDiff(c.scores[l][h].data, flat(cache[`blocks.${l}.attn.hook_attn_scores`][b][h]))).toBeLessThan(TOL);
            expect(maxDiff(c.pattern[l][h].data, flat(cache[`blocks.${l}.attn.hook_pattern`][b][h]))).toBeLessThan(TOL);
            expect(maxDiff(c.z[l][h].data, flat(sel("hook_z")))).toBeLessThan(TOL);
          }
          expect(maxDiff(c.attnOut[l].data, flat(cache[`blocks.${l}.hook_attn_out`][b]))).toBeLessThan(TOL);
          expect(maxDiff(c.residMid[l].data, flat(cache[`blocks.${l}.hook_resid_mid`][b]))).toBeLessThan(TOL);
        });
        it(`sequence ${b}: layer ${l} MLP and residual`, () => {
          if (c.mlpPre[l]) {
            expect(maxDiff(c.mlpPre[l]!.data, flat(cache[`blocks.${l}.mlp.hook_pre`][b]))).toBeLessThan(TOL);
            expect(maxDiff(c.mlpPost[l]!.data, flat(cache[`blocks.${l}.mlp.hook_post`][b]))).toBeLessThan(TOL);
            expect(maxDiff(c.mlpOut[l]!.data, flat(cache[`blocks.${l}.hook_mlp_out`][b]))).toBeLessThan(TOL);
          }
          expect(maxDiff(c.residPost[l].data, flat(cache[`blocks.${l}.hook_resid_post`][b]))).toBeLessThan(TOL);
        });
      }
    });
  });
}

describe("bundle sanity", () => {
  it("has at least the hand-crafted model", () => {
    expect(loadModels().map((m) => m.id)).toContain("handcrafted");
  });
});
