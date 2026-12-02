// Decode the JSON bundle written by src/tfviz/export_web.py into typed model objects.
//
// Global context: weights travel as little-endian float32 bytes in base64 with TransformerLens names
// and shapes (embed.W_E [V, D], blocks.{l}.attn.W_Q [H, D, Dh], ...). Here they become per-head Mat
// objects in float64 so the forward pass (forward.ts) can mirror TransformerLens exactly.

import { mat, type Mat } from "./tensor";

/** One serialised tensor: shape, dtype tag and base64 of the raw float32 bytes. */
export interface TensorB64 {
  shape: number[];
  dtype: "f32";
  b64: string;
}

/** Architecture fields shared with the Python ArchCfg dataclass. */
export interface Arch {
  n_layers: number;
  d_model: number;
  n_heads: number;
  d_head: number;
  d_mlp: number;
  n_ctx: number;
  d_vocab: number;
  act_fn: string;
  positional_embedding_type: "standard" | "shortformer";
  attn_only: boolean;
  mlp_only: boolean;
}

/** Weights of one transformer layer, split per head for readability. */
export interface Layer {
  WQ: Mat[]; // [head] d_model x d_head
  WK: Mat[];
  WV: Mat[];
  WO: Mat[]; // [head] d_head x d_model
  Win: Mat | null; // d_model x d_mlp (null for attention-only models)
  Wout: Mat | null; // d_mlp x d_model
}

/** A decoded model ready for forward(). */
export interface Model {
  id: string;
  arch: Arch;
  WE: Mat; // d_vocab x d_model
  Wpos: Mat; // n_ctx x d_model
  layers: Layer[];
  WU: Mat; // d_model x d_vocab
  meanZ: Mat[][]; // [layer][head] n_ctx x d_head, per-position mean z on val (mean ablation)
  meanMlp: (Mat | null)[]; // [layer] n_ctx x d_model, per-position mean MLP output on val
}

/** Decode base64 float32 bytes into a Float64Array (works in browsers and in Node/vitest). */
export function decodeF32(b64: string): Float64Array {
  const bin = atob(b64); // atob exists in browsers and in Node >= 16 (used by vitest)
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return Float64Array.from(new Float32Array(bytes.buffer));
}

/** Split a decoded tensor of shape [n, r, c] into n matrices r x c. */
function split3(t: TensorB64): Mat[] {
  const [n, r, c] = t.shape;
  const d = decodeF32(t.b64);
  return Array.from({ length: n }, (_, i) => mat(r, c, d.subarray(i * r * c, (i + 1) * r * c)));
}

/** A 2-D tensor as one matrix. */
function as2(t: TensorB64): Mat {
  return mat(t.shape[0], t.shape[1], decodeF32(t.b64));
}

/** Build a Model from the bundle's weights (+ optional mean activations for mean ablation). */
export function decodeModel(id: string, arch: Arch, w: Record<string, TensorB64>, meanActs?: Record<string, TensorB64>): Model {
  const layers: Layer[] = [];
  const meanZ: Mat[][] = [];
  const meanMlp: (Mat | null)[] = [];
  for (let l = 0; l < arch.n_layers; l++) {
    const p = `blocks.${l}.`;
    layers.push({
      WQ: split3(w[p + "attn.W_Q"]),
      WK: split3(w[p + "attn.W_K"]),
      WV: split3(w[p + "attn.W_V"]),
      WO: split3(w[p + "attn.W_O"]),
      Win: w[p + "mlp.W_in"] ? as2(w[p + "mlp.W_in"]) : null,
      Wout: w[p + "mlp.W_out"] ? as2(w[p + "mlp.W_out"]) : null,
    });
    const mz = meanActs?.[p + "attn.hook_z"]; // [n_ctx, head, d_head]
    if (mz) {
      const d = decodeF32(mz.b64);
      const [N, H, Dh] = mz.shape;
      meanZ.push(
        Array.from({ length: H }, (_, h) => {
          const m = mat(N, Dh);
          for (let i = 0; i < N; i++) for (let k = 0; k < Dh; k++) m.data[i * Dh + k] = d[(i * H + h) * Dh + k];
          return m;
        }),
      );
    } else meanZ.push([]);
    const mm = meanActs?.[p + "hook_mlp_out"];
    meanMlp.push(mm ? as2(mm) : null);
  }
  return { id, arch, WE: as2(w["embed.W_E"]), Wpos: as2(w["pos_embed.W_pos"]), layers, WU: as2(w["unembed.W_U"]), meanZ, meanMlp };
}
