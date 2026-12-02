// Shared test helpers: load the exported bundle and the float64 TransformerLens fixtures.
//
// Global context: src/tfviz/export_web.py writes web/src/data/bundle.json (weights, float32) and
// web/tests/fixtures/<model>.json (TransformerLens run_with_cache in float64). The forward pass is run
// on float32-rounded weights in both places, so activations should agree to ~1e-9.
import { readFileSync, existsSync } from "node:fs";
import { resolve } from "node:path";
import { decodeModel, type Model } from "../../src/lib/model/weights";

export const ROOT = resolve(__dirname, "../..");

export function loadBundle(): any {
  return JSON.parse(readFileSync(resolve(ROOT, "src/data/bundle.json"), "utf-8"));
}

export function loadModels(): Model[] {
  const b = loadBundle();
  return b.models.map((m: any) => decodeModel(m.id, m.arch, m.weights, m.mean_acts));
}

export function fixture(id: string): any | null {
  const p = resolve(ROOT, `tests/fixtures/${id}.json`);
  return existsSync(p) ? JSON.parse(readFileSync(p, "utf-8")) : null;
}

/** Max |a - b| over finite entries; null entries (masked -inf) must line up with -Infinity. */
export function maxDiff(a: ArrayLike<number>, b: (number | null)[]): number {
  let m = 0;
  for (let i = 0; i < b.length; i++) {
    const bv = b[i];
    if (bv === null) {
      if (a[i] !== -Infinity && !Number.isNaN(a[i])) return Infinity; // masked entry mismatch
      continue;
    }
    m = Math.max(m, Math.abs(a[i] - bv));
  }
  return m;
}

/** Flatten nested arrays. */
export function flat(x: any): any[] {
  return Array.isArray(x) ? x.flatMap(flat) : [x];
}
