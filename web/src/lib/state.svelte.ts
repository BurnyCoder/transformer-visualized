// Global application state (Svelte 5 runes) and derived computations.
//
// Global context: one reactive object holds what the viewer controls (model, training checkpoint,
// sentence, focused position, step, ablations, generation settings). The forward pass, the Bayes
// oracle and the KV-cache demonstration are derived from it, so every view updates when anything
// changes. Large tensors are kept out of deep proxies ($state.raw / plain objects) for speed.

import bundleJson from "../data/bundle.json";
import { forward, type Cache, type Interventions } from "./model/forward";
import { extend } from "./model/kvcache";
import { bayes } from "./model/oracle";
import { argmax, mulberry32, sample, softmaxT } from "./model/decode";
import { decodeModel, type Model, type TensorB64, type Arch } from "./model/weights";
import { row } from "./model/tensor";
import { STEPS } from "./steps";

export interface BundleModel {
  id: string;
  label: string;
  description: string;
  arch: Arch;
  weights: Record<string, TensorB64>;
  mean_acts: Record<string, TensorB64>;
  precomputed: any;
  eval_test: any;
  checkpoints: { step: number; tokens_seen: number | null; weights: Record<string, TensorB64>; val: any }[];
  subspaces?: { name: string; dims: number[]; written_by: string; read_by: string[] }[];
  head_roles?: Record<string, string>;
  neuron_labels?: Record<string, string>;
  knobs?: any;
}

export const bundle = bundleJson as unknown as {
  provenance: { git_sha: string; created_utc: string };
  vocab: { tokens: string[]; token_class: number[]; classes: { id: string; label: string }[] };
  grammar: { bigram: number[][]; p_rep: number; class_transitions: Record<string, Record<string, number>> };
  models: BundleModel[];
  presets: { id: string; title: string; tokens: number[] }[];
  examples: { tokens: number[] }[];
  oracle_val: any;
  evidence: any;
};

export const VOCAB = bundle.vocab.tokens;
export const CLASS_OF = (t: number) => bundle.vocab.classes[bundle.vocab.token_class[t]].id;
export const N_CTX = bundle.models[0]?.arch.n_ctx ?? 24;

const decoded = new Map<string, Model>(); // decode each (model, checkpoint) once

/** Decoded model for an id and checkpoint index (-1 = final weights). */
export function getModel(id: string, ckpt = -1): Model {
  const key = `${id}@${ckpt}`;
  let m = decoded.get(key);
  if (!m) {
    const bm = bundle.models.find((x) => x.id === id)!;
    const w = ckpt >= 0 && bm.checkpoints[ckpt] ? bm.checkpoints[ckpt].weights : bm.weights;
    m = decodeModel(id, bm.arch, w, bm.mean_acts);
    decoded.set(key, m);
  }
  return m;
}

export const TABS = ["forward", "residual", "circuits", "evidence", "glossary"] as const;
export type Tab = (typeof TABS)[number];

function initialTab(): Tab {
  const h = typeof location !== "undefined" ? location.hash.slice(1) : "";
  return (TABS as readonly string[]).includes(h) ? (h as Tab) : "forward";
}

class AppState {
  modelId = $state(bundle.models.find((m) => m.id === "main_s0")?.id ?? bundle.models[0].id);
  ckpt = $state(-1); // -1: final weights; otherwise index into the model's checkpoints
  tokens = $state<number[]>([...bundle.presets[0].tokens]);
  focus = $state(bundle.presets[0].tokens.length - 1); // position whose computation the stage follows
  step = $state(0);
  playing = $state(false);
  speed = $state(1);
  tab = $state<Tab>(initialTab());
  ablate = $state<string[]>([]);
  ablateMode = $state<"zero" | "mean">("mean");
  kwire = $state<{ l0: number; l1: number } | null>(null);
  temperature = $state(0); // 0 = greedy
  seed = $state(7);
  tourOpen = $state(false);
  /** Last generation step, for the KV-cache panel: rows reused/computed and the check vs full recompute. */
  lastGen = $state.raw<{ computed: number; reused: number; maxDiff: number; position: number } | null>(null);

  bundleModel = $derived(bundle.models.find((m) => m.id === this.modelId)!);
  model = $derived(getModel(this.modelId, this.ckpt));
  interventions = $derived<Interventions>({ ablate: this.ablate, mode: this.ablateMode, kwire: this.kwire });
  cache: Cache = $derived(forward(this.model, this.tokens, this.interventions));
  oracle = $derived(bayes(this.tokens, bundle.grammar.bigram, bundle.grammar.p_rep));
  stepInfo = $derived(STEPS[this.step]);

  private rng = mulberry32(7);

  setTokens(t: number[]) {
    this.tokens = t.slice(0, N_CTX);
    this.focus = Math.min(this.focus, this.tokens.length - 1);
    this.lastGen = null;
  }

  loadPreset(i: number) {
    this.setTokens([...bundle.presets[i].tokens]);
    this.focus = this.tokens.length - 1;
  }

  /** Next-token distribution at the last position (temperature-adjusted). */
  nextProbs(): number[] {
    const last = this.cache.tokens.length - 1;
    return softmaxT(row(this.cache.logits, last), this.temperature || 1);
  }

  /** Autoregressive step with a KV cache: compute only the new position, verify against full recompute. */
  generate() {
    if (this.tokens.length >= N_CTX) return;
    const logits = row(this.cache.logits, this.tokens.length - 1);
    const next = this.temperature === 0 ? argmax(logits) : sample(softmaxT(logits, this.temperature), this.rng);
    const inc = extend(this.model, this.cache, next, this.interventions); // KV-cache path
    const full = forward(this.model, [...this.tokens, next], this.interventions); // reference
    let md = 0;
    for (let i = 0; i < full.logits.data.length; i++) md = Math.max(md, Math.abs(full.logits.data[i] - inc.logits.data[i]));
    this.tokens = [...this.tokens, next];
    this.focus = this.tokens.length - 1;
    this.lastGen = { computed: 1, reused: this.tokens.length - 1, maxDiff: md, position: this.tokens.length - 1 };
  }

  resetSeed() {
    this.rng = mulberry32(this.seed);
  }

  toggleAblate(name: string) {
    this.ablate = this.ablate.includes(name) ? this.ablate.filter((x) => x !== name) : [...this.ablate, name];
  }

  setTab(t: Tab) {
    this.tab = t;
    if (typeof history !== "undefined") history.replaceState(null, "", `#${t}`);
  }
}

export const app = new AppState();
