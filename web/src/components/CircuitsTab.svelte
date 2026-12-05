<!--
  Circuits tab: what each head does, read off its weights (Elhage et al. 2021).
  - Full QK circuit W_E QK W_E^T: which query word wants to attend to which key word.
  - Positional QK circuit W_pos QK W_pos^T: a previous-token head shows a stripe just below the diagonal.
  - Full OV circuit W_E OV W_U: if attended to, which output words a source word promotes (diagonal = copying),
    with its eigenvalues and the copying score sum(lambda)/sum(|lambda|).
  - Composition scores between layers and the K-composition circuit of an induction head.
  - Path expansion: the logits as 36 exactly-additive paths (patterns and ReLU gates frozen).
-->
<script lang="ts">
  import { app, VOCAB } from "../lib/state.svelte";
  import { fullQK, posQK, fullOV, kcompCircuit, compositionScores, pathExpansion } from "../lib/model/circuits";
  import { row, add } from "../lib/model/tensor";
  import { softmaxT } from "../lib/model/decode";
  import { compVar } from "../lib/colors";
  import Heatmap from "./ui/Heatmap.svelte";
  import Bars from "./ui/Bars.svelte";
  import TokenRow from "./ui/TokenRow.svelte";

  const m = $derived(app.model);
  const L = $derived(m.arch.n_layers);
  const H = $derived(m.arch.n_heads);
  let sel = $state("L1H0");
  const sl = $derived(Number(sel[1]));
  const sh = $derived(Number(sel[3]));
  const qk = $derived(fullQK(m, sl, sh));
  const pqk = $derived(posQK(m, sl, sh));
  const ov = $derived(fullOV(m, sl, sh));
  const pre = $derived(app.ckpt < 0 ? app.bundleModel.precomputed : null);
  const eigs = $derived<number[][]>(pre?.ov_eigs?.[sel] ?? []);
  const copy = $derived<number | null>(pre?.copying_score?.[sel] ?? null);
  const comp = $derived(L >= 2 ? compositionScores(m) : null);
  const base = $derived(app.bundleModel.precomputed?.composition_baseline);
  let kc0 = $state(0), kc1 = $state(0);
  const kc = $derived(L >= 2 ? kcompCircuit(m, kc0, kc1) : null);
  const roles = $derived(app.bundleModel.head_roles ?? {});

  // Path expansion at the focused position.
  const f = $derived(Math.min(app.focus, app.cache.tokens.length - 1));
  const terms = $derived(pathExpansion(m, app.cache));
  let off = $state<string[]>([]);
  const predicted = $derived(row(app.cache.logits, f).reduce((b, v, i) => (i > 0 && v > row(app.cache.logits, f)[b] ? i : b), 1));
  const kept = $derived(terms.filter((t) => !off.includes(t.name)));
  const keptLogits = $derived(kept.length ? row(add(...kept.map((t) => t.logits)), f) : new Array(VOCAB.length).fill(0));
  const keptTop = $derived(softmaxT(keptLogits, 1).map((p, i) => ({ p, i })).filter((x) => x.i > 0).sort((a, b) => b.p - a.p).slice(0, 5));
  const contrib = $derived(
    terms.map((t) => ({ name: t.name, order: t.order, v: row(t.logits, f)[predicted] }))
      .sort((a, b) => Math.abs(b.v) - Math.abs(a.v)),
  );
  function preset(kind: "all" | "direct" | "first") {
    off = kind === "all" ? [] : terms.filter((t) => (kind === "direct" ? t.order > 0 : t.order > 1)).map((t) => t.name);
  }
  const fmtc = (v: number | null | undefined) => (v === null || v === undefined ? "—" : v.toFixed(3));
  const W = 150;
</script>

<div class="tab">
  <div class="headsel" role="tablist" aria-label="Choose a head" data-tour="headsel">
    {#each Array.from({ length: L }, (_, l) => l) as l (l)}
      {#each Array.from({ length: H }, (_, h) => h) as h (h)}
        {@const n = `L${l}H${h}`}
        <button role="tab" aria-selected={sel === n} class:on={sel === n} style:--hc={compVar(n)} onclick={() => (sel = n)}>
          <span class="sw"></span>{n}{#if roles[n]}<small>{roles[n].split(":")[0]}</small>{/if}
        </button>
      {/each}
    {/each}
  </div>

  <div class="grid3">
    <section class="panel">
      <h3>QK circuit: where {sel} looks</h3>
      <Heatmap m={qk} rowLabels={VOCAB} colLabels={VOCAB} maxCell={13} rowTitle="query word" colTitle="key word" title="Full QK: W_E · QK · W_Eᵀ (token part of the score)" />
      <p class="note">How to read: rows = the word doing the looking (query), columns = a word at an earlier position (key). Red = this head wants to attend there (higher pre-softmax score), blue = it avoids it. This is only the word-to-word part of the score: positions and anything earlier layers wrote add further terms, which is why a layer-1 head can look very different in its live attention pattern.</p>
      {#if m.arch.positional_embedding_type === "standard"}
        <Heatmap m={pqk} rowLabels={Array.from({ length: pqk.rows }, (_, i) => String(i))} colLabels={Array.from({ length: pqk.cols }, (_, i) => String(i))}
          maxCell={13} rowTitle="query position" colTitle="key position" title="Positional QK: W_pos · QK · W_posᵀ" />
        <p class="note">Position-to-position part of the score. A previous-token head shows a red stripe just below the diagonal (query at position i prefers key at i − 1). Only the lower triangle matters (the causal mask hides the rest).</p>
      {/if}
    </section>
    <section class="panel">
      <h3>OV circuit: what {sel} writes</h3>
      <Heatmap m={ov} rowLabels={VOCAB} colLabels={VOCAB} maxCell={13} rowTitle="attended word" colTitle="output logit" title="Full OV: W_E · W_V W_O · W_U (diagonal = copying)" />
      <p class="note">How to read: if the head puts all its attention on the row word, its write changes the next-word logits by the row's values. Red = that output word becomes more likely. A red diagonal means "predict the word I am looking at": copying. A head whose output is read only by later heads (not by W_U) shows an empty matrix here.</p>
      <div class="eig">
        <svg viewBox="0 0 {W} {W}" width={W} height={W} role="img" aria-label="eigenvalues of the OV circuit in the complex plane">
          <line x1="0" y1={W / 2} x2={W} y2={W / 2} class="ax" /><line x1={W / 2} y1="0" x2={W / 2} y2={W} class="ax" />
          <text x={W - 4} y={W / 2 - 4} class="axl" text-anchor="end">Re</text><text x={W / 2 + 4} y="10" class="axl">Im</text>
          {#if eigs.length}
            {@const mx = Math.max(...eigs.map(([a, b]) => Math.hypot(a, b)), 1e-9)}
            {#each eigs as [a, b], i (i)}
              <circle cx={W / 2 + (a / mx) * (W / 2 - 10)} cy={W / 2 - (b / mx) * (W / 2 - 10)} r="5" style:fill={compVar(sel)} class="pt" />
            {/each}
          {/if}
        </svg>
        <div class="eigtxt">
          <div class="big">{copy === null ? "—" : copy.toFixed(2)}</div>
          <div class="note">copying score Σλ/Σ|λ| ({app.ckpt < 0 ? (eigs.length ? `${eigs.length} non-zero eigenvalues` : "zero circuit") : "final weights only"}). The dots are the eigenvalues of the OV matrix; if they all lie on the positive real axis, the head raises the logit of whatever it attends to, so the score is +1. −1 = anti-copying (suppresses the attended word), ≈ 0 = neither. "—" = the circuit is zero.</div>
        </div>
      </div>
    </section>
    {#if comp && kc}
      <section class="panel">
        <h3>Composition between layers</h3>
        <p class="note">How strongly a layer-1 head's queries (Q), keys (K) or values (V) read the subspace that a layer-0 head writes into: ‖W_A W_B‖ / (‖W_A‖‖W_B‖), from 0 (disjoint) to 1 (fully aligned). K-composition is what an induction head needs: its keys read "the previous word" written by a previous-token head.</p>
        <table class="comp">
          <thead><tr><th></th>{#each ["Q", "K", "V"] as k (k)}<th colspan={H}>{k}-comp.</th>{/each}</tr>
            <tr><th>from ↓ to →</th>{#each ["Q", "K", "V"] as k (k)}{#each Array.from({ length: H }, (_, h) => h) as h (h)}<th>L1H{h}</th>{/each}{/each}</tr></thead>
          <tbody>
            {#each Array.from({ length: H }, (_, a) => a) as a (a)}
              <tr><th>L0H{a}</th>
                {#each ["Q", "K", "V"] as const as k (k)}
                  {#each Array.from({ length: H }, (_, b) => b) as b (b)}
                    {@const v = comp[k][a][b]}
                    <td class:hi={v !== null && base && v > base[k].mean + 3 * base[k].sd}>{fmtc(v)}</td>
                  {/each}
                {/each}
              </tr>
            {/each}
          </tbody>
        </table>
        {#if base}<p class="note">Random-matrix baseline of the same shapes: {base.K.mean.toFixed(3)} ± {base.K.sd.toFixed(3)} (sd). Bold = more than 3 sd above it. At d_model = 32 these scores are weak evidence; the wire cut in the Residual tab is the causal test.</p>{/if}
        <div class="ctrl">
          <label>L0 head <select bind:value={kc0}>{#each Array.from({ length: H }, (_, h) => h) as h (h)}<option value={h}>L0H{h}</option>{/each}</select></label>
          <label>L1 head <select bind:value={kc1}>{#each Array.from({ length: H }, (_, h) => h) as h (h)}<option value={h}>L1H{h}</option>{/each}</select></label>
        </div>
        <Heatmap m={kc} rowLabels={VOCAB} colLabels={VOCAB} maxCell={11} rowTitle="query word (current)" colTitle="word L0 head read at key"
          title="K-composition circuit: W_E·QK¹·(W_E·OV⁰)ᵀ — a diagonal means 'attend where the previous word equals me'" />
      </section>
    {/if}
  </div>

  <section class="panel" data-tour="paths">
    <h3>Path expansion at '{VOCAB[app.cache.tokens[f]]}' (position {f})</h3>
    <TokenRow />
    <p class="note">With this sentence's attention patterns and ReLU on/off gates frozen, the logits are exactly the sum of {terms.length} paths from the embeddings to W_U.
      Paths through two heads are "virtual heads". Freezing the MLP gates is our extension of the paper's attention-only expansion. Untick paths to see what the rest predicts.
      A path's <b>order</b> is how many components it passes through: order 0 is the direct path (embedding → unembedding, which sees only the current word and, with standard positions, its position), order 1 goes through one head or MLP, order 2 through two, and so on.</p>
    <div class="ctrl">
      <button onclick={() => preset("all")}>all paths</button>
      <button onclick={() => preset("direct")}>direct path only</button>
      <button onclick={() => preset("first")}>direct + single components</button>
    </div>
    <div class="cols">
      <div class="paths">
        {#each contrib as t (t.name)}
          <label class="path" class:offp={off.includes(t.name)}>
            <input type="checkbox" checked={!off.includes(t.name)} onchange={() => (off = off.includes(t.name) ? off.filter((x) => x !== t.name) : [...off, t.name])} />
            <span class="pn">{t.name}</span><span class="po">order {t.order}</span>
            <span class="pv">{t.v >= 0 ? "+" : ""}{t.v.toFixed(2)}</span>
          </label>
        {/each}
      </div>
      <div>
        <h4>Prediction from the ticked paths</h4>
        <Bars items={keptTop.map((x) => ({ label: VOCAB[x.i], value: x.p, strong: x.i === predicted }))} max={1} />
        <p class="note">Numbers on the left: each path's contribution to the logit of '{VOCAB[predicted]}' (the full model's top prediction).</p>
      </div>
    </div>
  </section>
</div>

<style>
  .tab { display: grid; gap: 14px; min-width: 0; }
  .headsel { display: flex; gap: 6px; flex-wrap: wrap; }
  .headsel button { display: flex; align-items: center; gap: 6px; min-height: 40px; padding: 0 12px; border-radius: 8px; border: 1px solid var(--rule); border-bottom: 3px solid var(--hc); background: var(--surface); color: var(--ink); cursor: pointer; font: inherit; font-size: 14px; font-weight: 650; }
  .headsel button.on { background: var(--ink); color: var(--bg); }
  .headsel small { font-weight: 400; font-size: 12px; opacity: 0.8; }
  .sw { width: 10px; height: 10px; border-radius: 3px; background: var(--hc); }
  .grid3 { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 340px), 1fr)); gap: 14px; align-items: start; }
  .panel { border: 1px solid var(--rule); border-radius: 12px; padding: 14px; background: var(--surface); display: grid; gap: 10px; min-width: 0; }
  h3 { margin: 0; font-size: 16px; }
  h4 { margin: 0 0 6px; font-size: 14px; }
  .note { margin: 0; font-size: 13px; color: var(--ink-2); }
  .eig { display: flex; gap: 12px; align-items: center; flex-wrap: wrap; }
  .ax { stroke: var(--rule); }
  .axl { font-size: 10px; fill: var(--ink-3); }
  .pt { stroke: var(--surface); stroke-width: 2; }
  .eigtxt { flex: 1; min-width: 140px; }
  .big { font-size: 34px; font-weight: 800; letter-spacing: -0.02em; }
  .comp { border-collapse: collapse; font-size: 12px; font-variant-numeric: tabular-nums; }
  .comp th, .comp td { padding: 4px 6px; border-bottom: 1px solid var(--rule); text-align: right; }
  .comp td.hi { font-weight: 800; }
  .ctrl { display: flex; gap: 8px; flex-wrap: wrap; align-items: center; font-size: 13px; color: var(--ink-2); }
  select { font-size: 14px; padding: 5px 6px; border-radius: 6px; border: 1px solid var(--rule); background: var(--surface); color: var(--ink); }
  button { min-height: 38px; padding: 0 12px; border-radius: 8px; border: 1px solid var(--rule); background: var(--surface); color: var(--ink); cursor: pointer; font: inherit; font-size: 14px; }
  .cols { display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1fr); gap: 16px; align-items: start; }
  .paths { display: grid; gap: 2px; max-height: 360px; overflow-y: auto; padding-right: 6px; }
  .path { display: grid; grid-template-columns: 22px minmax(0, 1fr) auto 4.2em; gap: 6px; align-items: center; font-size: 13px; padding: 3px 4px; border-radius: 6px; }
  .path:hover { background: var(--hover); }
  .path.offp { opacity: 0.45; }
  .pn { font-family: ui-monospace, monospace; font-size: 12px; overflow-wrap: anywhere; }
  .po { color: var(--ink-3); font-size: 11px; }
  .pv { text-align: right; font-variant-numeric: tabular-nums; }
  @media (max-width: 760px) { .cols { grid-template-columns: minmax(0, 1fr); } }
</style>
