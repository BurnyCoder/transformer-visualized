<!--
  Residual stream tab: the stream as an exact sum, direct logit attribution, the logit lens, and live
  causal interventions (ablate heads/MLPs, cut the K-composition wire).
  Global context: with no LayerNorm, x_final = embed + pos + sum(head writes) + sum(MLP writes) exactly,
  so each component's effect on a logit is (its write) . W_U[:, word] (Elhage et al. 2021, "residual
  stream as a communication channel"). The logit lens reads the stream after each block with W_U.
-->
<script lang="ts">
  import { app, VOCAB } from "../lib/state.svelte";
  import { componentWrites, forward } from "../lib/model/forward";
  import { row, matmul, type Mat } from "../lib/model/tensor";
  import { softmaxT } from "../lib/model/decode";
  import { compVar } from "../lib/colors";
  import Strip from "./ui/Strip.svelte";
  import Bars from "./ui/Bars.svelte";
  import TokenRow from "./ui/TokenRow.svelte";
  import DimsPanel from "./DimsPanel.svelte";
  import meta from "../data/handcrafted_meta.json";

  const c = $derived(app.cache);
  const f = $derived(Math.min(app.focus, c.tokens.length - 1));
  const writes = $derived(componentWrites(app.model, c));
  const bands = $derived(app.modelId === "handcrafted" ? meta.subspaces : []);
  const logits = $derived(row(c.logits, f));
  const predicted = $derived(logits.reduce((b, v, i) => (i > 0 && v > logits[b] ? i : b), 1));
  let targetChoice = $state<"pred" | "actual" | number>("pred");
  const actual = $derived(f + 1 < c.tokens.length ? c.tokens[f + 1] : null);
  const target = $derived(targetChoice === "pred" ? predicted : targetChoice === "actual" ? (actual ?? predicted) : targetChoice);
  const mx = $derived(Math.max(1e-9, ...writes.flatMap((w) => row(w.m, f).map(Math.abs))));

  const dla = $derived(
    writes.map((w) => {
      const v = row(w.m, f);
      let s = 0;
      for (let d = 0; d < v.length; d++) s += v[d] * app.model.WU.data[d * app.model.WU.cols + target];
      return { label: w.name, value: s, color: compVar(w.name) };
    }),
  );

  // Logit lens: read the residual stream after each block with the unembedding.
  const lens = $derived.by(() => {
    const pts: { name: string; m: Mat }[] = [{ name: "x₀ (embeddings)", m: c.residPre[0] }];
    for (let l = 0; l < app.model.arch.n_layers; l++) {
      pts.push({ name: `after layer ${l} attention`, m: c.residMid[l] });
      if (c.mlpOut[l]) pts.push({ name: `after MLP ${l}`, m: c.residPost[l] });
    }
    return pts.map((p) => {
      const lg = row(matmul({ rows: 1, cols: p.m.cols, data: p.m.data.slice(f * p.m.cols, (f + 1) * p.m.cols) }, app.model.WU), 0);
      const pr = softmaxT(lg, 1);
      const top = pr.map((v, i) => ({ v, i })).filter((x) => x.i > 0).sort((a, b) => b.v - a.v).slice(0, 3);
      return { name: p.name, top };
    });
  });

  // Effect of the current interventions on this sentence (mean loss over all predictions).
  const clean = $derived(forward(app.model, c.tokens));
  function meanLoss(cc: typeof c): number {
    let s = 0, n = 0;
    for (let t = 0; t + 1 < cc.tokens.length; t++) {
      const lg = row(cc.logits, t);
      const m = Math.max(...lg);
      const lse = m + Math.log(lg.reduce((a, v) => a + Math.exp(v - m), 0));
      s += lse - lg[cc.tokens[t + 1]]; n++;
    }
    return n ? s / n : 0;
  }
  const comps = $derived([
    ...Array.from({ length: app.model.arch.n_layers }, (_, l) => [
      ...Array.from({ length: app.model.arch.n_heads }, (_, h) => `L${l}H${h}`),
      ...(app.model.arch.attn_only ? [] : [`MLP${l}`]),
    ]).flat(),
  ]);
  let wireL0 = $state(0), wireL1 = $state(0);
</script>

<div class="tab">
  <DimsPanel />
  <TokenRow />
  <div class="cols">
    <section class="panel" data-tour="sum">
      <h3>The residual stream at '{VOCAB[c.tokens[f]]}' is a sum</h3>
      <p class="note">Each component's write at this position, one shared colour scale. Untick a component to ablate it and watch every view update.</p>
      <div class="stack">
        {#each writes as w (w.name)}
          <div class="wr">
            {#if comps.includes(w.name)}
              <input type="checkbox" checked={!app.ablate.includes(w.name)} onchange={() => app.toggleAblate(w.name)} aria-label="keep {w.name}" />
            {:else}<span class="ph"></span>{/if}
            <Strip values={row(w.m, f)} max={mx} label={w.name} cell={13} color={compVar(w.name)} dim={app.ablate.includes(w.name)} {bands} />
          </div>
        {/each}
        <div class="wr"><span class="ph"></span><Strip values={row(c.residPost[c.residPost.length - 1], f)} label="= final residual stream" cell={13} {bands} /></div>
      </div>
      <div class="ctrl">
        <label>ablation
          <select bind:value={app.ablateMode} aria-label="Ablation mode">
            <option value="mean">mean (replace by average output)</option>
            <option value="zero">zero (remove output)</option>
          </select>
        </label>
        <button onclick={() => (app.ablate = [])} disabled={!app.ablate.length}>restore all</button>
      </div>
      <p class="note"><b>Zero</b> ablation deletes a component's output. <b>Mean</b> ablation replaces it with its average output at that position (over the first 2,000 validation sequences): it keeps the typical "background" the rest of the model expects but removes everything specific to this sentence, so it is usually the fairer test.</p>
    </section>

    <section class="panel">
      <h3>Who pushes the logit of
        <select bind:value={targetChoice} aria-label="Target word">
          <option value="pred">predicted: '{VOCAB[predicted]}'</option>
          {#if actual !== null}<option value="actual">actual next: '{VOCAB[actual]}'</option>{/if}
          {#each VOCAB.map((w, i) => ({ w, i })).filter((x) => x.i > 0) as o (o.i)}<option value={o.i}>{o.w}</option>{/each}
        </select>
      </h3>
      <Bars items={dla} signed fmt={(v) => v.toFixed(2)} />
      <p class="note">Direct logit attribution: write · W_U[:, '{VOCAB[target]}']. The bars sum exactly to the logit {logits[target].toFixed(2)}.</p>

      <h3 data-tour="lens">Logit lens: the prediction forming</h3>
      <p class="note">Each row reads the residual stream after one block through the final unembedding W_U, as if the model stopped there. You can watch the guess form as layers add their contributions.</p>
      <table class="lens">
        <thead><tr><th>read after</th><th>top-3 next words</th></tr></thead>
        <tbody>
          {#each lens as r (r.name)}
            <tr><td>{r.name}</td><td>{#each r.top as t (t.i)}<span class="tk">{VOCAB[t.i]} <i>{(t.v * 100).toFixed(0)}%</i></span>{/each}</td></tr>
          {/each}
        </tbody>
      </table>

      <h3>Cut the K-composition wire</h3>
      <p class="note">Remove one layer-0 head's write from one layer-1 head's <b>key</b> input only (its queries and values are unchanged). If the layer-1 head is an induction head fed by a previous-token head, its induction attention disappears.</p>
      <div class="ctrl">
        <label>from <select bind:value={wireL0}>{#each [0, 1] as h (h)}<option value={h}>L0H{h}</option>{/each}</select></label>
        <label>into keys of <select bind:value={wireL1}>{#each [0, 1] as h (h)}<option value={h}>L1H{h}</option>{/each}</select></label>
        <button class:on={app.kwire !== null} onclick={() => (app.kwire = app.kwire ? null : { l0: wireL0, l1: wireL1 })} data-tour="kwire">
          {app.kwire ? `wire cut (L0H${app.kwire.l0} → L1H${app.kwire.l1}): restore` : "cut wire"}
        </button>
      </div>
      <p class="effect" title="Average of −ln p(actual next word) over every position of the sentence; lower is better.">Mean loss on this sentence: <b>{meanLoss(c).toFixed(3)}</b> nats
        {#if app.ablate.length || app.kwire}(without interventions {meanLoss(clean).toFixed(3)}){/if}</p>
    </section>
  </div>
</div>

<style>
  .tab { display: grid; gap: 14px; min-width: 0; }
  .cols { display: grid; grid-template-columns: minmax(0, 1.1fr) minmax(0, 1fr); gap: 16px; align-items: start; }
  .panel { border: 1px solid var(--rule); border-radius: 12px; padding: 14px; background: var(--surface); display: grid; gap: 10px; min-width: 0; }
  h3 { margin: 6px 0 0; font-size: 16px; display: flex; gap: 8px; align-items: center; flex-wrap: wrap; }
  .note { margin: 0; font-size: 13px; color: var(--ink-2); }
  .stack { display: grid; gap: 5px; }
  .wr { display: grid; grid-template-columns: 24px minmax(0, 1fr); gap: 6px; align-items: end; }
  .wr input { width: 18px; height: 18px; accent-color: var(--accent); margin-bottom: 2px; }
  .ph { width: 18px; }
  .ctrl { display: flex; gap: 10px; flex-wrap: wrap; align-items: center; font-size: 13px; color: var(--ink-2); }
  select { font-size: 14px; padding: 5px 6px; border-radius: 6px; border: 1px solid var(--rule); background: var(--surface); color: var(--ink); }
  button { min-height: 38px; padding: 0 12px; border-radius: 8px; border: 1px solid var(--rule); background: var(--surface); color: var(--ink); cursor: pointer; font: inherit; font-size: 14px; }
  button.on { background: var(--neg); color: #fff; border-color: var(--neg); }
  button:disabled { opacity: 0.4; }
  .lens { border-collapse: collapse; font-size: 13px; width: 100%; }
  .lens th, .lens td { text-align: left; padding: 5px 6px; border-bottom: 1px solid var(--rule); }
  .lens th { color: var(--ink-3); font-weight: 600; }
  .tk { display: inline-block; margin-right: 10px; white-space: nowrap; }
  .tk i { color: var(--ink-3); font-style: normal; font-variant-numeric: tabular-nums; }
  .effect { margin: 0; font-size: 14px; }
  @media (max-width: 860px) { .cols { grid-template-columns: minmax(0, 1fr); } }
</style>
