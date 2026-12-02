<!--
  KV-cache view of autoregressive generation.
  Global context: each head's keys and values for every position so far, one row per position. When a
  token is generated, only the new bottom row is computed (its query attends over all cached rows);
  earlier rows never change because of the causal mask. After each generation the panel shows the check
  against a full recomputation of the whole sequence.
-->
<script lang="ts">
  import { app, VOCAB } from "../lib/state.svelte";
  import { compVar } from "../lib/colors";
  import Heatmap from "./ui/Heatmap.svelte";
  const c = $derived(app.cache);
  const labels = $derived(c.tokens.map((t, i) => `${VOCAB[t]}·${i}`));
  const T = $derived(c.tokens.length);
  const layers = $derived(Array.from({ length: app.model.arch.n_layers }, (_, l) => l));
  const heads = $derived(Array.from({ length: app.model.arch.n_heads }, (_, h) => h));
</script>

<section class="kv" data-tour="kv">
  <header>
    <h3>KV cache</h3>
    {#if app.lastGen}
      <p>
        The last step computed <b>1</b> new row per head and reused <b>{app.lastGen.reused}</b> cached rows. Largest difference in the logits
        compared with recomputing all {T} positions: <b>{app.lastGen.maxDiff.toExponential(1)}</b>.
      </p>
    {:else}
      <p>Press <b>Generate next token</b>. The new token's keys and values are added as one new row (outlined), and the earlier rows are reused rather than recomputed.</p>
    {/if}
  </header>
  <p>Each head keeps a K table and a V table: one row per position so far, 8 columns (d_head). Rows never change once computed, because a position cannot see later words.</p>
  <div class="grid">
    {#each layers as l (l)}
      {#each heads as h (h)}
        <div class="h" style:--hc={compVar(`L${l}H${h}`)}>
          <div class="t"><span class="sw"></span>L{l}H{h}</div>
          <Heatmap m={c.k[l][h]} rowLabels={labels} maxCell={9} title="K" highlightRow={app.lastGen ? T - 1 : -1} rowTitle="position" colTitle="dim" />
          <Heatmap m={c.v[l][h]} maxCell={9} title="V" highlightRow={app.lastGen ? T - 1 : -1} rowTitle="position" colTitle="dim" />
        </div>
      {/each}
    {/each}
  </div>
</section>

<style>
  .kv { border: 1px solid var(--rule); border-radius: 12px; padding: 12px 14px; background: var(--surface); display: grid; gap: 8px; min-width: 0; }
  h3 { margin: 0; font-size: 16px; }
  p { margin: 4px 0 0; font-size: 13px; color: var(--ink-2); }
  .grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(min(100%, 210px), 1fr)); gap: 10px; }
  .h { display: grid; grid-template-columns: auto auto; gap: 4px 8px; align-items: start; border-top: 3px solid var(--hc); padding-top: 4px; min-width: 0; }
  .t { grid-column: 1 / -1; font-size: 13px; font-weight: 650; display: flex; gap: 6px; align-items: center; }
  .sw { width: 9px; height: 9px; border-radius: 2px; background: var(--hc); }
</style>
