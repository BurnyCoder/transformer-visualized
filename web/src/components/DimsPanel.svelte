<!--
  "What the 32 numbers mean": explains every dimension of the residual stream and every weight block.
  Global context: for the hand-crafted model each group of dimensions has one designed meaning (written by one
  component, read by others), so the panel lists what it holds, who writes and reads it, and why it exists — e.g.
  why dim 30 is a constant 1 (a stand-in for bias terms) and why dim 31 flags <bos> (attention sinks). Texts come
  from src/tfviz/handcrafted_meta.py via web/src/data/handcrafted_meta.json. For trained and untrained models the
  residual stream has no privileged basis, so the panel explains that individual dimensions have no fixed meaning
  and how to read them instead.
-->
<script lang="ts">
  import meta from "../data/handcrafted_meta.json";
  import { app } from "../lib/state.svelte";
  import { compVar } from "../lib/colors";
  let { open = false }: { open?: boolean } = $props();
  const isHand = $derived(app.modelId === "handcrafted");
  const writerVar = (w: string) => (w === "embed" || w === "pos_embed" ? compVar(w === "embed" ? "embed" : "pos") : compVar(w));
  const range = (d: number[]) => (d.length === 1 ? `dim ${d[0]}` : `dims ${d[0]}–${d[d.length - 1]}`);
</script>

<details class="dims" {open} data-tour="dims">
  <summary>What the 32 numbers of the residual stream mean{isHand ? " (hand-crafted model)" : ""}</summary>
  {#if isHand}
    <p class="lead">In the hand-crafted model every group of dimensions has one job. Each group is written by one component and read by others; dimensions 10–29 start empty and get filled as the token moves up the layers.</p>
    <div class="rows">
      {#each meta.subspaces as s (s.name)}
        <div class="row">
          <div class="dimcol"><span class="chip" style:background={writerVar(s.written_by)}></span><b>{range(s.dims)}</b></div>
          <div class="body">
            <div class="title"><b>{s.name}</b>: {s.short}</div>
            <div class="wr">written by <b>{s.written_by}</b> · read by {s.read_by.join(", ")}</div>
            <p class="why">{s.why}</p>
          </div>
        </div>
      {/each}
    </div>
    <h4>How each weight block is built</h4>
    <div class="rows">
      {#each meta.components as c (c.part)}
        <div class="row comp">
          <div class="dimcol"><b>{c.part}</b></div>
          <div class="body"><p class="how">{c.how}</p><p class="why"><i>Why:</i> {c.why}</p></div>
        </div>
      {/each}
    </div>
  {:else}
    <p class="lead">
      In the {app.modelId === "random_s0" ? "untrained" : "trained"} model the 32 dimensions have <b>no fixed meanings</b>. Every layer reads the
      stream through its own weight matrix, so information lives in <i>directions</i> (combinations of dimensions), not in single
      dimensions. The paper calls this "no privileged basis": you could rotate the whole stream and every weight that touches it,
      and the model would compute exactly the same thing. That is why a single cell rarely means anything by itself.
    </p>
    <p class="lead">To read such a stream, ask what later parts do with it:</p>
    <ul>
      <li><b>Direct logit attribution</b> (Residual tab): how much each component's write pushes a given next word.</li>
      <li><b>Logit lens</b> (Residual tab): what the stream would predict if read out after each block.</li>
      <li><b>QK / OV circuits</b> (Circuits tab): which words each head looks for and what it writes, computed from the weights.</li>
    </ul>
    <p class="lead">Switch to the hand-crafted model to see a stream in which every dimension does have a designed meaning.</p>
  {/if}
</details>

<style>
  .dims { border: 1px solid var(--rule); border-radius: 12px; padding: 10px 14px; background: var(--surface); min-width: 0; }
  summary { cursor: pointer; font-weight: 700; font-size: 15px; min-height: 32px; display: list-item; }
  summary:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
  .lead { margin: 8px 0; font-size: 14px; max-width: 80ch; }
  ul { margin: 4px 0 8px 18px; padding: 0; font-size: 14px; }
  h4 { margin: 14px 0 6px; font-size: 14px; }
  .rows { display: grid; gap: 8px; }
  .row { display: grid; grid-template-columns: minmax(96px, 150px) minmax(0, 1fr); gap: 10px; border-top: 1px solid var(--rule); padding-top: 8px; }
  .dimcol { font-size: 13px; display: flex; gap: 6px; align-items: baseline; }
  .chip { width: 10px; height: 10px; border-radius: 3px; display: inline-block; flex: none; }
  .title { font-size: 14px; }
  .wr { font-size: 12px; color: var(--ink-3); margin-top: 1px; }
  .why, .how { margin: 4px 0 0; font-size: 13px; color: var(--ink-2); max-width: 82ch; line-height: 1.45; }
  .how { color: var(--ink); }
  @media (max-width: 600px) { .row { grid-template-columns: minmax(0, 1fr); gap: 2px; } }
</style>
