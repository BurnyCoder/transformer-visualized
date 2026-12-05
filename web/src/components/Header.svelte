<!--
  Page header: title, model switch (hand-crafted / trained / untrained), training-step slider for the
  trained model's checkpoints, and the guided-tour button.
-->
<script lang="ts">
  import { app, bundle } from "../lib/state.svelte";
  const ckpts = $derived(app.bundleModel.checkpoints ?? []);
  const ckLabel = $derived(app.ckpt < 0 || !ckpts[app.ckpt] ? "final" : `step ${ckpts[app.ckpt].step.toLocaleString()}`);
  let slider = $state(0);
  $effect(() => { slider = app.ckpt < 0 ? ckpts.length : app.ckpt; });
  function onSlide() { app.ckpt = slider >= ckpts.length ? -1 : slider; }
</script>

<header class="hdr">
  <div class="title">
    <h1>Transformer, visualized</h1>
    <p>Two layers, 32 numbers wide, 26 tokens: follow every number from a sentence to the next-word guess, and see how attention heads, MLPs and the residual stream work together.</p>
  </div>
  <div class="controls">
    <div class="seg" role="radiogroup" aria-label="Model" data-tour="models">
      {#each bundle.models as m (m.id)}
        <button role="radio" aria-checked={app.modelId === m.id} class:on={app.modelId === m.id} title={m.description}
          onclick={() => { app.modelId = m.id; app.ckpt = -1; }}>{m.label}</button>
      {/each}
    </div>
    <p class="mdesc">{app.bundleModel.description}</p>
    {#if ckpts.length}
      <label class="ck" data-tour="ckpt" title="Replay training: load the weights saved at that training step into every view.">training step <b>{ckLabel}</b>
        <input type="range" min="0" max={ckpts.length} bind:value={slider} oninput={onSlide} aria-label="Training checkpoint" />
      </label>
    {/if}
    <button class="tour" onclick={() => (app.tourOpen = true)}>Guided tour</button>
  </div>
</header>

<style>
  .hdr { display: grid; grid-template-columns: minmax(0, 1fr) auto; gap: 12px 24px; align-items: end; }
  h1 { margin: 0; font-size: clamp(30px, 4.2vw, 46px); line-height: 1.05; letter-spacing: -0.02em; font-weight: 800; text-wrap: balance; }
  .title p { margin: 8px 0 0; font-size: 16px; color: var(--ink-2); max-width: 62ch; }
  .controls { display: grid; gap: 8px; justify-items: end; }
  .seg { display: flex; border: 1px solid var(--rule); border-radius: 10px; overflow: hidden; }
  .seg button { min-height: 42px; padding: 0 14px; border: 0; border-right: 1px solid var(--rule); background: var(--surface); color: var(--ink); font: inherit; font-size: 14px; font-weight: 600; cursor: pointer; }
  .seg button:last-child { border-right: 0; }
  .seg button.on { background: var(--ink); color: var(--bg); }
  .seg button:focus-visible, .tour:focus-visible, input:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
  .mdesc { margin: 0; font-size: 13px; color: var(--ink-2); max-width: 46ch; text-align: right; }
  .ck { display: flex; gap: 8px; align-items: center; font-size: 13px; color: var(--ink-2); }
  .ck b { min-width: 7.5em; color: var(--ink); font-variant-numeric: tabular-nums; }
  .ck input { width: 180px; accent-color: var(--accent); }
  .tour { min-height: 40px; padding: 0 14px; border-radius: 10px; border: 1px solid var(--accent); background: transparent; color: var(--accent); font: inherit; font-weight: 650; cursor: pointer; }
  @media (max-width: 820px) { .hdr { grid-template-columns: minmax(0, 1fr); } .controls { justify-items: start; } }
</style>
