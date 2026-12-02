<!--
  Explanation card for the current step: plain-language intuition, the exact equation, an expert note,
  and the section of "A Mathematical Framework for Transformer Circuits" it illustrates.
-->
<script lang="ts">
  import { app } from "../lib/state.svelte";
  import { STEPS } from "../lib/steps";
  import Tex from "./ui/Tex.svelte";
  const s = $derived(app.stepInfo);
</script>

<article class="card" data-tour="explain" aria-live="polite">
  <div class="kicker">Step {app.step + 1} of {STEPS.length}</div>
  <h2>{s.title}</h2>
  <p class="intu">{s.intuition}</p>
  <Tex tex={s.math} display />
  <p class="detail">{s.detail}</p>
  {#if s.cite}<a class="cite" href={s.cite.href} target="_blank" rel="noopener">{s.cite.label} ↗</a>{/if}
</article>

<style>
  .card { border: 1px solid var(--rule); border-radius: 12px; padding: 14px 16px; background: var(--surface); display: grid; gap: 8px; min-width: 0; }
  .kicker { font-size: 13px; color: var(--ink-3); font-variant-numeric: tabular-nums; }
  h2 { margin: 0; font-size: 21px; line-height: 1.15; letter-spacing: -0.01em; text-wrap: balance; }
  .intu { margin: 0; font-size: 16px; line-height: 1.5; max-width: 68ch; }
  .detail { margin: 0; font-size: 14px; color: var(--ink-2); max-width: 70ch; }
  .cite { font-size: 13px; color: var(--accent); text-decoration: none; }
  .cite:hover { text-decoration: underline; }
</style>
