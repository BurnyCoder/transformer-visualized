<!--
  Explanation card for the current step: plain-language intuition, the exact equation, an expert note,
  and the section of "A Mathematical Framework for Transformer Circuits" it illustrates.
-->
<script lang="ts">
  import { app } from "../lib/state.svelte";
  import { STEPS } from "../lib/steps";
  import Tex from "./ui/Tex.svelte";
  const s = $derived(app.stepInfo);
  // Model-specific caveat on the attention steps, from the preregistered evaluation (Evidence tab).
  const attnStep = $derived(["qkv", "scores", "pattern", "move", "write"].includes(s.kind));
  const ev = $derived(app.bundleModel.eval_test);
  const hs = $derived(ev?.heads_selected_on_val);
</script>

<article class="card" data-tour="explain" aria-live="polite">
  <div class="kicker">Step {app.step + 1} of {STEPS.length}</div>
  <h2>{s.title}</h2>
  <p class="intu">{s.intuition}</p>
  <Tex tex={s.math} display />
  <p class="detail">{s.detail}</p>
  {#if attnStep && app.modelId.startsWith("main") && ev && hs}
    <p class="note">
      <b>About the trained model:</b> its best layer-0 previous-token score is {Math.max(...ev.scores.prev_token[0]).toFixed(3)} (H1 threshold 0.4)
      and its layer-1 heads put {ev.scores.induction_gram[1].map((x: number) => x.toFixed(2)).join(" / ")} of their attention on
      "the word after an earlier copy" (on this grammar that is also attention to grammatically possible next words, so it
      does not by itself show induction). The preregistered tests found that most trained seeds solve the task without the textbook
      previous-token → induction circuit (see Evidence). Switch to the hand-crafted model to see that circuit cleanly.
    </p>
  {:else if attnStep && app.modelId === "handcrafted" && app.bundleModel.head_roles}
    <p class="note"><b>Hand-crafted roles:</b> {Object.entries(app.bundleModel.head_roles).map(([h, r]) => `${h}: ${r}`).join("; ")}.</p>
  {/if}
  {#if s.cite}<a class="cite" href={s.cite.href} target="_blank" rel="noopener">{s.cite.label} ↗</a>{/if}
</article>

<style>
  .card { border: 1px solid var(--rule); border-radius: 12px; padding: 14px 16px; background: var(--surface); display: grid; gap: 8px; min-width: 0; }
  .kicker { font-size: 13px; color: var(--ink-3); font-variant-numeric: tabular-nums; }
  h2 { margin: 0; font-size: 21px; line-height: 1.15; letter-spacing: -0.01em; text-wrap: balance; }
  .intu { margin: 0; font-size: 16px; line-height: 1.5; max-width: 68ch; }
  .detail { margin: 0; font-size: 14px; color: var(--ink-2); max-width: 70ch; }
  .cite { font-size: 13px; color: var(--accent); text-decoration: none; }
  .note { margin: 0; font-size: 14px; padding: 8px 10px; border-left: 3px solid var(--accent); background: var(--hover); border-radius: 0 8px 8px 0; max-width: 72ch; }
  .cite:hover { text-decoration: underline; }
</style>
