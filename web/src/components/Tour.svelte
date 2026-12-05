<!--
  Guided tour: a short sequence of cards that set up the page (tab, step, focused word, model) and
  outline the element being explained. Global context: the fastest path through the main ideas of
  Elhage et al. 2021 for a first-time visitor; every card can be left at any time.
-->
<script lang="ts">
  import { untrack } from "svelte";
  import { app, bundle } from "../lib/state.svelte";
  import { STEPS } from "../lib/steps";
  import type { Tab } from "../lib/state.svelte";

  interface Card { title: string; text: string; target: string; tab: Tab; step?: string; focus?: "last" | "repeat" | number; model?: string; preset?: number }
  const stepIdx = (id: string) => STEPS.findIndex((s) => s.id === id);
  const CARDS: Card[] = [
    { title: "A transformer you can see inside", text: "This model reads a sentence made of 26 possible tokens (24 words, a full stop and a start token) and guesses the next one. It is small enough that every number in it fits on screen. Edit the sentence here at any time.", target: "composer", tab: "forward", step: "tokens", preset: 0, focus: "last" },
    { title: "The residual stream", text: "The thick line is the residual stream: one vector of 32 numbers per word. Each block reads from it and adds its result back at a '+'. Nothing else connects the parts.", target: "metro", tab: "forward", step: "pos" },
    { title: "Step through a forward pass", text: "Use these controls (or the arrow keys) to walk through all 22 steps. The stage always follows the highlighted word.", target: "player", tab: "forward", step: "embed" },
    { title: "Layer 0: look one word back", text: "In the hand-crafted model, head L0H0 attends to the previous word and writes 'the previous word was X' into the stream. The arcs show where the highlighted word is looking.", target: "stage", tab: "forward", step: "pattern0", focus: "repeat", model: "handcrafted" },
    { title: "Layer 1: find the earlier copy", text: "The sentence repeats. In the second copy, head L1H0 looks for the word that followed an earlier copy of the current word. It can only find it because its keys read what L0H0 wrote: K-composition, the textbook induction circuit.", target: "stage", tab: "forward", step: "pattern1", focus: "repeat", model: "handcrafted" },
    { title: "And the trained model?", text: "Now the trained model on the same word. Does it use the same circuit? Compare its layer-0 and layer-1 patterns; the Evidence tab reports what the preregistered tests found.", target: "stage", tab: "forward", step: "pattern1", focus: "repeat", model: "main_s0" },
    { title: "The MLP: a lookup table", text: "The MLP works word by word. In the hand-crafted model each layer-0 neuron fires for exactly one word and writes which word classes may follow it.", target: "stage", tab: "forward", step: "mlpRelu0", model: "handcrafted" },
    { title: "Model vs ideal reader", text: "Compare the model's guess with the grammar alone and with a Bayes-optimal reader that knows sentences repeat.", target: "stage", tab: "forward", step: "probs", focus: "repeat" },
    { title: "It's all a sum", text: "Without LayerNorm the final vector is exactly the embedding plus every head's and every MLP's write, so each part's push on the predicted word can be read off.", target: "stage", tab: "forward", step: "sum" },
    { title: "Generate with a KV cache", text: "Let the model write. Each new token computes only its own row of keys and values; the cached rows are reused. The panel checks the result against a full recomputation.", target: "generate", tab: "forward", step: "probs", focus: "last" },
    { title: "Hand-crafted vs trained vs untrained", text: "Switch models. The hand-crafted one has a named job for every subspace; the trained one found its own solution; the untrained one shows what training changed. The slider replays training.", target: "models", tab: "forward" },
    { title: "What every number means", text: "Open this panel any time: for the hand-crafted model it explains every group of the 32 dimensions (who writes it, who reads it, and why it exists, e.g. dim 30 is a constant 1 that stands in for bias terms). For a trained model it explains why single dimensions have no fixed meaning.", target: "dims", tab: "forward", step: "embed", model: "handcrafted" },
    { title: "Circuits: read a head off its weights", text: "The QK circuit says where a head looks and the OV circuit what it writes. A copying head has a bright diagonal and eigenvalues on the positive real axis.", target: "headsel", tab: "circuits" },
    { title: "Break things on purpose", text: "Untick components to ablate them, or cut the wire from the previous-token head into the induction head's keys, and watch the predictions change.", target: "kwire", tab: "residual", focus: "repeat" },
    { title: "The evidence", text: "Measured results with confidence intervals, training curves and the preregistered hypotheses. All numbers are generated from the results files.", target: "curves", tab: "evidence" },
    { title: "Glossary", text: "Every term on this page (residual stream, QK/OV circuit, KV cache, ablation, nats, G and more) in plain words and precisely. Type to filter.", target: "glossary", tab: "glossary" },
  ];
  let i = $state(0);
  const card = $derived(CARDS[i]);

  function repeatFocus(): number {
    // a position inside the second copy of a repeated sentence (where induction matters)
    const t = app.tokens;
    for (let p = t.length - 2; p > 1; p--) {
      for (let q = 1; q < p - 1; q++) if (t[q] === t[p] && t[q - 1] === t[p - 1] && t[p] !== 1) return p;
    }
    return t.length - 2;
  }

  $effect(() => {
    if (!app.tourOpen) return;
    const c = CARDS[i]; // dependencies: only `i` and app.tourOpen
    untrack(() => applyCard(c));
  });
  function applyCard(c: Card) {
    if (c.preset !== undefined) app.loadPreset(c.preset);
    if (c.model && bundle.models.some((m) => m.id === c.model)) { app.modelId = c.model; app.ckpt = -1; }
    app.setTab(c.tab);
    if (c.step) app.step = Math.max(0, stepIdx(c.step));
    if (c.target === "dims") requestAnimationFrame(() => { const d = document.querySelector("details.dims") as HTMLDetailsElement | null; if (d) d.open = true; });
    if (c.focus === "last") app.focus = app.tokens.length - 1;
    else if (c.focus === "repeat") app.focus = repeatFocus();
    app.playing = false;
    requestAnimationFrame(() => {
      document.querySelectorAll(".tour-target").forEach((el) => el.classList.remove("tour-target"));
      const el = document.querySelector(`[data-tour="${c.target}"]`);
      if (el) { el.classList.add("tour-target"); el.scrollIntoView({ block: "center", behavior: "smooth" }); }
    });
  }
  function close() {
    app.tourOpen = false;
    document.querySelectorAll(".tour-target").forEach((el) => el.classList.remove("tour-target"));
  }
</script>

{#if app.tourOpen}
  <div class="tourcard" role="dialog" aria-label="Guided tour" aria-live="polite">
    <div class="count">{i + 1} / {CARDS.length}</div>
    <h3>{card.title}</h3>
    <p>{card.text}</p>
    <div class="btns">
      <button onclick={close}>Close</button>
      <button onclick={() => (i = Math.max(0, i - 1))} disabled={i === 0}>Back</button>
      {#if i < CARDS.length - 1}<button class="next" onclick={() => i++}>Next</button>{:else}<button class="next" onclick={close}>Done</button>{/if}
    </div>
  </div>
{/if}

<style>
  .tourcard { position: fixed; right: max(16px, 2vw); bottom: 16px; width: min(380px, calc(100vw - 32px)); z-index: 50; background: var(--surface); color: var(--ink);
    border: 2px solid var(--accent); border-radius: 14px; padding: 14px 16px; box-shadow: 0 12px 32px rgb(0 0 0 / 0.18); display: grid; gap: 8px; }
  .count { font-size: 12px; color: var(--ink-3); font-variant-numeric: tabular-nums; }
  h3 { margin: 0; font-size: 18px; }
  p { margin: 0; font-size: 15px; line-height: 1.45; }
  .btns { display: flex; gap: 6px; justify-content: flex-end; }
  button { min-height: 40px; padding: 0 12px; border-radius: 8px; border: 1px solid var(--rule); background: var(--surface); color: var(--ink); font: inherit; cursor: pointer; }
  button:disabled { opacity: 0.4; }
  .next { background: var(--accent); color: #fff; border-color: var(--accent); font-weight: 650; }
</style>
