<!--
  Sentence editor and generation controls.
  Global context: the sentence drives every view. Type words (from the 26-token vocabulary), pick a
  preset, append a suggested word (words the grammar allows next are listed first), or let the model
  write the next token itself (greedy or sampled with a temperature). Generation uses the KV cache.
-->
<script lang="ts">
  import { app, bundle, VOCAB, N_CTX, CLASS_OF } from "../lib/state.svelte";
  import { CLASS_TINT } from "../lib/colors";

  let text = $state("");
  let error = $state("");
  $effect(() => {
    text = app.tokens.slice(1).map((t) => VOCAB[t]).join(" ");
  });

  function applyText() {
    const words = text.trim().split(/\s+/).filter(Boolean);
    const bad = words.filter((w) => !VOCAB.includes(w) || w === "<bos>");
    if (bad.length) {
      error = `Unknown word${bad.length > 1 ? "s" : ""}: ${bad.join(", ")}`;
      return;
    }
    error = "";
    app.setTokens([0, ...words.map((w) => VOCAB.indexOf(w))]);
    app.focus = app.tokens.length - 1;
  }
  const last = $derived(app.tokens[app.tokens.length - 1]);
  const suggestions = $derived(
    VOCAB.map((w, i) => ({ w, i, p: bundle.grammar.bigram[last][i] }))
      .filter((x) => x.i !== 0)
      .sort((a, b) => b.p - a.p),
  );
  function append(i: number) {
    if (app.tokens.length >= N_CTX) return;
    app.setTokens([...app.tokens, i]);
    app.focus = app.tokens.length - 1;
  }
  function generateAll() {
    while (app.tokens.length < N_CTX) app.generate();
  }
  let presetIdx = $state(0);
</script>

<section class="composer" data-tour="composer">
  <div class="line">
    <label class="sel"
      >Example
      <select bind:value={presetIdx} onchange={() => app.loadPreset(presetIdx)} aria-label="Example sentence">
        {#each bundle.presets as p, i (p.id)}<option value={i}>{p.title}</option>{/each}
      </select>
    </label>
    <form
      class="edit"
      onsubmit={(e) => {
        e.preventDefault();
        applyText();
      }}
    >
      <label class="vh" for="sentence">Sentence</label>
      <input id="sentence" bind:value={text} spellcheck="false" autocomplete="off" />
      <button type="submit">Use sentence</button>
    </form>
  </div>
  {#if error}<p class="err" role="alert">{error}. Allowed: {VOCAB.slice(1).join(" ")}</p>{/if}
  <div class="line">
    <span class="hint" title="The model reads at most {N_CTX} tokens (its context length).">{app.tokens.length}/{N_CTX} tokens · append:</span>
    <div class="sugg">
      {#each suggestions.slice(0, 10) as s (s.i)}
        <button
          class="word"
          class:allowed={s.p > 0}
          style:--tint={CLASS_TINT[CLASS_OF(s.i)]}
          onclick={() => append(s.i)}
          disabled={app.tokens.length >= N_CTX}
          title="grammar probability after '{VOCAB[last]}': {s.p.toFixed(2)}">{s.w}</button
        >
      {/each}
      <button class="word" onclick={() => app.setTokens(app.tokens.slice(0, -1))} disabled={app.tokens.length <= 2} title="Remove the last word"
        >⌫</button
      >
    </div>
  </div>
  <div class="line gen" data-tour="generate">
    <button class="primary" onclick={() => app.generate()} disabled={app.tokens.length >= N_CTX} title="Model writes the next token (N)"
      >Generate next token</button
    >
    <button onclick={generateAll} disabled={app.tokens.length >= N_CTX}>Fill to {N_CTX}</button>
    <label class="temp"
      >temperature <b>{app.temperature === 0 ? "0 (greedy)" : app.temperature.toFixed(1)}</b>
      <input type="range" min="0" max="2" step="0.1" bind:value={app.temperature} aria-label="Sampling temperature" />
    </label>
  </div>
  <p class="help">Faded words are not allowed by the grammar after the last word (you can still add them). <b>Generate next token</b> lets the model write: at temperature 0 it always takes its most likely word (greedy); higher temperatures sample more randomly from its probabilities. The model reads at most {N_CTX} tokens.</p>
</section>

<style>
  .composer { display: grid; gap: 8px; min-width: 0; }
  .line { display: flex; gap: 10px; align-items: center; flex-wrap: wrap; min-width: 0; }
  .sel, .temp { font-size: 13px; color: var(--ink-2); display: flex; gap: 6px; align-items: center; }
  select, input#sentence { font-size: 16px; padding: 8px 10px; border-radius: 8px; border: 1px solid var(--rule); background: var(--surface); color: var(--ink); }
  select { max-width: 260px; }
  .edit { display: flex; gap: 6px; flex: 1 1 320px; min-width: 0; }
  input#sentence { flex: 1; min-width: 0; }
  button { min-height: 40px; padding: 0 12px; border-radius: 8px; border: 1px solid var(--rule); background: var(--surface); color: var(--ink); font: inherit; font-size: 14px; cursor: pointer; }
  button:hover:not(:disabled) { background: var(--hover); }
  button:disabled { opacity: 0.4; cursor: default; }
  button:focus-visible, input:focus-visible, select:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
  .primary { background: var(--accent); color: #fff; border-color: var(--accent); font-weight: 650; }
  .primary:hover:not(:disabled) { background: var(--accent); filter: brightness(1.08); }
  .hint { font-size: 13px; color: var(--ink-3); }
  .sugg { display: flex; flex-wrap: wrap; gap: 4px; }
  .word { min-height: 34px; padding: 0 9px; border-bottom: 3px solid var(--tint); opacity: 0.55; }
  .word.allowed { opacity: 1; }
  .temp input { width: 120px; accent-color: var(--accent); }
  .err { margin: 0; color: var(--neg); font-size: 13px; }
  .help { margin: 0; font-size: 13px; color: var(--ink-3); max-width: 100ch; }
  .vh { position: absolute; width: 1px; height: 1px; overflow: hidden; clip: rect(0 0 0 0); }
</style>
