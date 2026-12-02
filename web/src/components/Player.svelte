<!--
  Playback controls for the forward-pass steps: back, play/pause, next, scrubber and speed.
  Keyboard: Space = play/pause, Left/Right = previous/next step, N = generate the next token.
-->
<script lang="ts">
  import { app } from "../lib/state.svelte";
  import { STEPS } from "../lib/steps";

  const last = STEPS.length - 1;
  $effect(() => {
    if (!app.playing) return;
    const id = setInterval(() => {
      if (app.step >= last) { app.playing = false; return; }
      app.step += 1;
    }, 2600 / app.speed);
    return () => clearInterval(id);
  });

  function onKey(e: KeyboardEvent) {
    const t = e.target as HTMLElement;
    if (t && (t.tagName === "INPUT" || t.tagName === "SELECT" || t.tagName === "TEXTAREA")) return;
    if (app.tab !== "forward") return;
    if (e.key === " ") { e.preventDefault(); app.playing = !app.playing; }
    else if (e.key === "ArrowRight") app.step = Math.min(last, app.step + 1);
    else if (e.key === "ArrowLeft") app.step = Math.max(0, app.step - 1);
    else if (e.key === "n" || e.key === "N") app.generate();
  }
</script>

<svelte:window onkeydown={onKey} />

<div class="player" data-tour="player">
  <button onclick={() => (app.step = 0)} aria-label="First step" title="First step">⏮</button>
  <button onclick={() => (app.step = Math.max(0, app.step - 1))} aria-label="Previous step" title="Previous step (←)">◀</button>
  <button class="play" onclick={() => { if (app.step >= last) app.step = 0; app.playing = !app.playing; }} aria-label={app.playing ? "Pause" : "Play"} title="Play / pause (Space)">
    {app.playing ? "❚❚" : "▶"}
  </button>
  <button onclick={() => (app.step = Math.min(last, app.step + 1))} aria-label="Next step" title="Next step (→)">▶▶</button>
  <label class="scrub">
    <span class="vh">Step</span>
    <input type="range" min="0" max={last} bind:value={app.step} aria-label="Step" />
  </label>
  <label class="spd">speed
    <select bind:value={app.speed} aria-label="Playback speed">
      <option value={0.5}>0.5×</option><option value={1}>1×</option><option value={2}>2×</option>
    </select>
  </label>
</div>

<style>
  .player { display: flex; align-items: center; gap: 6px; flex-wrap: wrap; }
  button { min-width: 44px; min-height: 40px; border-radius: 8px; border: 1px solid var(--rule); background: var(--surface); color: var(--ink); font-size: 15px; cursor: pointer; }
  button:hover { background: var(--hover); }
  button:focus-visible, input:focus-visible, select:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
  .play { background: var(--ink); color: var(--bg); border-color: var(--ink); }
  .scrub { flex: 1 1 160px; display: flex; }
  .scrub input { width: 100%; accent-color: var(--accent); }
  .spd { font-size: 13px; color: var(--ink-2); display: flex; gap: 6px; align-items: center; }
  select { font-size: 14px; padding: 6px; border-radius: 6px; border: 1px solid var(--rule); background: var(--surface); color: var(--ink); }
  .vh { position: absolute; width: 1px; height: 1px; overflow: hidden; clip: rect(0 0 0 0); }
</style>
