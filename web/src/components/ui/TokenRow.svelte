<!--
  The sentence as a row of word chips, with optional attention arcs from the focused position.
  Global context: shared by the stage views. Click a chip to change the focused position (the position
  whose computation is followed). Arcs: thickness and opacity = attention weight from the focus query
  to each earlier key, one colour per head.
-->
<script lang="ts">
  import { app, VOCAB, CLASS_OF } from "../../lib/state.svelte";
  import { CLASS_TINT } from "../../lib/colors";

  interface ArcSet { weights: number[]; color: string; label: string }
  let { arcs = [], dimFrom = -1, showIds = false }: { arcs?: ArcSet[]; dimFrom?: number; showIds?: boolean } = $props();

  let chipEls: HTMLButtonElement[] = $state([]);
  let rowEl: HTMLDivElement;
  let centers = $state<number[]>([]);
  let width = $state(0);

  $effect(() => {
    void app.tokens.length;
    const measure = () => {
      if (!rowEl) return;
      const base = rowEl.getBoundingClientRect().left - rowEl.scrollLeft;
      centers = chipEls.slice(0, app.tokens.length).map((el) => (el ? el.getBoundingClientRect().left - base + el.offsetWidth / 2 : 0));
      width = rowEl.scrollWidth;
    };
    measure();
    const ro = new ResizeObserver(measure);
    ro.observe(rowEl);
    return () => ro.disconnect();
  });

  const arcH = 64;
  function path(x1: number, x2: number, k: number): string {
    const h = Math.min(arcH - 6, 14 + Math.abs(x2 - x1) * 0.35) - k * 3;
    return `M ${x1} ${arcH} C ${x1} ${arcH - h}, ${x2} ${arcH - h}, ${x2} ${arcH}`;
  }
</script>

<div class="wrap" bind:this={rowEl}>
  {#if arcs.length}
    <svg class="arcs" width={width} height={arcH} aria-hidden="true">
      {#each arcs as a, k (a.label)}
        {#each a.weights as w, j (j)}
          {#if w > 0.02 && centers[j] !== undefined && centers[app.focus] !== undefined}
            <path d={path(centers[app.focus] + (k - (arcs.length - 1) / 2) * 6, centers[j], k)} stroke={a.color}
              stroke-width={1 + 7 * w} stroke-opacity={0.25 + 0.75 * w} fill="none" stroke-linecap="round" />
          {/if}
        {/each}
      {/each}
    </svg>
  {/if}
  <div class="row">
    {#each app.tokens as t, i (i)}
      <button
        bind:this={chipEls[i]}
        class="chip"
        class:focus={i === app.focus}
        class:faded={dimFrom >= 0 && i > dimFrom}
        style:--tint={CLASS_TINT[CLASS_OF(t)]}
        onclick={() => (app.focus = i)}
        aria-pressed={i === app.focus}
        title="position {i}: '{VOCAB[t]}' (token id {t}); click to follow this position"
      >
        <span class="w">{VOCAB[t]}</span>
        <span class="i">{showIds ? `#${t}` : i}</span>
      </button>
    {/each}
  </div>
</div>

<style>
  .wrap { position: relative; overflow-x: auto; padding-bottom: 2px; min-width: 0; }
  .arcs { display: block; }
  .row { display: flex; gap: 4px; width: max-content; }
  .chip { display: flex; flex-direction: column; align-items: center; min-width: 36px; padding: 4px 6px 3px; border-radius: 8px;
    border: 1px solid var(--rule); border-bottom: 3px solid var(--tint); background: var(--surface); color: var(--ink); cursor: pointer; font: inherit; }
  .chip:hover { background: var(--hover); }
  .chip:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
  .chip.focus { border-color: var(--ink); box-shadow: 0 0 0 1px var(--ink) inset; }
  .chip.faded { opacity: 0.35; }
  .w { font-size: 14px; font-weight: 600; white-space: nowrap; }
  .i { font-size: 10px; color: var(--ink-3); font-variant-numeric: tabular-nums; }
</style>
