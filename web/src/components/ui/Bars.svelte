<!--
  Horizontal bars for a few labelled values (probabilities, logits, logit contributions).
  Global context: bars are HTML rows with % widths (no SVG needed); signed values grow left/right from a
  centre line. Text stays in ink colours; colour only marks identity or sign.
-->
<script lang="ts">
  interface Item { label: string; value: number; color?: string; mark?: string; strong?: boolean }
  let { items, signed = false, max = undefined, fmt = (v: number) => v.toFixed(3), unit = "" }:
    { items: Item[]; signed?: boolean; max?: number; fmt?: (v: number) => string; unit?: string } = $props();
  const scale = $derived(max ?? Math.max(1e-9, ...items.map((i) => Math.abs(i.value))));
</script>

<div class="bars">
  {#each items as it (it.label)}
    {@const w = Math.min(100, (Math.abs(it.value) / scale) * 100)}
    <div class="row" class:strong={it.strong}>
      <span class="lab">{it.label}{#if it.mark}<span class="mark">{it.mark}</span>{/if}</span>
      <span class="track" class:signed>
        {#if signed}
          <span class="half neg">{#if it.value < 0}<span class="fill" style:width="{w}%" style:background={it.color ?? "var(--neg)"}></span>{/if}</span>
          <span class="half pos">{#if it.value >= 0}<span class="fill" style:width="{w}%" style:background={it.color ?? "var(--pos)"}></span>{/if}</span>
        {:else}
          <span class="fill" style:width="{w}%" style:background={it.color ?? "var(--accent)"}></span>
        {/if}
      </span>
      <span class="val">{fmt(it.value)}{unit}</span>
    </div>
  {/each}
</div>

<style>
  .bars { display: grid; gap: 4px; min-width: 0; }
  .row { display: grid; grid-template-columns: minmax(64px, max-content) minmax(0, 1fr) 4.5em; align-items: center; gap: 8px; font-size: 13px; }
  .row.strong .lab { font-weight: 700; color: var(--ink); }
  .lab { color: var(--ink-2); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .mark { margin-left: 4px; font-size: 11px; color: var(--ink-3); }
  .track { height: 12px; background: var(--track); border-radius: 3px; position: relative; display: flex; }
  .track.signed { background: transparent; }
  .half { flex: 1; display: flex; background: var(--track); }
  .half.neg { justify-content: flex-end; border-radius: 3px 0 0 3px; border-right: 1px solid var(--ink-3); }
  .half.pos { border-radius: 0 3px 3px 0; }
  .fill { height: 100%; border-radius: 3px; transition: width 0.35s ease; }
  .val { text-align: right; font-variant-numeric: tabular-nums; color: var(--ink); white-space: nowrap; }
  @media (prefers-reduced-motion: reduce) { .fill { transition: none; } }
</style>
