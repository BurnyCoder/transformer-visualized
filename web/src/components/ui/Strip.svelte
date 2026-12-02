<!--
  A vector drawn as a row of coloured cells (blue = negative, red = positive), with tweened values.
  Global context: the basic visual unit of the whole app. Residual vectors (32), queries/keys/values (8)
  and MLP activations (64) are all Strips. Hover a cell for its exact value and dimension. Optional
  bands mark the hand-crafted model's named subspaces.
-->
<script lang="ts">
  import { Tween, prefersReducedMotion } from "svelte/motion";
  import { untrack } from "svelte";
  import { cubicOut } from "svelte/easing";
  import { divColor, inkOn } from "../../lib/colors";
  import { theme } from "../../lib/theme.svelte";

  interface Band { name: string; dims: number[]; short?: string }
  let {
    values,
    max = undefined,
    label = "",
    sub = "",
    cell = 16,
    numbers = false,
    bands = [],
    color = "",
    dimOffset = 0,
    dim = false,
    wrap = 0,
    unit = "dim",
  }: {
    values: number[];
    max?: number;
    label?: string;
    sub?: string;
    cell?: number;
    numbers?: boolean;
    bands?: Band[];
    color?: string;
    dimOffset?: number;
    dim?: boolean;
    wrap?: number; // cells per row (0 = single row)
    unit?: string; // what one cell is: "dim" (residual dimension), "neuron", ...
  } = $props();

  const tw = new Tween<number[]>([], { duration: 450, easing: cubicOut });
  $effect(() => {
    const target = values.slice(); // the only dependency: re-run when the vector changes
    untrack(() => {
      // reading tw.current here must not subscribe the effect (it changes every animation frame)
      if (tw.current.length !== target.length || prefersReducedMotion.current) tw.set(target, { duration: 0 });
      else tw.target = target;
    });
  });
  const scaleMax = $derived(max ?? Math.max(1e-9, ...values.map((v) => Math.abs(v))));
  const shown = $derived(tw.current.length === values.length ? tw.current : values);
  const cols = $derived(wrap > 0 ? wrap : values.length);
  const bandOf = (i: number) => bands.find((b) => b.dims.includes(i));
  const fmt = (v: number) => (Math.abs(v) >= 10 ? v.toFixed(0) : Math.abs(v) >= 1 ? v.toFixed(1) : v.toFixed(2).replace(/^(-?)0\./, "$1."));
</script>

<div class="strip" class:dim>
  {#if label}
    <div class="lab">
      {#if color}<span class="sw" style:background={color}></span>{/if}
      <span class="name">{label}</span>{#if sub}<span class="sub">{sub}</span>{/if}
    </div>
  {/if}
  <div class="cells" style:grid-template-columns="repeat({cols}, {cell}px)" role="img" aria-label="{label} vector of {values.length} numbers">
    {#each shown as v, i (i)}
      {@const fill = divColor(v, scaleMax, theme.dark)}
      {@const b = bandOf(i)}
      <div
        class="cell"
        class:bandstart={b && b.dims[0] === i}
        style:width="{cell}px"
        style:height="{numbers ? Math.max(cell, 22) : cell}px"
        style:background={fill}
        style:color={inkOn(fill)}
        title="{unit} {i + dimOffset}{b ? ` — ${b.name}${b.short ? `: ${b.short}` : ''}` : ''} = {values[i]?.toFixed(4)}"
      >
        {#if numbers}<span class="num">{fmt(v)}</span>{/if}
      </div>
    {/each}
  </div>
</div>

<style>
  .strip { display: flex; flex-direction: column; gap: 3px; min-width: 0; }
  .strip.dim { opacity: 0.35; }
  .lab { display: flex; align-items: baseline; gap: 6px; font-size: 13px; color: var(--ink-2); }
  .name { font-weight: 650; color: var(--ink); }
  .sub { color: var(--ink-3); font-variant-numeric: tabular-nums; }
  .sw { width: 10px; height: 10px; border-radius: 3px; display: inline-block; align-self: center; }
  .cells { display: grid; gap: 1px; overflow-x: auto; max-width: 100%; }
  .cell { display: flex; align-items: center; justify-content: center; border-radius: 2px; }
  .cell.bandstart { box-shadow: -2px 0 0 0 var(--ink-3); }
  .num { font-size: 10px; font-variant-numeric: tabular-nums; letter-spacing: -0.02em; pointer-events: none; }
</style>
