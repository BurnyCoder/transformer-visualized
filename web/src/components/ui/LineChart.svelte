<!--
  Line chart for training curves: log-scaled x (training step), linear y, one axis only, direct labels at
  line ends, a crosshair tooltip on hover. Drawn at real pixel size (ResizeObserver), 2px lines.
  Global context: used in the Evidence tab for loss / G / head scores over training (the phase change).
-->
<script lang="ts">
  import { scaleLinear, scaleLog } from "d3-scale";
  interface Series { name: string; color: string; points: [number, number][] }
  let { series, yLabel = "", yDomain = undefined, height = 240, refLines = [] }:
    { series: Series[]; yLabel?: string; yDomain?: [number, number]; height?: number; refLines?: { y: number; label: string }[] } = $props();

  let box: HTMLDivElement;
  let W = $state(560);
  let hoverX = $state<number | null>(null);
  $effect(() => {
    const ro = new ResizeObserver(() => (W = box.clientWidth));
    ro.observe(box);
    return () => ro.disconnect();
  });
  const m = { l: 44, r: 92, t: 10, b: 30 };
  const allX = $derived(series.flatMap((s) => s.points.map((p) => p[0])).filter((x) => x > 0));
  const allY = $derived(series.flatMap((s) => s.points.map((p) => p[1])).filter((y) => Number.isFinite(y)));
  const x = $derived(scaleLog().domain([Math.max(1, Math.min(...allX)), Math.max(2, ...allX)]).range([m.l, W - m.r]));
  const y = $derived(scaleLinear().domain(yDomain ?? [Math.min(0, ...allY), Math.max(...allY, ...refLines.map((r) => r.y))]).nice().range([height - m.b, m.t]));
  const path = (pts: [number, number][]) => pts.filter((p) => p[0] > 0 && Number.isFinite(p[1])).map((p, i) => `${i ? "L" : "M"}${x(p[0]).toFixed(1)},${y(p[1]).toFixed(1)}`).join("");
  function nearest(pts: [number, number][], sx: number) {
    let best = pts[0];
    for (const p of pts) if (p[0] > 0 && Math.abs(x(p[0]) - sx) < Math.abs(x(best[0]) - sx)) best = p;
    return best;
  }
  const ticks = $derived(x.ticks(4).filter((t) => [1, 10, 100, 1000, 10000, 100000].includes(t) || false));
</script>

<div class="lc" bind:this={box}>
  <svg width={W} {height} role="img" aria-label="{yLabel} over training steps"
    onpointermove={(e) => { const r = (e.currentTarget as SVGElement).getBoundingClientRect(); hoverX = e.clientX - r.left; }}
    onpointerleave={() => (hoverX = null)}>
    {#each y.ticks(4) as t (t)}
      <line x1={m.l} x2={W - m.r} y1={y(t)} y2={y(t)} class="grid" />
      <text x={m.l - 6} y={y(t) + 4} class="tick" text-anchor="end">{t}</text>
    {/each}
    {#each ticks as t (t)}<text x={x(t)} y={height - 10} class="tick" text-anchor="middle">{t >= 1000 ? `${t / 1000}k` : t}</text>{/each}
    <text x={W - m.r} y={height - 10} class="tick" text-anchor="end">step</text>
    {#each refLines as r (r.label)}
      <line x1={m.l} x2={W - m.r} y1={y(r.y)} y2={y(r.y)} class="ref" />
      <text x={W - m.r + 4} y={y(r.y) + 4} class="reflab">{r.label}</text>
    {/each}
    {#each series as s (s.name)}
      <path d={path(s.points)} stroke={s.color} stroke-width="2" fill="none" stroke-linejoin="round" />
      {#if s.points.length}
        {@const lp = s.points[s.points.length - 1]}
        <text x={x(lp[0]) + 6} y={y(lp[1]) + 4} class="dl">{s.name}</text>
      {/if}
    {/each}
    {#if hoverX !== null && hoverX > m.l && hoverX < W - m.r}
      <line x1={hoverX} x2={hoverX} y1={m.t} y2={height - m.b} class="cross" />
      {#each series as s (s.name)}
        {@const p = nearest(s.points, hoverX)}
        {#if p}<circle cx={x(p[0])} cy={y(p[1])} r="4" fill={s.color} class="hp" />{/if}
      {/each}
    {/if}
  </svg>
  {#if hoverX !== null && series[0]?.points.length}
    {@const p0 = nearest(series[0].points, hoverX)}
    <div class="tip" style:left="{Math.min(hoverX + 10, W - 170)}px">
      <div>step <b>{p0[0]}</b></div>
      {#each series as s (s.name)}{@const p = nearest(s.points, hoverX)}<div><span class="sw" style:background={s.color}></span>{s.name}: <b>{p[1].toFixed(3)}</b></div>{/each}
    </div>
  {/if}
  <div class="legend">{#each series as s (s.name)}<span><span class="sw" style:background={s.color}></span>{s.name}</span>{/each}</div>
</div>

<style>
  .lc { position: relative; min-width: 0; }
  svg { display: block; color: var(--ink); }
  .grid { stroke: var(--rule); }
  .tick { font-size: 11px; fill: var(--ink-3); font-variant-numeric: tabular-nums; }
  .dl { font-size: 12px; fill: var(--ink-2); paint-order: stroke; stroke: var(--surface); stroke-width: 4px; }
  .ref { stroke: var(--ink-3); stroke-dasharray: 4 3; }
  .reflab { font-size: 11px; fill: var(--ink-3); }
  .cross { stroke: var(--ink-3); }
  .hp { stroke: var(--surface); stroke-width: 2; }
  .tip { position: absolute; top: 4px; background: var(--surface); border: 1px solid var(--rule); border-radius: 6px; padding: 6px 8px; font-size: 12px; pointer-events: none; box-shadow: 0 4px 12px rgb(0 0 0 / 0.1); }
  .legend { display: flex; gap: 12px; flex-wrap: wrap; font-size: 12px; color: var(--ink-2); margin-top: 4px; }
  .sw { display: inline-block; width: 10px; height: 3px; margin-right: 4px; vertical-align: middle; border-radius: 2px; }
</style>
