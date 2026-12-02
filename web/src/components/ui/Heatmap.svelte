<!--
  Matrix heatmap drawn on a canvas at real pixel size, with a hover tooltip.
  Global context: used for attention scores and patterns (T x T), embedding matrices, and the 26 x 26
  full QK / OV circuits. Masked (future) cells are drawn as a flat gray. Cell size adapts to the
  container width (ResizeObserver), so it never widens a narrow screen.
-->
<script lang="ts">
  import type { Mat } from "../../lib/model/tensor";
  import { divColor, seqColor } from "../../lib/colors";
  import { theme } from "../../lib/theme.svelte";

  let {
    m,
    max = undefined,
    seq = false,
    rowLabels = [],
    colLabels = [],
    maxCell = 22,
    minCell = 6,
    highlightRow = -1,
    highlightCol = -1,
    title = "",
    rowTitle = "",
    colTitle = "",
  }: {
    m: Mat;
    max?: number;
    seq?: boolean;
    rowLabels?: string[];
    colLabels?: string[];
    maxCell?: number;
    minCell?: number;
    highlightRow?: number;
    highlightCol?: number;
    title?: string;
    rowTitle?: string;
    colTitle?: string;
  } = $props();

  let wrap: HTMLElement | undefined = $state();
  let canvas: HTMLCanvasElement | undefined = $state();
  let width = $state(400);
  let hover = $state<{ r: number; c: number; x: number; y: number } | null>(null);

  const labW = $derived(rowLabels.length ? Math.min(64, 7 * Math.max(...rowLabels.map((s) => s.length)) + 8) : 0);
  const labH = $derived(colLabels.length ? Math.min(64, 7 * Math.max(...colLabels.map((s) => s.length)) + 8) : 0);
  const cell = $derived(Math.max(minCell, Math.min(maxCell, Math.floor((width - labW) / Math.max(1, m.cols)))));
  const scaleMax = $derived.by(() => {
    if (max !== undefined) return max;
    let mx = 1e-9;
    for (const v of m.data) if (Number.isFinite(v)) mx = Math.max(mx, Math.abs(v));
    return mx;
  });

  $effect(() => {
    if (!wrap) return;
    const el = wrap;
    const ro = new ResizeObserver(() => (width = el.clientWidth));
    ro.observe(el);
    return () => ro.disconnect();
  });

  $effect(() => {
    // Redraw whenever the matrix, scale, size, highlight or theme changes.
    if (!canvas) return;
    const dpr = window.devicePixelRatio || 1;
    const W = labW + m.cols * cell, H = labH + m.rows * cell;
    canvas.width = W * dpr; canvas.height = H * dpr;
    canvas.style.width = `${W}px`; canvas.style.height = `${H}px`;
    const ctx = canvas.getContext("2d")!;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, W, H);
    const ink = getComputedStyle(canvas).color;
    ctx.font = `${Math.min(12, Math.max(9, cell - 4))}px system-ui, sans-serif`;
    ctx.fillStyle = ink;
    ctx.textBaseline = "middle";
    rowLabels.forEach((s, r) => { ctx.textAlign = "right"; ctx.fillText(s, labW - 4, labH + r * cell + cell / 2); });
    colLabels.forEach((s, c) => {
      ctx.save(); ctx.translate(labW + c * cell + cell / 2, labH - 4); ctx.rotate(-Math.PI / 2);
      ctx.textAlign = "left"; ctx.fillText(s, 0, 0); ctx.restore();
    });
    for (let r = 0; r < m.rows; r++)
      for (let c = 0; c < m.cols; c++) {
        const v = m.data[r * m.cols + c];
        ctx.fillStyle = seq ? (Number.isFinite(v) ? seqColor(v, theme.dark) : divColor(NaN, 1, theme.dark)) : divColor(v, scaleMax, theme.dark);
        ctx.fillRect(labW + c * cell, labH + r * cell, cell - (cell > 8 ? 1 : 0), cell - (cell > 8 ? 1 : 0));
      }
    ctx.strokeStyle = ink; ctx.lineWidth = 1.5;
    if (highlightRow >= 0) ctx.strokeRect(labW + 0.5, labH + highlightRow * cell + 0.5, m.cols * cell - 1, cell - 1);
    if (highlightCol >= 0) ctx.strokeRect(labW + highlightCol * cell + 0.5, labH + 0.5, cell - 1, m.rows * cell - 1);
  });

  function onMove(e: PointerEvent) {
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    const c = Math.floor((e.clientX - rect.left - labW) / cell), r = Math.floor((e.clientY - rect.top - labH) / cell);
    hover = r >= 0 && c >= 0 && r < m.rows && c < m.cols ? { r, c, x: e.clientX - rect.left, y: e.clientY - rect.top } : null;
  }
</script>

<figure class="hm" bind:this={wrap}>
  {#if title}<figcaption>{title}</figcaption>{/if}
  <div class="cv">
    <canvas bind:this={canvas} onpointermove={onMove} onpointerleave={() => (hover = null)}></canvas>
    {#if hover}
      {@const v = m.data[hover.r * m.cols + hover.c]}
      <div class="tip" style:left="{Math.min(hover.x + 12, width - 150)}px" style:top="{hover.y + 12}px">
        <div>{rowTitle || "row"} <b>{rowLabels[hover.r] ?? hover.r}</b></div>
        <div>{colTitle || "col"} <b>{colLabels[hover.c] ?? hover.c}</b></div>
        <div class="v">{Number.isFinite(v) ? v.toFixed(4) : "masked (future)"}</div>
      </div>
    {/if}
  </div>
</figure>

<style>
  .hm { margin: 0; min-width: 0; color: var(--ink-2); }
  figcaption { font-size: 13px; font-weight: 650; color: var(--ink); margin-bottom: 4px; }
  .cv { position: relative; overflow-x: auto; }
  canvas { display: block; touch-action: none; }
  .tip { position: absolute; pointer-events: none; background: var(--surface); border: 1px solid var(--rule); border-radius: 6px;
    padding: 6px 8px; font-size: 12px; box-shadow: 0 4px 14px rgb(0 0 0 / 0.12); white-space: nowrap; z-index: 5; color: var(--ink); }
  .v { font-variant-numeric: tabular-nums; font-weight: 650; margin-top: 2px; }
</style>
