<!--
  The residual stream drawn as a metro line: one thick trunk from the embedding (bottom) to the
  unembedding (top). Each head and MLP is a station on its own coloured branch that peels off the trunk
  (read) and rejoins it at a "+" (write by addition), echoing the architecture diagram of
  Elhage et al. 2021. A dashed line from L0H0 to L1H0 marks K-composition in the hand-crafted model (the trained
  models do not show it: H4 falsified), and the K-wire whenever it is cut. A travelling dot shows where
  the current step is. Click a station to jump to its first step.
-->
<script lang="ts">
  import { Tween, prefersReducedMotion } from "svelte/motion";
  import { cubicInOut } from "svelte/easing";
  import { app } from "../lib/state.svelte";
  import { STEPS } from "../lib/steps";
  import { compVar } from "../lib/colors";

  const W = 210, Hh = 600, X = 104; // viewBox size and trunk x
  // y positions (top = 0) of each station, bottom to top
  const Y: Record<string, number> = { tokens: 572, embed: 520, L0attn: 430, MLP0: 340, L1attn: 230, MLP1: 140, unembed: 48 };
  const plusY = (st: string) => Y[st] - 40; // where a block's writes rejoin the trunk

  const dotY = new Tween(Y[STEPS[0].station], { duration: 500, easing: cubicInOut });
  $effect(() => {
    const target = Y[app.stepInfo.station] ?? Y.tokens;
    dotY.set(target, { duration: prefersReducedMotion.current ? 0 : 500 });
  });

  function go(station: string) {
    const i = STEPS.findIndex((s) => s.station === station);
    if (i >= 0) { app.step = i; app.setTab("forward"); }
  }
  const active = $derived(app.stepInfo.station);
  const off = (n: string) => app.ablate.includes(n);
  const nL = $derived(app.model.arch.n_layers);
  const hasMlp = $derived(!app.model.arch.attn_only);
</script>

<svg viewBox="0 0 {W} {Hh}" class="metro" role="group" aria-label="Residual stream map: click a station to jump to it" data-tour="metro">
  <!-- trunk: the residual stream -->
  <line x1={X} y1={Y.tokens - 6} x2={X} y2={Y.unembed + 18} class="trunk" />
  <text x={X + 10} y={(Y.embed + Y.L0attn) / 2 + 30} class="trunklab" transform="rotate(-90 {X + 10} {(Y.embed + Y.L0attn) / 2 + 30})">residual stream</text>

  {#each Array.from({ length: nL }, (_, l) => l) as l (l)}
    {@const st = `L${l}attn`}
    <!-- two heads branch left and rejoin at the + node -->
    {#each [0, 1] as h (h)}
      {@const name = `L${l}H${h}`}
      {@const hx = h === 0 ? 34 : 68}
      <path d="M {X} {Y[st] + 22} C {hx} {Y[st] + 22}, {hx} {Y[st] + 10}, {hx} {Y[st]} L {hx} {Y[st] - 14} C {hx} {plusY(st) + 4}, {X - 10} {plusY(st)}, {X} {plusY(st)}"
        class="branch" class:off={off(name)} style:stroke={compVar(name)} />
      <g class="stn" class:on={active === st} role="button" tabindex="0" onclick={() => go(st)} onkeydown={(e) => e.key === "Enter" && go(st)}>
        <circle cx={hx} cy={Y[st] - 6} r="11" style:fill={compVar(name)} class:off={off(name)} />
        <text x={hx} y={Y[st] - 2} class="hlab">H{h}</text>
      </g>
    {/each}
    <circle cx={X} cy={plusY(st)} r="8" class="plus" /><text x={X} y={plusY(st) + 4} class="plustxt">+</text>
    <text x={X + 16} y={Y[st] - 2} class="lab" class:onlab={active === st}>layer {l} attention</text>
    {#if hasMlp}
      {@const ms = `MLP${l}`}
      <path d="M {X} {Y[ms] + 24} C {X + 40} {Y[ms] + 24}, {X + 40} {Y[ms] + 12}, {X + 40} {Y[ms]} L {X + 40} {Y[ms] - 10} C {X + 40} {plusY(ms) + 4}, {X + 10} {plusY(ms)}, {X} {plusY(ms)}"
        class="branch" class:off={off(ms)} style:stroke={compVar(ms)} />
      <g class="stn" class:on={active === ms} role="button" tabindex="0" onclick={() => go(ms)} onkeydown={(e) => e.key === "Enter" && go(ms)}>
        <rect x={X + 26} y={Y[ms] - 16} width="28" height="20" rx="5" style:fill={compVar(ms)} class:off={off(ms)} />
        <text x={X + 40} y={Y[ms] - 2} class="hlab">MLP</text>
      </g>
      <circle cx={X} cy={plusY(ms)} r="8" class="plus" /><text x={X} y={plusY(ms) + 4} class="plustxt">+</text>
      <text x={X + 62} y={Y[ms] - 2} class="lab" class:onlab={active === ms}>MLP {l}</text>
    {/if}
  {/each}
  <!-- K-composition: layer-1 head 0 keys read what layer-0 head 0 wrote (hand-crafted model; any model with the wire cut) -->
  {#if nL >= 2 && (app.modelId === "handcrafted" || app.kwire !== null)}
    <path d="M 34 {Y.L0attn - 18} C 4 {Y.L0attn - 90}, 4 {Y.L1attn + 60}, 34 {Y.L1attn + 6}" class="kcomp" class:cut={app.kwire !== null} />
    <text x="6" y={(Y.L0attn + Y.L1attn) / 2 + 30} class="klab" transform="rotate(-90 12 {(Y.L0attn + Y.L1attn) / 2 + 30})">{app.modelId === "handcrafted" ? "K-composition" : "K-wire (cut)"}</text>
  {/if}

  <g class="stn" class:on={active === "embed"} role="button" tabindex="0" onclick={() => go("embed")} onkeydown={(e) => e.key === "Enter" && go("embed")}>
    <rect x={X - 22} y={Y.embed - 12} width="44" height="22" rx="6" class="box" />
    <text x={X} y={Y.embed + 3} class="boxtxt">W_E+pos</text>
  </g>
  <g class="stn" class:on={active === "unembed"} role="button" tabindex="0" onclick={() => go("unembed")} onkeydown={(e) => e.key === "Enter" && go("unembed")}>
    <rect x={X - 26} y={Y.unembed - 12} width="52" height="24" rx="6" class="box" />
    <text x={X} y={Y.unembed + 4} class="boxtxt">W_U → p</text>
  </g>
  <g class="stn" class:on={active === "tokens"} role="button" tabindex="0" onclick={() => go("tokens")} onkeydown={(e) => e.key === "Enter" && go("tokens")}>
    <text x={X} y={Y.tokens + 18} class="boxtxt">tokens</text>
  </g>
  <!-- travelling dot: where the current step is -->
  <circle cx={X} cy={dotY.current} r="7" class="dot" />
</svg>

<style>
  .metro { width: 100%; max-width: 230px; height: auto; display: block; color: var(--ink); }
  .trunk { stroke: var(--ink); stroke-width: 8; stroke-linecap: round; }
  .trunklab { font-size: 11px; fill: var(--ink-3); }
  .branch { fill: none; stroke-width: 5; stroke-linecap: round; }
  .branch.off, circle.off, rect.off { opacity: 0.25; }
  .stn { cursor: pointer; }
  .stn:focus-visible { outline: 2px solid var(--accent); }
  .stn.on circle, .stn.on rect { stroke: var(--ink); stroke-width: 3; }
  .hlab { font-size: 10px; font-weight: 700; fill: #fff; text-anchor: middle; pointer-events: none; }
  .lab { font-size: 12px; fill: var(--ink-2); cursor: pointer; }
  .lab.onlab { fill: var(--ink); font-weight: 700; }
  .plus { fill: var(--surface); stroke: var(--ink); stroke-width: 2; }
  .plustxt { font-size: 13px; font-weight: 800; text-anchor: middle; fill: var(--ink); pointer-events: none; }
  .box { fill: var(--surface); stroke: var(--ink); stroke-width: 2; }
  .boxtxt { font-size: 10px; font-weight: 700; text-anchor: middle; fill: var(--ink); }
  .kcomp { fill: none; stroke: var(--ink-2); stroke-width: 1.5; stroke-dasharray: 4 4; }
  .kcomp.cut { stroke: var(--neg); stroke-dasharray: 2 6; }
  .klab { font-size: 10px; fill: var(--ink-3); }
  .dot { fill: var(--accent); stroke: var(--surface); stroke-width: 3; }
</style>
