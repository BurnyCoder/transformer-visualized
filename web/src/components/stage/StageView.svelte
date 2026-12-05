<!--
  The big animated stage of the Forward tab: renders the current step for the focused position.
  Global context: one switch over step kinds (tokens, embed, pos, qkv, scores, pattern, move, write,
  mlpPre, mlpRelu, mlpWrite, unembed, probs, sum). Every number shown comes from app.cache (the live
  forward pass of the selected model on the current sentence), so editing the sentence, switching model
  or ablating a head updates the stage immediately.
-->
<script lang="ts">
  import { app, VOCAB, bundle } from "../../lib/state.svelte";
  import { row, add, matmul, type Mat } from "../../lib/model/tensor";
  import { componentWrites } from "../../lib/model/forward";
  import { compVar } from "../../lib/colors";
  import Strip from "../ui/Strip.svelte";
  import Heatmap from "../ui/Heatmap.svelte";
  import TokenRow from "../ui/TokenRow.svelte";
  import Bars from "../ui/Bars.svelte";
  import meta from "../../data/handcrafted_meta.json";

  const c = $derived(app.cache);
  const s = $derived(app.stepInfo);
  const L = $derived(s.layer ?? 0);
  const f = $derived(Math.min(app.focus, c.tokens.length - 1));
  const H = $derived(app.model.arch.n_heads);
  const heads = $derived(Array.from({ length: H }, (_, h) => `L${L}H${h}`));
  const bands = $derived(app.modelId === "handcrafted" ? meta.subspaces : []);
  const labels = $derived(c.tokens.map((t, i) => `${VOCAB[t]}·${i}`));
  const roles = $derived(app.bundleModel.head_roles ?? {});
  const neuron = $derived(app.bundleModel.neuron_labels ?? {});

  // Residual stream entering the current block and the vectors needed by several views.
  const xIn = $derived(row(c.residPre[L] ?? c.residPre[0], f));
  const nextTok = $derived(f + 1 < c.tokens.length ? c.tokens[f + 1] : null);
  const logits = $derived(row(c.logits, f));
  const probs = $derived.by(() => {
    const mx = Math.max(...logits);
    const e = logits.map((v) => Math.exp(v - mx));
    const z = e.reduce((a, b) => a + b, 0);
    return e.map((v) => v / z);
  });
  const oracleP = $derived(app.oracle.probs[f]);
  const bigramP = $derived(bundle.grammar.bigram[c.tokens[f]]);
  const top = $derived(
    probs.map((p, w) => ({ p, w })).filter((x) => x.w !== 0).sort((a, b) => b.p - a.p).slice(0, 8),
  );
  const predicted = $derived(top[0]?.w ?? 1);

  /** Shared max so all residual strips in a view use one colour scale. */
  function sharedMax(vs: number[][]): number {
    let m = 1e-9;
    for (const v of vs) for (const x of v) m = Math.max(m, Math.abs(x));
    return m;
  }
  /** Rows 0..f of a matrix (positions up to the focus), as a smaller matrix for heatmaps. */
  function upto(m: Mat, n: number): Mat {
    return { rows: n, cols: m.cols, data: m.data.slice(0, n * m.cols) };
  }
  const writes = $derived(componentWrites(app.model, c));
  const dla = $derived(
    writes.map((w) => {
      const v = row(w.m, f);
      let s2 = 0;
      for (let d = 0; d < v.length; d++) s2 += v[d] * app.model.WU.data[d * app.model.WU.cols + predicted];
      return { label: w.name, value: s2, color: compVar(w.name) };
    }),
  );
  void add; void matmul;
</script>

<div class="stage" data-tour="stage">
  <p class="see">{s.see}</p>
  {#if s.kind === "tokens"}
    <p class="lead">The sentence, one token per position. Click a word to follow its position.</p>
    <TokenRow showIds />
    <div class="ids">
      {#each c.tokens as t, i (i)}<span>pos {i}: <b>{VOCAB[t]}</b> → id {t}</span>{/each}
    </div>
  {:else if s.kind === "embed"}
    <TokenRow />
    <div class="cols2">
      <Heatmap m={app.model.WE} rowLabels={VOCAB} maxCell={12} title="Embedding matrix W_E (26 tokens x 32 dims)" rowTitle="word" colTitle="dim" highlightRow={c.tokens[f]} />
      <div class="stack">
        <Strip values={row(c.embed, f)} label="W_E['{VOCAB[c.tokens[f]]}']" sub="row {c.tokens[f]} of W_E" numbers cell={22} wrap={16} {bands} color={compVar("embed")} />
        <p class="note">The highlighted row of W_E is copied out: that is the whole embedding step.</p>
      </div>
    </div>
  {:else if s.kind === "pos"}
    {@const e = row(c.embed, f)}
    {@const p = row(c.pos, f)}
    {@const x0 = app.model.arch.positional_embedding_type === "standard" ? e.map((v, i) => v + p[i]) : e}
    {@const mx = sharedMax([e, p, x0])}
    <TokenRow />
    <div class="stack">
      <Strip values={e} max={mx} label="word: W_E['{VOCAB[c.tokens[f]]}']" numbers cell={22} wrap={16} {bands} color={compVar("embed")} />
      <div class="op">+</div>
      <Strip values={p} max={mx} label="position: W_pos[{f}]" numbers cell={22} wrap={16} {bands} color={compVar("pos")} />
      <div class="op">=</div>
      <Strip values={x0} max={mx} label="x₀ at position {f}: start of the residual stream" numbers cell={22} wrap={16} {bands} />
    </div>
    <Heatmap m={c.residPre[0]} rowLabels={labels} maxCell={14} title="x₀ for every position (rows) — the residual stream before layer 0" rowTitle="position" colTitle="dim" highlightRow={f} />
  {:else if s.kind === "qkv"}
    <TokenRow />
    <Strip values={xIn} label="residual stream x at '{VOCAB[c.tokens[f]]}' (position {f}), entering layer {L}" numbers cell={20} wrap={16} {bands} />
    <div class="heads">
      {#each heads as hn, h (hn)}
        <div class="head" style:--hc={compVar(hn)}>
          <h4><span class="sw"></span>{hn}{#if roles[hn]}<span class="role">{roles[hn]}</span>{/if}</h4>
          <Strip values={row(c.q[L][h], f)} label="query q" sub="x W_Q" numbers cell={24} />
          <Strip values={row(c.k[L][h], f)} label="key k" sub="x W_K" numbers cell={24} />
          <Strip values={row(c.v[L][h], f)} label="value v" sub="x W_V" numbers cell={24} />
        </div>
      {/each}
    </div>
    {#if L === 1 && bands.length}
      <p class="note">K-composition: L1H0's keys read the "previous word" subspace (dims 10-15) that L0H0 wrote. Try the "cut the wire" switch in the Residual tab.</p>
    {/if}
  {:else if s.kind === "scores" || s.kind === "pattern"}
    {@const isP = s.kind === "pattern"}
    <TokenRow arcs={isP ? heads.map((hn, h) => ({ weights: row(c.pattern[L][h], f), color: compVar(hn), label: hn })) : []} />
    <div class="heads">
      {#each heads as hn, h (hn)}
        <div class="head" style:--hc={compVar(hn)}>
          <h4><span class="sw"></span>{hn}{#if roles[hn]}<span class="role">{roles[hn]}</span>{/if}</h4>
          <Heatmap m={isP ? c.pattern[L][h] : c.scores[L][h]} seq={isP} rowLabels={labels} colLabels={labels} maxCell={16}
            rowTitle="query" colTitle="key" highlightRow={f} />
          <Bars items={row(isP ? c.pattern[L][h] : c.scores[L][h], f).slice(0, f + 1).map((v, j) => ({ label: `${VOCAB[c.tokens[j]]}·${j}`, value: v, color: compVar(hn) }))
            .sort((a, b) => b.value - a.value).slice(0, 5)} signed={!isP} fmt={(v) => v.toFixed(isP ? 3 : 2)} />
        </div>
      {/each}
    </div>
  {:else if s.kind === "move"}
    <TokenRow arcs={heads.map((hn, h) => ({ weights: row(c.pattern[L][h], f), color: compVar(hn), label: hn }))} />
    <div class="heads">
      {#each heads as hn, h (hn)}
        {@const w = row(c.pattern[L][h], f)}
        {@const topJ = w.map((v, j) => ({ v, j })).sort((a, b) => b.v - a.v).slice(0, 3)}
        <div class="head" style:--hc={compVar(hn)}>
          <h4><span class="sw"></span>{hn}</h4>
          {#each topJ as t (t.j)}
            <Strip values={row(c.v[L][h], t.j).map((x) => x * t.v)} max={Math.max(...row(c.v[L][h], t.j).map(Math.abs), 1e-9)}
              label="{t.v.toFixed(2)} × v['{VOCAB[c.tokens[t.j]]}'·{t.j}]" cell={22} numbers />
          {/each}
          <div class="op">Σ =</div>
          <Strip values={row(c.z[L][h], f)} label="z (8 numbers)" numbers cell={22} />
          <div class="op">× W_O =</div>
          <Strip values={row(c.headOut[L][h], f)} label="{hn} writes (32 numbers)" cell={14} wrap={16} {bands} color={compVar(hn)} />
        </div>
      {/each}
    </div>
  {:else if s.kind === "write"}
    {@const outs = heads.map((_, h) => row(c.headOut[L][h], f))}
    {@const mid = row(c.residMid[L], f)}
    {@const mx = sharedMax([xIn, ...outs, mid])}
    <TokenRow />
    <div class="stack">
      <Strip values={xIn} max={mx} label="residual stream before layer {L} attention" numbers cell={20} wrap={16} {bands} />
      {#each heads as hn, h (hn)}
        <div class="op">+</div>
        <Strip values={outs[h]} max={mx} label="{hn} output" numbers cell={20} wrap={16} {bands} color={compVar(hn)} dim={app.ablate.includes(hn)} />
      {/each}
      <div class="op">=</div>
      <Strip values={mid} max={mx} label="residual stream after layer {L} attention" numbers cell={20} wrap={16} {bands} />
    </div>
  {:else if s.kind === "mlpPre" || s.kind === "mlpRelu" || s.kind === "mlpWrite"}
    <TokenRow />
    {#if !c.mlpPre[L]}
      <p class="lead">This model has no MLP blocks.</p>
    {:else}
      {@const pre = row(c.mlpPre[L]!, f)}
      {@const post = row(c.mlpPost[L]!, f)}
      {@const mid = row(c.residMid[L], f)}
      {@const out = row(c.mlpOut[L]!, f)}
      {@const active = post.map((v, n) => ({ v, n })).filter((x) => x.v > 1e-6).sort((a, b) => b.v - a.v)}
      {#if s.kind === "mlpPre"}
        <Strip values={mid} label="residual stream entering MLP {L}" numbers cell={20} wrap={16} {bands} />
        <div class="op">× W_in =</div>
        <Strip values={pre} label="64 neuron pre-activations" numbers cell={26} wrap={16} unit="neuron" />
      {:else if s.kind === "mlpRelu"}
        {@const mx = Math.max(...pre.map(Math.abs), 1e-9)}
        <Strip values={pre} max={mx} label="before ReLU" numbers cell={26} wrap={16} unit="neuron" />
        <div class="op">ReLU: negatives → 0</div>
        <Strip values={post} max={mx} label="after ReLU: {active.length} of 64 neurons active" numbers cell={26} wrap={16} unit="neuron" />
        <div class="active">
          {#each active.slice(0, 8) as a (a.n)}
            <span class="pill">neuron {a.n}: {a.v.toFixed(2)}{#if neuron[`L${L}N${a.n}`] && L === 0} — {neuron[`L${L}N${a.n}`]}{/if}</span>
          {/each}
        </div>
      {:else}
        {@const mx = sharedMax([mid, out])}
        <Strip values={mid} max={mx} label="residual stream before MLP {L}" numbers cell={20} wrap={16} {bands} />
        <div class="op">+</div>
        <Strip values={out} max={mx} label="MLP {L} writes (active neurons × W_out)" numbers cell={20} wrap={16} {bands} color={compVar(`MLP${L}`)} dim={app.ablate.includes(`MLP${L}`)} />
        <div class="op">=</div>
        <Strip values={row(c.residPost[L], f)} max={mx} label="residual stream after layer {L}" numbers cell={20} wrap={16} {bands} />
      {/if}
    {/if}
  {:else if s.kind === "unembed"}
    <TokenRow />
    <Strip values={row(c.residPost[c.residPost.length - 1], f)} label="final residual stream at '{VOCAB[c.tokens[f]]}'" numbers cell={20} wrap={16} {bands} />
    <div class="op">× W_U =</div>
    <Bars items={logits.map((v, w) => ({ label: VOCAB[w], value: v, strong: w === predicted })).filter((x) => x.label !== "<bos>").sort((a, b) => b.value - a.value).slice(0, 10)}
      signed fmt={(v) => v.toFixed(2)} />
    <p class="note">Logits for the 10 highest-scoring next words (of 25).</p>
  {:else if s.kind === "probs"}
    <TokenRow />
    <div class="cols3">
      <div><h4>model</h4><Bars items={top.map((x) => ({ label: VOCAB[x.w], value: x.p, strong: x.w === nextTok, mark: x.w === nextTok ? "actual" : "" }))} max={1} /></div>
      <div><h4>ideal reader (Bayes)</h4><Bars items={top.map((x) => ({ label: VOCAB[x.w], value: oracleP[x.w], color: "var(--ink-3)" }))} max={1} /></div>
      <div><h4>grammar only (bigram)</h4><Bars items={top.map((x) => ({ label: VOCAB[x.w], value: bigramP[x.w], color: "var(--ink-3)" }))} max={1} /></div>
    </div>
    <p class="note">
      Ideal reader's belief that this sentence is a copy: <b>{(app.oracle.pi[f] * 100).toFixed(0)}%</b>.
      {#if nextTok !== null}Actual next word '{VOCAB[nextTok]}': model loss −log p = <b>{(-Math.log(probs[nextTok])).toFixed(2)}</b> nats,
        ideal {(-Math.log(oracleP[nextTok])).toFixed(2)}, bigram {(-Math.log(bigramP[nextTok])).toFixed(2)}.{/if}
    </p>
  {:else if s.kind === "sum"}
    <TokenRow />
    <div class="cols2">
      <div class="stack">
        {#each writes as w (w.name)}
          <Strip values={row(w.m, f)} max={sharedMax(writes.map((x) => row(x.m, f)))} label={w.name} cell={12} color={compVar(w.name)} dim={app.ablate.includes(w.name)} />
        {/each}
        <div class="op">= final residual stream</div>
        <Strip values={row(c.residPost[c.residPost.length - 1], f)} label="sum" cell={12} />
      </div>
      <div>
        <h4>Contribution of each part to the logit of '{VOCAB[predicted]}'</h4>
        <Bars items={dla} signed fmt={(v) => v.toFixed(2)} />
        <p class="note">Bars sum to the logit {logits[predicted].toFixed(2)} (exact: no LayerNorm).</p>
      </div>
    </div>
  {/if}
</div>

<style>
  .stage { display: grid; gap: 14px; min-width: 0; align-content: start; }
  .lead { margin: 0; font-size: 16px; }
  .see { margin: 0; font-size: 14px; color: var(--ink-2); padding: 6px 10px; background: var(--hover); border-radius: 8px; max-width: 95ch; }
  .note { margin: 0; font-size: 13px; color: var(--ink-2); max-width: 70ch; }
  .ids { display: flex; flex-wrap: wrap; gap: 4px 12px; font-size: 13px; color: var(--ink-2); font-variant-numeric: tabular-nums; }
  .stack { display: grid; gap: 6px; min-width: 0; }
  .op { font-size: 15px; font-weight: 700; color: var(--ink-2); padding-left: 2px; }
  .cols2 { display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1fr); gap: 18px; align-items: start; }
  .cols3 { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 16px; }
  .heads { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 300px), 1fr)); gap: 16px; }
  .head { border: 1px solid var(--rule); border-top: 4px solid var(--hc); border-radius: 10px; padding: 10px; display: grid; gap: 8px; min-width: 0; background: var(--surface); }
  h4 { margin: 0; font-size: 14px; display: flex; align-items: center; gap: 6px; flex-wrap: wrap; }
  .sw { width: 10px; height: 10px; border-radius: 3px; background: var(--hc); }
  .role { font-weight: 400; font-size: 12px; color: var(--ink-2); }
  .active { display: flex; flex-wrap: wrap; gap: 6px; }
  .pill { font-size: 12px; border: 1px solid var(--rule); border-radius: 999px; padding: 2px 8px; background: var(--surface); }
  @media (max-width: 760px) { .cols2, .cols3 { grid-template-columns: minmax(0, 1fr); } }
</style>
