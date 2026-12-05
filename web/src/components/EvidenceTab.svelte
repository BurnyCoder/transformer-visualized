<!--
  Evidence tab: the measured results behind the visualization, read from the bundle (generated from
  results/ by src/tfviz/export_web.py; nothing here is typed by hand).
  - Reference predictors on validation data (bigram, Bayes-optimal, 1-token induction).
  - Each UI model's test-set numbers with 95% bootstrap CIs.
  - Training curves of the trained model (loss, gain fraction G, head scores) over steps.
  - Preregistered hypotheses and aggregate tables across seeds, once the analysis has run.
-->
<script lang="ts">
  import { bundle } from "../lib/state.svelte";
  import { compVar } from "../lib/colors";
  import LineChart from "./ui/LineChart.svelte";

  const ov = bundle.oracle_val;
  const masks = ["E", "F", "S1", "A"] as const;
  const maskDesc: Record<string, string> = {
    E: "copying pays (π ≥ 0.9)",
    F: "copying would be wrong (π ≤ 0.1)",
    S1: "first sentence (grammar only)",
    A: "all positions",
  };
  const trained = bundle.models.find((m) => m.id.startsWith("main"));
  const curve: any[] = (trained as any)?.train_curve ?? [];
  const pts = (k: string, i?: number) => curve.map((r) => [r.step, i === undefined ? r[k] : r[k]?.[i]] as [number, number]).filter((p) => p[1] !== undefined && p[1] !== null);
  const ev = bundle.evidence;
  // fx: fixed decimals without a negative zero ("-0.000" would suggest a sign the data do not have)
  const fx = (v: number, d = 3) => (Math.abs(v) < 0.5 * 10 ** -d ? 0 : v).toFixed(d);
  const ci = (s: any) => (s ? `${fx(s.mean)} [${fx(s.ci95[0])}, ${fx(s.ci95[1])}]` : "—");
</script>

<div class="tab">
  <section class="panel">
    <h3>How well can anyone predict this data? (validation set, exact reference predictors)</h3>
    <div class="scroll">
      <table>
        <thead><tr><th>predictor</th>{#each masks as k (k)}<th>loss on {k}<br /><small>{maskDesc[k]}</small></th>{/each}</tr></thead>
        <tbody>
          {#each [["bigram", "grammar only (bigram oracle)"], ["ih", "grammar + 1-word copying (IH oracle)"], ["bayes", "ideal reader (Bayes-optimal)"]] as [k, label] (k)}
            <tr><td>{label}</td>{#each masks as mk (mk)}<td class="num">{ov.losses[k][mk].mean.toFixed(3)}</td>{/each}</tr>
          {/each}
        </tbody>
      </table>
    </div>
    <p class="note">Loss is the average of −ln p(actual next word), in nats (natural log), per prediction (lower is better; 0 = always certain and right; uniform guessing = {ov.uniform_nll.toFixed(3)}). The gain fraction
      <b>G = (L<sub>E</sub>[bigram] − L<sub>E</sub>[model]) / (L<sub>E</sub>[bigram] − L<sub>E</sub>[Bayes])</b> measures how much of the possible gain from copying a model realises;
      the 1-word-copying oracle reaches G = {ov.G_ih.mean.toFixed(3)}.</p>
  </section>

  <section class="panel">
    <h3>The models in this page (test set)</h3>
    <div class="scroll">
      <table>
        <thead><tr><th>model</th><th>G (95% CI)</th>{#each masks as k (k)}<th>loss {k}</th>{/each}<th>prev-token score</th><th>induction score</th></tr></thead>
        <tbody>
          {#each bundle.models as m (m.id)}
            {@const e = m.eval_test}
            <tr>
              <td>{m.label}</td>
              <td class="num">{e ? ci(e.G) : "pending"}</td>
              {#each masks as mk (mk)}<td class="num">{e ? e.losses[mk].mean.toFixed(3) : "—"}</td>{/each}
              <td class="num">{e ? Math.max(...e.scores.prev_token[0]).toFixed(2) : "—"}</td>
              <td class="num">{e ? Math.max(...e.scores.induction_gram[e.scores.induction_gram.length - 1]).toFixed(2) : "—"}</td>
            </tr>
          {/each}
        </tbody>
      </table>
    </div>
    <p class="note">Head scores are the best head's: attention to the previous position (layer 0) and attention to "the word after an earlier copy of me" at copy positions (last layer).</p>
  </section>

  {#if curve.length}
    <section class="panel" data-tour="curves">
      <h3>Training the trained model: grammar first, then copying</h3>
      <div class="charts">
        <div>
          <h4>Validation loss (nats)</h4>
          <LineChart series={[
            { name: "all positions", color: compVar("embed"), points: pts("loss_A") },
            { name: "copy positions (E)", color: compVar("L1H0"), points: pts("loss_E") },
          ]} refLines={[{ y: ov.losses.bayes.E.mean, label: "Bayes on E" }]} yLabel="loss" />
        </div>
        <div>
          <h4>Gain fraction G and head scores</h4>
          <LineChart series={[
            { name: "G", color: compVar("embed"), points: pts("G") },
            { name: "prev-token L0H0", color: compVar("L0H0"), points: pts("prev_L0", 0) },
            { name: "prev-token L0H1", color: compVar("L0H1"), points: pts("prev_L0", 1) },
            { name: "induction L1H0", color: compVar("L1H0"), points: pts("isgram_L1", 0) },
            { name: "induction L1H1", color: compVar("L1H1"), points: pts("isgram_L1", 1) },
          ]} yDomain={[0, 1]} refLines={[{ y: ov.G_ih.mean, label: "1-word copying" }]} yLabel="score" />
        </div>
      </div>
      <p class="note">Measured on 1,000 validation sequences during training (seed 0, the preregistered UI model). Use the training-step slider at the top to load these checkpoints into every view.</p>
    </section>
  {/if}

  {#if ev?.induction_control}
    <section class="panel" data-tour="control">
      <h3>Control: when does the textbook induction circuit form?</h3>
      <p class="note">Preregistered addendum, written before these runs. The same architecture, and an attention-only + shortformer architecture like the best-known induction-head models, trained on repeated random words with no grammar (a training task built from the standard evaluation probe for induction heads), next to the grammar models. All are measured on the same held-out random-word sequences. <b>Textbook circuit</b> = a previous-token head (score ≥ 0.4), an induction head (≥ 0.4 of its attention on "the word after an earlier copy"), and removing that previous-token head from the induction head's keys cuts its induction attention by ≥ 50%. <b>Distributed</b> (exploratory) = the same, but with previous-token attention summed over heads and all of layer 0 cut.</p>
      <div class="scroll">
        <table>
          <thead><tr><th>training data</th><th>architecture</th><th>textbook circuit (seeds)</th><th>distributed (seeds)</th><th>prev-token score</th><th>induction attention</th><th>single-head key-cut drop</th><th>decision</th></tr></thead>
          <tbody>
            {#each ev.induction_control as r (r.family)}
              <tr><td>{r.data}</td><td>{r.arch}</td><td class="num">{r.textbook} / {r.n}</td><td class="num">{r.distributed} / {r.n}</td>
                <td class="num">{r.prev.toFixed(2)}</td><td class="num">{r.induction.toFixed(2)}</td>
                <td class="num">{r.single_cut_drop === null || Number.isNaN(r.single_cut_drop) ? "—" : r.single_cut_drop.toFixed(2)}</td>
                <td class="st {r.status ?? ''}">{r.hypothesis ? `${r.hypothesis}: ${r.status}` : "descriptive"}</td></tr>
            {/each}
          </tbody>
        </table>
      </div>
      <p class="note">Mean over seeds. Grammar-trained models see random words out of distribution here.</p>
    </section>
  {/if}

  {#if ev}
    <section class="panel">
      <h3>Preregistered hypotheses</h3>
      <p class="note">Each hypothesis and its threshold were written down before any model was trained (git tag prereg-v1). For per-seed hypotheses (H1, H3, H4, H5, H7, A1, A2), "supported" means at least 4 of 5 seeds pass, "falsified" at most 2, "inconclusive" 3. H2, H6a and H6b compare seed means with their thresholds. Falsified hypotheses are reported, not hidden. Caveat from the independent audit (reports/reviews/review-3.md): on this grammar IS_gram cannot tell an induction head from a head that attends to earlier words of the class that comes next, so H1's induction criterion is weaker than intended.</p>
      <div class="scroll">
        <table>
          <thead><tr><th>id</th><th>hypothesis</th><th>result</th><th>evidence</th></tr></thead>
          <tbody>
            {#each ev.hypotheses ?? [] as h (h.id)}
              <tr><td>{h.id}</td><td>{h.name}</td><td class="st {h.status}">{h.status}</td><td>{h.summary}</td></tr>
            {/each}
          </tbody>
        </table>
      </div>
    </section>
    {#if ev.groups}
      <section class="panel">
        <h3>All runs: mean over seeds (95% t-interval), test set</h3>
        <div class="scroll">
          <table>
            <thead><tr><th>group</th><th>runs</th><th>G</th><th>loss E</th><th>loss A</th><th>max induction score</th></tr></thead>
            <tbody>
              {#each ev.groups as gr (gr.name)}
                <tr><td>{gr.name}</td><td class="num">{gr.n}</td><td class="num">{ci(gr.G)}</td><td class="num">{ci(gr.loss_E)}</td><td class="num">{ci(gr.loss_A)}</td><td class="num">{ci(gr.isgram)}</td></tr>
              {/each}
            </tbody>
          </table>
        </div>
      </section>
    {/if}
  {:else}
    <section class="panel"><h3>Preregistered hypotheses</h3><p class="note">The confirmatory runs and their analysis have not been added to this page yet. The protocol is in reports/preregistration.md of the repository.</p></section>
  {/if}
</div>

<style>
  .tab { display: grid; gap: 14px; min-width: 0; }
  .panel { border: 1px solid var(--rule); border-radius: 12px; padding: 14px; background: var(--surface); display: grid; gap: 10px; min-width: 0; }
  h3 { margin: 0; font-size: 16px; }
  h4 { margin: 0 0 4px; font-size: 14px; }
  .note { margin: 0; font-size: 13px; color: var(--ink-2); max-width: 90ch; }
  .scroll { overflow-x: auto; }
  table { border-collapse: collapse; font-size: 13px; width: 100%; }
  th, td { padding: 6px 8px; border-bottom: 1px solid var(--rule); text-align: left; vertical-align: top; }
  th { color: var(--ink-2); font-weight: 650; }
  th small { font-weight: 400; color: var(--ink-3); }
  .num { text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }
  .charts { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 360px), 1fr)); gap: 16px; }
  .st { font-weight: 700; }
  .st.supported { color: var(--good); }
  .st.falsified { color: var(--neg); }
  .st.inconclusive { color: var(--ink-2); }
</style>
