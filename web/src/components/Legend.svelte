<!--
  Legend for the visual conventions used everywhere: value colours, attention colours, labels, masked cells and <bos>.
  Global context: shown above the stage so no visual detail is left unexplained.
-->
<script lang="ts">
  import { divColor, seqColor } from "../lib/colors";
  import { theme } from "../lib/theme.svelte";
  const steps = Array.from({ length: 11 }, (_, i) => (i - 5) / 5);
</script>

<details class="legend">
  <summary>How to read the pictures</summary>
  <div class="grid">
    <div class="item">
      <span class="ramp">{#each steps as v (v)}<span style:background={divColor(v, 1, theme.dark)}></span>{/each}</span>
      <span><b>Numbers:</b> blue = negative, gray ≈ 0, red = positive; stronger colour = larger magnitude. All strips in one view share a scale; hover any cell for its exact value.</span>
    </div>
    <div class="item">
      <span class="ramp">{#each [0, 0.1, 0.3, 0.6, 1] as p (p)}<span style:background={seqColor(p, theme.dark)}></span>{/each}</span>
      <span><b>Attention / probabilities:</b> from 0 (pale) to 1 (dark blue). Each row of an attention pattern sums to 1.</span>
    </div>
    <div class="item"><span class="sw masked"></span><span><b>Gray cells in score / pattern grids:</b> masked future positions. A position may only look at itself and earlier positions (causal mask).</span></div>
    <div class="item"><span class="tag">cat·3</span><span><b>Labels:</b> "cat·3" means the word "cat" at position 3. The outlined word chip is the position the stage follows; click another chip to switch.</span></div>
    <div class="item"><span class="tag">&lt;bos&gt;</span><span><b>&lt;bos&gt;</b> ("beginning of sequence") is always at position 0. It is never predicted, and it gives heads a default place to attend when they have nothing to look for (an <i>attention sink</i>).</span></div>
    <div class="item"><span class="tag">.25</span><span><b>Numbers in cells</b> are rounded to fit: ".25" means 0.25 and "-1.3" means −1.3. Hover for the exact value. The scale is relative: the strongest colour is the largest magnitude in that view.</span></div>
    <div class="item"><span class="tag">L1H0</span><span><b>Names:</b> L1H0 = layer 1, head 0; MLP0 = the MLP of layer 0. Each component keeps its colour in every view (metro map, strips, bars).</span></div>
  </div>
</details>

<style>
  .legend { border: 1px solid var(--rule); border-radius: 12px; padding: 8px 14px; background: var(--surface); }
  summary { cursor: pointer; font-weight: 700; font-size: 14px; min-height: 30px; display: list-item; }
  summary:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
  .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 320px), 1fr)); gap: 8px 18px; margin-top: 6px; }
  .item { display: grid; grid-template-columns: 92px minmax(0, 1fr); gap: 8px; align-items: start; font-size: 13px; color: var(--ink-2); }
  .ramp { display: flex; height: 14px; border-radius: 3px; overflow: hidden; margin-top: 2px; }
  .ramp span { flex: 1; }
  .sw.masked { width: 28px; height: 14px; border-radius: 3px; background: var(--rule); margin-top: 2px; }
  .tag { font-size: 12px; font-weight: 700; color: var(--ink); border: 1px solid var(--rule); border-radius: 6px; padding: 1px 6px; justify-self: start; }
</style>
