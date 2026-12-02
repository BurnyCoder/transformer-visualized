<!--
  Glossary tab: every term the page uses, in plain words and precisely, with a link to the primary source where there
  is one. Global context: entries come from src/tfviz/glossary.py (exported to web/src/data/glossary.json), the same
  source as docs/glossary.md, so the page, README and paper use one set of definitions.
-->
<script lang="ts">
  import glossary from "../data/glossary.json";
  interface Entry { term: string; group: string; plain: string; precise: string; link?: string }
  const entries = glossary as Entry[];
  let q = $state("");
  const shown = $derived(
    entries.filter((e) => !q || (e.term + " " + e.plain + " " + e.precise).toLowerCase().includes(q.toLowerCase())),
  );
  const groups = $derived([...new Set(shown.map((e) => e.group))]);
</script>

<div class="tab">
  <section class="panel" data-tour="glossary">
    <h3>Glossary</h3>
    <p class="note">Every term used on this page, first in plain words, then precisely. Type to filter.</p>
    <label class="search"><span class="vh">Filter terms</span>
      <input type="search" bind:value={q} placeholder="e.g. residual, KV cache, composition, nats" aria-label="Filter glossary terms" />
    </label>
    {#if !shown.length}<p class="note">No term matches "{q}".</p>{/if}
    {#each groups as gname (gname)}
      <h4>{gname}</h4>
      <dl>
        {#each shown.filter((e) => e.group === gname) as e (e.term)}
          <div class="entry">
            <dt>{e.term}</dt>
            <dd>
              <p class="plain">{e.plain}</p>
              <p class="precise">{e.precise}{#if e.link} <a href={e.link} target="_blank" rel="noopener">source ↗</a>{/if}</p>
            </dd>
          </div>
        {/each}
      </dl>
    {/each}
  </section>
</div>

<style>
  .tab { display: grid; gap: 14px; min-width: 0; }
  .panel { border: 1px solid var(--rule); border-radius: 12px; padding: 14px 16px; background: var(--surface); display: grid; gap: 8px; min-width: 0; }
  h3 { margin: 0; font-size: 18px; }
  h4 { margin: 12px 0 0; font-size: 13px; color: var(--ink-3); font-weight: 700; }
  .note { margin: 0; font-size: 14px; color: var(--ink-2); }
  .search input { width: min(100%, 460px); font-size: 16px; padding: 8px 10px; border-radius: 8px; border: 1px solid var(--rule); background: var(--bg); color: var(--ink); }
  .search input:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
  dl { margin: 0; display: grid; gap: 0; }
  .entry { display: grid; grid-template-columns: minmax(150px, 230px) minmax(0, 1fr); gap: 14px; padding: 10px 0; border-top: 1px solid var(--rule); }
  dt { font-weight: 700; font-size: 15px; }
  dd { margin: 0; }
  .plain { margin: 0; font-size: 15px; max-width: 75ch; }
  .precise { margin: 4px 0 0; font-size: 13px; color: var(--ink-2); max-width: 80ch; }
  .vh { position: absolute; width: 1px; height: 1px; overflow: hidden; clip: rect(0 0 0 0); }
  @media (max-width: 600px) { .entry { grid-template-columns: minmax(0, 1fr); gap: 2px; } }
</style>
