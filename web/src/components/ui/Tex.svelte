<!--
  KaTeX math (https://katex.org/docs/api). Global context: every explanation card shows the exact
  equation of its step. throwOnError=false so a typo renders as red source instead of breaking the page.
-->
<script lang="ts">
  import katex from "katex";
  let { tex, display = false }: { tex: string; display?: boolean } = $props();
  const html = $derived(katex.renderToString(tex, { throwOnError: false, displayMode: display, output: "html" }));
</script>

<span class="tex" class:display>{@html html}</span>

<style>
  .tex.display { display: block; overflow-x: auto; overflow-y: hidden; padding: 4px 0; }
</style>
