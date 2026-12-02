// Tracks whether the page is rendered dark, so canvas heatmaps can pick theme-correct colours.
// Global context: CSS handles most theming via light-dark(); canvas drawing needs an explicit flag.
// The viewer's theme is data-theme="dark"|"light" on <html>, or nothing (then prefers-color-scheme).

function computeDark(): boolean {
  if (typeof document === "undefined") return false;
  const t = document.documentElement.getAttribute("data-theme");
  if (t === "dark") return true;
  if (t === "light") return false;
  return typeof matchMedia !== "undefined" && matchMedia("(prefers-color-scheme: dark)").matches;
}

class Theme {
  dark = $state(computeDark());
  constructor() {
    if (typeof window === "undefined") return;
    matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => (this.dark = computeDark()));
    new MutationObserver(() => (this.dark = computeDark())).observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
  }
}

export const theme = new Theme();
