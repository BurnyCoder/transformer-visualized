// Colour roles for the whole app.
//
// Global context: two colour jobs only (dataviz skill: assign colour by job).
// 1) Identity of a model component (embedding, each head, each MLP): a fixed categorical order that was
//    run through the palette validator (scripts/validate_palette.js of the dataviz skill) and passes the
//    colour-blind and normal-vision separation checks for adjacent pairs in light and dark mode. Order
//    follows the residual stream: L0H0, L0H1, MLP0, L1H0, L1H1, MLP1. Stations are always also labelled
//    with text, so identity is never colour-only (and some light-mode hues are below 3:1 contrast).
// 2) Value of a number: a diverging blue <-> red scale with a neutral gray midpoint (negative = blue,
//    positive = red), symmetric around zero; probabilities use a single-hue sequential blue ramp.

import { interpolateRgb } from "d3-interpolate";

export const COMPONENT_COLORS: Record<string, { light: string; dark: string }> = {
  embed: { light: "#52514e", dark: "#c3c2b7" },
  pos: { light: "#898781", dark: "#898781" },
  L0H0: { light: "#eb6834", dark: "#d95926" },
  L0H1: { light: "#6250d6", dark: "#9085e9" },
  MLP0: { light: "#008300", dark: "#0ca30c" },
  L1H0: { light: "#e87ba4", dark: "#d55181" },
  L1H1: { light: "#eda100", dark: "#c98500" },
  MLP1: { light: "#1baf7a", dark: "#199e70" },
};

/** CSS variable name holding a component's colour (defined in app.css for both themes). */
export function compVar(name: string): string {
  return `var(--c-${name.replace(/[^A-Za-z0-9]/g, "")})`;
}

// Diverging ramp end points (light theme); the midpoint is the neutral gray from the dataviz reference palette.
const NEG = "#1c5cab";
const POS = "#c53030";
const MID_LIGHT = "#f0efec";
const MID_DARK = "#383835";

/** Map a value to a diverging colour; `max` is the magnitude that saturates the scale. */
export function divColor(v: number, max: number, dark = false): string {
  if (!Number.isFinite(v)) return dark ? "#2c2c2a" : "#e1e0d9"; // masked / undefined cells
  const t = Math.max(-1, Math.min(1, max > 0 ? v / max : 0));
  const mid = dark ? MID_DARK : MID_LIGHT;
  const mag = Math.sqrt(Math.abs(t)); // sqrt gamma: small values stay visible without saturating big ones
  return t >= 0 ? interpolateRgb(mid, POS)(mag) : interpolateRgb(mid, NEG)(mag);
}

/** Sequential blue for probabilities / attention weights in [0, 1]. */
export function seqColor(p: number, dark = false): string {
  const lo = dark ? "#1a1a19" : "#fcfcfb";
  return interpolateRgb(lo, dark ? "#3987e5" : "#184f95")(Math.max(0, Math.min(1, Math.sqrt(p))));
}

/** Readable text colour on top of a filled cell. */
export function inkOn(fill: string): string {
  const m = fill.match(/\d+/g);
  if (!m) return "#0b0b0b";
  const [r, g, b] = m.slice(0, 3).map(Number);
  return 0.299 * r + 0.587 * g + 0.114 * b > 150 ? "#0b0b0b" : "#ffffff";
}

/** Word-class colours for token chips (subtle tints; the word itself is always written). */
export const CLASS_TINT: Record<string, string> = {
  BOS: "#898781",
  END: "#898781",
  DET_S: "#2a78d6",
  ADJ: "#e87ba4",
  ANIMAL: "#eb6834",
  VERB: "#008300",
  PREP: "#6250d6",
  DET_O: "#1baf7a",
  PLACE: "#eda100",
};
