// End-to-end smoke test: use the page like a visitor and fail on any console error.
// Global context: covers the user-facing promises of the README: step through the whole forward pass,
// generate tokens (KV cache) up to the context limit, switch models and tabs, run the guided tour, and
// render without horizontal overflow on a phone-width screen. Screenshots go to tests/e2e/shots/.
import { test, expect, type Page } from "@playwright/test";

function watchErrors(page: Page): string[] {
  const errors: string[] = [];
  page.on("pageerror", (e) => errors.push(String(e)));
  page.on("console", (m) => { if (m.type() === "error") errors.push(m.text()); });
  return errors;
}

test("forward pass, generation, models, tabs and tour work without errors", async ({ page }, info) => {
  const errors = watchErrors(page);
  await page.goto("/");
  await expect(page.getByRole("heading", { name: "Transformer, visualized" })).toBeVisible();

  // Step through all 22 steps with the Next button.
  const next = page.getByRole("button", { name: "Next step" });
  for (let i = 0; i < 21; i++) await next.click();
  await expect(page.getByText("Step 22 of 22")).toBeVisible();
  await page.screenshot({ path: `tests/e2e/shots/${info.project.name}-sum.png`, fullPage: false });

  // Generate until the context is full (24 tokens); the KV panel reports the check vs full recompute.
  await page.getByRole("button", { name: /Fill to 24/ }).click();
  await expect(page.getByText("24/24 tokens")).toBeVisible();
  await expect(page.getByText(/reused/)).toBeVisible();

  // Every model renders.
  for (const radio of await page.getByRole("radiogroup", { name: "Model" }).getByRole("radio").all()) {
    await radio.click();
    await expect(radio).toHaveAttribute("aria-checked", "true");
  }

  // Every tab renders.
  for (const name of ["Residual stream", "Circuits (QK / OV)", "Evidence", "Glossary", "Forward pass"]) {
    await page.getByRole("tab", { name }).click();
    await expect(page.getByRole("tab", { name })).toHaveAttribute("aria-selected", "true");
    await page.screenshot({ path: `tests/e2e/shots/${info.project.name}-${name.split(" ")[0].toLowerCase()}.png` });
  }

  // The guided tour can be completed.
  await page.getByRole("button", { name: "Guided tour" }).click();
  const tour = page.getByRole("dialog", { name: "Guided tour" });
  while (await tour.getByRole("button", { name: "Next" }).isVisible()) await tour.getByRole("button", { name: "Next" }).click();
  await tour.getByRole("button", { name: "Done" }).click();
  await expect(tour).toBeHidden();

  // No horizontal page overflow at this width.
  const overflow = await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth);
  expect(overflow).toBeLessThanOrEqual(1);
  expect(errors).toEqual([]);
});
