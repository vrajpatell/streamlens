import AxeBuilder from "@axe-core/playwright";
import { expect, test } from "./test";

const PAGES = ["Playground", "Sessions", "Replay", "Compare", "Performance", "Console"];

for (const name of PAGES) {
  for (const colorScheme of ["dark", "light"] as const) {
    test(`${name} fits and is accessible (${colorScheme})`, async ({ page }) => {
      await page.emulateMedia({ colorScheme });
      await page.goto(`/#/${name.toLowerCase()}`);
      await expect(page.getByRole("heading", { level: 1, name })).toBeVisible();
      if (name === "Replay") await expect(page.getByText("Baseline output")).toBeVisible();
      if (name === "Sessions") await expect(page.getByRole("row").nth(1)).toBeVisible();
      const overflow = await page.evaluate(
        () => document.documentElement.scrollWidth - document.documentElement.clientWidth,
      );
      expect(overflow).toBeLessThanOrEqual(0);
      const { violations } = await new AxeBuilder({ page }).analyze();
      expect(violations.map((v) => `${v.id}: ${v.nodes[0]?.html ?? ""}`)).toEqual([]);
    });
  }
}
