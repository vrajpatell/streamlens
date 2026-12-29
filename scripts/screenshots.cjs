// Retake the documentation screenshots from a running demo:
//   streamlens demo --no-browser --port 7998
//   node scripts/screenshots.cjs http://127.0.0.1:7998
const { chromium } = require("playwright");

const base = process.argv[2] ?? "http://127.0.0.1:7860";
const directory = "docs/images";

async function main() {
  const browser = await chromium.launch();
  for (const colorScheme of ["dark", "light"]) {
    const page = await browser.newPage({
      viewport: { width: 1360, height: 850 },
      deviceScaleFactor: 2,
      colorScheme,
    });
    const shot = (name) => page.screenshot({ path: `${directory}/${name}-${colorScheme}.png` });
    await page.goto(`${base}/#/replay`);
    await page.getByRole("heading", { name: "Frame 120" }).waitFor();
    await page.getByRole("button", { name: "Test causes" }).click();
    await page.getByText("Test: supported").waitFor();
    await page.waitForTimeout(500);
    await shot("replay");
    if (colorScheme === "light") continue;
    await page.goto(`${base}/#/playground`);
    await page.getByRole("button", { name: "Start" }).click();
    await page.waitForTimeout(5000); // the scene changes its shape every two seconds
    await shot("playground");
    await page.goto(`${base}/#/compare`);
    await page.getByRole("button", { name: "Compare", exact: true }).click();
    await page.getByText("Download report").waitFor();
    await shot("compare");
    await page.goto(`${base}/#/performance`);
    await page.waitForTimeout(800);
    await shot("performance");
  }
  await browser.close();
}

main().catch((error) => {
  console.error(error);
  process.exit(1);
});
