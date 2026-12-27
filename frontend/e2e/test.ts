import { test as base, expect } from "@playwright/test";

/** Every test also fails on uncaught exceptions, console errors, and policy violations. */
export const test = base.extend<{ allowed: string[] }>({
  allowed: [[], { option: true }],
  page: async ({ page, allowed }, provide) => {
    const problems: string[] = [];
    page.on("pageerror", (error) => problems.push(error.message));
    page.on("console", (message) => {
      const text = message.text();
      if (message.type() === "error" && !allowed.some((a) => text.includes(a))) problems.push(text);
    });
    await provide(page);
    expect(problems).toEqual([]);
  },
});
export { expect };
