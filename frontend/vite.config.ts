import tailwind from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { defineConfig } from "vitest/config";

const server = process.env["STREAMLENS_URL"] ?? "http://localhost:7860";

export default defineConfig({
  base: "./", // the server may be mounted below another application
  plugins: [react(), tailwind()],
  build: {
    outDir: "../src/streamlens/server/static",
    emptyOutDir: true,
    assetsInlineLimit: 0, // the content security policy forbids data: scripts
    target: "es2022",
  },
  server: { proxy: { "/api": server, "/ws": { target: server, ws: true } } },
  test: {
    environment: "jsdom",
    include: ["test/**/*.test.{ts,tsx}"],
    globals: true,
    setupFiles: "test/setup.ts",
  },
});
