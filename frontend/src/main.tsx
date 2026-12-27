import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { App } from "./App";
import { initialTheme } from "./lib/theme";
import "./styles.css";

document.documentElement.dataset["theme"] = initialTheme(); // before the first paint

const root = document.getElementById("root");
if (root) {
  createRoot(root).render(
    <StrictMode>
      <App />
    </StrictMode>,
  );
}
