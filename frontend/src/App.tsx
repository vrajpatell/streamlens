import { Component, useEffect, useRef } from "react";
import type { ReactNode } from "react";
import { Button, ErrorNote, Status } from "./components/ui";
import type { ServerInfo } from "./generated/api";
import { ApiError, api } from "./lib/api";
import { useKeys, useLoad } from "./lib/hooks";
import { link, navigate, useRoute } from "./lib/router";
import { useTheme } from "./lib/theme";
import { Compare } from "./pages/Compare";
import { Console } from "./pages/Console";
import { Performance } from "./pages/Performance";
import { Playground } from "./pages/Playground";
import { Replay } from "./pages/Replay";
import { SessionDetail } from "./pages/SessionDetail";
import { Sessions } from "./pages/Sessions";

const PAGES = [
  { path: "playground", name: "Playground" },
  { path: "sessions", name: "Sessions" },
  { path: "replay", name: "Replay" },
  { path: "compare", name: "Compare" },
  { path: "performance", name: "Performance" },
  { path: "console", name: "Console" },
];

const SHORTCUTS: [string, string][] = [
  ["1 – 6", "Open a page"],
  ["← / →", "Previous or next frame"],
  ["Shift + ← / →", "Move ten frames"],
  ["n / p", "Next or previous divergent frame"],
  ["Space", "Play or stop the replay"],
  ["t", "Switch between light and dark"],
  ["?", "Show this list"],
];

export function App() {
  const route = useRoute();
  const [theme, toggleTheme] = useTheme();
  const help = useRef<HTMLDialogElement>(null);
  const info = useLoad("info", api.info, 15_000);
  const page = PAGES.find((p) => p.path === route.path[0]) ?? PAGES[0];
  const title = page?.name ?? "";

  useEffect(() => {
    document.title = `${title} – StreamLens`;
  }, [title]);
  useKeys((event) => {
    const target = PAGES[Number(event.key) - 1];
    if (target) navigate(link(target.path));
    else if (event.key === "t") toggleTheme();
    else if (event.key === "?") help.current?.showModal();
  });

  return (
    <div className="flex min-h-dvh flex-col lg:flex-row">
      <a
        href="#main"
        onClick={(e) => {
          e.preventDefault(); // the hash belongs to the router
          document.getElementById("main")?.focus();
        }}
        className="sr-only z-20 rounded bg-accent px-3 py-2 text-on-accent focus:not-sr-only focus:absolute focus:top-2 focus:left-2"
      >
        Skip to content
      </a>
      <header className="shrink-0 border-line bg-panel max-lg:border-b lg:w-44 lg:border-r">
        <div className="flex flex-col lg:sticky lg:top-0 lg:h-dvh">
          <div className="flex items-center justify-between gap-2 px-3 py-2 lg:py-3">
            <a
              href={link("playground")}
              className="flex items-center gap-2 text-base font-semibold"
            >
              <img src="./icon.svg" alt="" className="size-6" />
              StreamLens
            </a>
            <div className="lg:hidden">
              <ThemeButton theme={theme} onToggle={toggleTheme} />
            </div>
          </div>
          <nav aria-label="Pages" className="overflow-x-auto lg:flex-1 lg:overflow-visible">
            <ul className="flex lg:flex-col lg:py-1">
              {PAGES.map((item, index) => {
                const active = item === page;
                return (
                  <li key={item.path} className="shrink-0">
                    <a
                      href={link(item.path)}
                      aria-current={active ? "page" : undefined}
                      className={`flex h-9 items-center justify-between gap-2 px-3 max-lg:border-b-2 lg:border-l-2 ${
                        active
                          ? "border-accent bg-raised font-semibold"
                          : "border-transparent text-soft hover:bg-raised hover:text-ink"
                      }`}
                    >
                      {item.name}
                      <kbd aria-hidden="true" className="num text-xs text-faint max-lg:hidden">
                        {index + 1}
                      </kbd>
                    </a>
                  </li>
                );
              })}
            </ul>
          </nav>
          <div className="flex flex-col items-start gap-2 border-t border-line p-3 text-xs max-lg:hidden">
            <Connection info={info.data} error={info.error} />
            <ThemeButton theme={theme} onToggle={toggleTheme} />
            <Button kind="quiet" className="-ml-3" onClick={() => help.current?.showModal()}>
              Shortcuts
            </Button>
          </div>
        </div>
      </header>
      <main id="main" tabIndex={-1} className="min-w-0 flex-1 outline-none">
        {info.data?.demo_mode && (
          <p className="border-b border-line bg-raised px-4 py-1.5 text-soft">
            <strong className="text-ink">Demo mode.</strong> Inputs are generated shapes and the
            models are small rule-based functions. All measurements are real.
          </p>
        )}
        {info.data?.read_only && (
          <p className="border-b border-line bg-raised px-4 py-1.5 text-soft">
            This server is read-only: recording, replay, import, and deletion are off.
          </p>
        )}
        <Boundary key={route.path.join("/")}>
          {info.data ? (
            <Content route={route.path} info={info.data} />
          ) : info.error ? (
            <div className="p-4">
              <ErrorNote error={explain(info.error)} onRetry={info.reload} />
            </div>
          ) : (
            <p className="p-4 text-soft">Connecting…</p>
          )}
        </Boundary>
      </main>
      <dialog
        ref={help}
        aria-label="Keyboard shortcuts"
        className="m-auto w-80 rounded border border-line-strong bg-panel p-4 text-ink backdrop:bg-black/50"
      >
        <h2 className="mb-3 text-base font-semibold">Keyboard shortcuts</h2>
        <dl className="mb-4 grid grid-cols-[auto_1fr] gap-x-4 gap-y-1.5">
          {SHORTCUTS.map(([keys, action]) => (
            <div key={keys} className="contents">
              <dt className="num text-soft">{keys}</dt>
              <dd>{action}</dd>
            </div>
          ))}
        </dl>
        <form method="dialog">
          <Button type="submit">Close</Button>
        </form>
      </dialog>
    </div>
  );
}

function Content({ route, info }: { route: string[]; info: ServerInfo }) {
  switch (route[0]) {
    case "sessions":
      return route[1] ? <SessionDetail id={route[1]} info={info} /> : <Sessions info={info} />;
    case "replay":
      return <Replay info={info} />;
    case "compare":
      return <Compare info={info} />;
    case "performance":
      return <Performance />;
    case "console":
      return <Console info={info} />;
    default:
      return <Playground info={info} />;
  }
}

const explain = (error: Error): Error =>
  error instanceof ApiError && error.status === 401
    ? new Error("This server needs an access token. Open the link printed when it started.")
    : error;

function Connection({ info, error }: { info?: ServerInfo; error?: Error }) {
  if (error) return <Status tone="bad">Server unreachable</Status>;
  if (!info) return <Status tone="neutral">Connecting</Status>;
  return (
    <div>
      <Status tone="good">Connected</Status>
      <div className="break-words text-faint">
        {info.name}
        <br />
        <span className="num">v{info.version}</span>
      </div>
    </div>
  );
}

function ThemeButton({ theme, onToggle }: { theme: string; onToggle: () => void }) {
  return <Button onClick={onToggle}>{theme === "dark" ? "Light theme" : "Dark theme"}</Button>;
}

/** Keeps the navigation usable when a page fails to render. */
class Boundary extends Component<{ children: ReactNode }, { error?: Error }> {
  override state: { error?: Error } = {};

  static getDerivedStateFromError(error: Error): { error: Error } {
    return { error };
  }

  override render(): ReactNode {
    if (!this.state.error) return this.props.children;
    return (
      <div className="p-4">
        <ErrorNote
          error={new Error(`This page failed: ${this.state.error.message}`)}
          onRetry={() => this.setState({ error: undefined })}
        />
      </div>
    );
  }
}
