import type { ButtonHTMLAttributes, ReactNode } from "react";
import { useId } from "react";

const BUTTONS = {
  primary: "bg-accent text-on-accent hover:brightness-110 font-medium",
  plain: "border border-line-strong bg-panel text-ink hover:bg-raised",
  quiet: "text-soft hover:bg-raised hover:text-ink",
  danger: "border border-line-strong bg-panel text-bad hover:bg-raised",
};

export function Button({
  kind = "plain",
  className = "",
  ...props
}: ButtonHTMLAttributes<HTMLButtonElement> & { kind?: keyof typeof BUTTONS }) {
  return (
    <button
      type="button"
      {...props}
      className={`inline-flex h-8 items-center justify-center gap-1.5 rounded px-3 whitespace-nowrap disabled:opacity-50 ${BUTTONS[kind]} ${className}`}
    />
  );
}

export function Panel({
  title,
  actions,
  children,
  flush = false,
  className = "",
}: {
  title?: ReactNode;
  actions?: ReactNode;
  children: ReactNode;
  /** Let tables and media touch the edges. */
  flush?: boolean;
  className?: string;
}) {
  const heading = useId();
  return (
    <section
      aria-labelledby={title ? heading : undefined}
      className={`min-w-0 rounded border border-line bg-panel ${className}`}
    >
      {title && (
        <div className="flex min-h-10 flex-wrap items-center justify-between gap-2 border-b border-line px-3 py-1">
          <h2 id={heading} className="font-semibold">
            {title}
          </h2>
          {actions && <div className="flex flex-wrap items-center gap-2">{actions}</div>}
        </div>
      )}
      <div className={flush ? "" : "p-3"}>{children}</div>
    </section>
  );
}

export function Page({
  title,
  intro,
  actions,
  children,
}: {
  title: string;
  intro?: ReactNode;
  actions?: ReactNode;
  children: ReactNode;
}) {
  return (
    <div className="mx-auto flex max-w-[1600px] flex-col gap-3 p-3 sm:p-4">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div className="min-w-0">
          <h1 className="text-xl font-semibold break-words">{title}</h1>
          {intro && <p className="max-w-[75ch] text-soft">{intro}</p>}
        </div>
        {actions && <div className="flex flex-wrap gap-2">{actions}</div>}
      </div>
      {children}
    </div>
  );
}

export function Field({
  label,
  hint,
  children,
}: {
  label: string;
  hint?: ReactNode;
  children: (id: string) => ReactNode;
}) {
  const id = useId();
  return (
    <div className="flex min-w-0 flex-col gap-1">
      <label htmlFor={id} className="text-soft">
        {label}
      </label>
      {children(id)}
      {hint && <p className="text-xs text-faint">{hint}</p>}
    </div>
  );
}

export function Check({
  label,
  hint,
  checked,
  disabled,
  onChange,
}: {
  label: string;
  hint?: string;
  checked: boolean;
  disabled?: boolean;
  onChange: (checked: boolean) => void;
}) {
  return (
    <label className="flex items-start gap-2">
      <input
        type="checkbox"
        className="mt-0.5 size-4 shrink-0 accent-[var(--accent)]"
        checked={checked}
        disabled={disabled}
        onChange={(e) => onChange(e.target.checked)}
      />
      <span>
        {label}
        {hint && <span className="block text-xs text-faint">{hint}</span>}
      </span>
    </label>
  );
}

const TONES = {
  neutral: "text-soft",
  good: "text-good",
  warn: "text-warn",
  bad: "text-bad",
};
export type Tone = keyof typeof TONES;
const MARKS: Record<Tone, string> = { neutral: "○", good: "✓", warn: "△", bad: "✕" };

/** A state, shown with a mark and a word so that it never depends on color. */
export function Status({ tone, children }: { tone: Tone; children: ReactNode }) {
  return (
    <span className={`inline-flex items-center gap-1 whitespace-nowrap ${TONES[tone]}`}>
      <span aria-hidden="true">{MARKS[tone]}</span>
      {children}
    </span>
  );
}

const SESSION_TONES: Record<string, Tone> = {
  complete: "good",
  recording: "warn",
  interrupted: "warn",
  failed: "bad",
  match: "good",
  changed: "warn",
  inconclusive: "warn",
  regression: "bad",
  ok: "good",
  error: "bad",
  timeout: "bad",
  dropped: "warn",
  cancelled: "warn",
  pending: "neutral",
};

export const StateLabel = ({ value }: { value: string }) => (
  <Status tone={SESSION_TONES[value] ?? "neutral"}>{value}</Status>
);

export function ErrorNote({ error, onRetry }: { error: Error | undefined; onRetry?: () => void }) {
  if (!error) return null;
  return (
    <div
      role="alert"
      className="flex flex-wrap items-center justify-between gap-2 rounded border border-bad px-3 py-2 text-bad"
    >
      <span className="min-w-0 break-words">{error.message}</span>
      {onRetry && <Button onClick={onRetry}>Try again</Button>}
    </div>
  );
}

export const Empty = ({ children }: { children: ReactNode }) => (
  <p className="px-3 py-8 text-center text-soft">{children}</p>
);

export function Facts({ items }: { items: [string, ReactNode][] }) {
  return (
    <dl className="grid grid-cols-[auto_minmax(0,1fr)] gap-x-4 gap-y-1">
      {items.map(([name, value]) => (
        <div key={name} className="contents">
          <dt className="text-faint">{name}</dt>
          <dd className="num break-words">{value}</dd>
        </div>
      ))}
    </dl>
  );
}

/** A dense row of readouts. */
export function Readouts({
  items,
}: {
  items: { name: string; value: ReactNode; title?: string }[];
}) {
  return (
    <dl className="grid grid-cols-[repeat(auto-fit,minmax(8.5rem,1fr))] gap-px overflow-hidden rounded border border-line bg-panel">
      {items.map((item) => (
        <div key={item.name} className="px-3 py-2 outline outline-line" title={item.title}>
          <dt className="text-xs text-faint">{item.name}</dt>
          <dd className="num text-lg whitespace-nowrap">{item.value}</dd>
        </div>
      ))}
    </dl>
  );
}

export const linkClass =
  "text-accent-ink underline decoration-line-strong underline-offset-2 hover:decoration-current";

/** Wide tables scroll sideways; the region is focusable so that the keyboard can scroll it too. */
export function Scroll({
  label,
  busy,
  children,
}: {
  label: string;
  busy?: boolean;
  children: ReactNode;
}) {
  return (
    <div
      role="region"
      aria-label={label}
      aria-busy={busy}
      // eslint-disable-next-line jsx-a11y/no-noninteractive-tabindex
      tabIndex={0}
      className="overflow-x-auto"
    >
      {children}
    </div>
  );
}
