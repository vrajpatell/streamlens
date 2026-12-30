import { useCallback, useId, useMemo, useState } from "react";
import type { KeyboardEvent, PointerEvent, ReactNode } from "react";
import { number } from "../lib/format";

export interface Series {
  name: string;
  /** CSS color; follows the entity, never its position. */
  color: string;
  points: { x: number; y: number | null }[];
}

/** Measured width of whichever element currently carries the ref. */
export function useWidth(): [(element: HTMLDivElement | null) => (() => void) | undefined, number] {
  const [width, setWidth] = useState(0);
  const ref = useCallback((element: HTMLDivElement | null) => {
    if (!element) return;
    const observer = new ResizeObserver(([entry]) => {
      if (entry) setWidth(Math.floor(entry.contentRect.width));
    });
    observer.observe(element);
    return () => observer.disconnect();
  }, []);
  return [ref, width];
}

/** Round axis steps: 1, 2, or 5 times a power of ten. */
export function ticks(max: number, count = 4): number[] {
  if (!(max > 0)) return [0, 1];
  const raw = max / count;
  const power = 10 ** Math.floor(Math.log10(raw));
  const step = ([1, 2, 5, 10].find((f) => f * power >= raw) ?? 10) * power;
  const result: number[] = [];
  for (let i = 0; i * step < max + step; i++) result.push(i * step);
  return result;
}

export interface Column {
  /** First and last x value summarized by this column. */
  from: number;
  to: number;
  values: (number | null)[];
}

/** Reduce long series to one column per few pixels, keeping the slowest value of each. */
export function columns(series: Series[], limit: number): Column[] {
  const xs = [...new Set(series.flatMap((s) => s.points.map((p) => p.x)))].sort((a, b) => a - b);
  const size = Math.max(1, Math.ceil(xs.length / Math.max(1, limit)));
  const index = new Map(xs.map((x, i) => [x, Math.floor(i / size)]));
  const result: Column[] = [];
  xs.forEach((x, i) => {
    const column = result[Math.floor(i / size)];
    if (column) column.to = x;
    else result.push({ from: x, to: x, values: series.map(() => null) });
  });
  series.forEach((s, which) => {
    for (const { x, y } of s.points) {
      const column = result[index.get(x) ?? -1];
      if (!column || y === null) continue;
      column.values[which] = Math.max(column.values[which] ?? -Infinity, y);
    }
  });
  return result;
}

/** Highest value to draw. Rare spikes are cut off so that they do not flatten everything else. */
export function scaleMax(values: number[]): { max: number; clipped: number } {
  const sorted = [...values].sort((a, b) => a - b);
  const top = sorted.at(-1) ?? 1;
  const usual = sorted[Math.floor(sorted.length * 0.97)] ?? top;
  if (sorted.length < 30 || top <= usual * 4 || usual <= 0) return { max: top, clipped: 0 };
  const max = usual * 2;
  return { max, clipped: sorted.filter((v) => v > max).length };
}

/** Shared by charts and frame strips so that the same frame lines up in both. */
export const LEFT = 56;
export const RIGHT = 8;

export function LineChart({
  label,
  series,
  format,
  xName = "Frame",
  height = 160,
  selected,
  onSelect,
}: {
  label: string;
  series: Series[];
  format: (value: number | null) => string;
  xName?: string;
  height?: number;
  /** Position of the playhead. */
  selected?: number;
  onSelect?: (x: number) => void;
}) {
  const [box, width] = useWidth();
  const [hover, setHover] = useState<number>();
  const hint = useId();
  const plot = Math.max(0, width - LEFT - RIGHT);
  const data = useMemo(() => columns(series, plot / 3), [series, plot]);
  const { max, clipped } = useMemo(
    () => scaleMax(data.flatMap((c) => c.values).filter((v) => v !== null)),
    [data],
  );
  const marks = ticks(max, height < 120 ? 2 : 4);
  const top = marks.at(-1) ?? 1;
  const bottom = height - 20;
  const x = (i: number): number =>
    LEFT + (data.length < 2 ? plot / 2 : (i / (data.length - 1)) * plot);
  const y = (value: number): number => bottom - (Math.min(value, top) / top) * (bottom - 6);
  const active = hover === undefined ? undefined : data[hover];
  const playhead =
    selected === undefined ? -1 : data.findIndex((c) => selected >= c.from && selected <= c.to);

  const at = (event: PointerEvent<SVGSVGElement>): number => {
    const offset = event.clientX - event.currentTarget.getBoundingClientRect().left - LEFT;
    const index = Math.round((offset / Math.max(1, plot)) * (data.length - 1));
    return Math.min(data.length - 1, Math.max(0, index));
  };
  const onKeyDown = (event: KeyboardEvent): void => {
    const step = { ArrowLeft: -1, ArrowRight: 1 }[event.key];
    if (step !== undefined) {
      event.preventDefault();
      event.stopPropagation();
      setHover((h) => Math.min(data.length - 1, Math.max(0, (h ?? playhead) + step)));
    } else if (event.key === "Enter" && active) onSelect?.(active.from);
  };

  if (data.length === 0) {
    return (
      <div ref={box} className="grid place-items-center text-soft" style={{ height }}>
        No measurements yet.
      </div>
    );
  }
  const range = (c: Column): string =>
    c.from === c.to ? number(c.from) : `${number(c.from)}–${number(c.to)}`;
  return (
    <figure>
      {series.length > 1 && <Legend series={series} />}
      <div ref={box} className="relative">
        {width > 0 && (
          // The chart is a keyboard-operable readout, which has no matching native element.

          <svg
            width={width}
            height={height}
            role="img"

            tabIndex={0}
            aria-label={label}
            aria-describedby={hint}
            className="block touch-pan-y"
            onPointerMove={(e) => setHover(at(e))}
            onPointerLeave={() => setHover(undefined)}
            onBlur={() => setHover(undefined)}
            onClick={() => active && onSelect?.(active.from)}
            onKeyDown={onKeyDown}
          >
            {marks.map((mark) => (
              <g key={mark}>
                <line x1={LEFT} x2={width - RIGHT} y1={y(mark)} y2={y(mark)} stroke="var(--line)" />
                <text
                  x={LEFT - 6}
                  y={y(mark) + 4}
                  textAnchor="end"
                  fontSize="11"
                  fill="var(--faint)"
                >
                  {format(mark)}
                </text>
              </g>
            ))}
            {[0, data.length - 1].map((i, side) => {
              const column = data[i];
              if (!column || (side === 1 && data.length < 2)) return null;
              return (
                <text
                  key={side}
                  x={x(i)}
                  y={height - 5}
                  textAnchor={data.length < 2 ? "middle" : side === 0 ? "start" : "end"}
                  fontSize="11"
                  fill="var(--faint)"
                >
                  {side === 0 ? `${xName} ${number(column.from)}` : number(column.to)}
                </text>
              );
            })}
            {series.map((s, which) => (
              <path
                key={s.name}
                d={path(data, which, x, y)}
                fill="none"
                stroke={s.color}
                strokeWidth="2"
                strokeLinejoin="round"
                strokeLinecap="round"
              />
            ))}
            {playhead >= 0 && (
              <line
                x1={x(playhead)}
                x2={x(playhead)}
                y1={0}
                y2={bottom}
                stroke="var(--ink)"
                strokeWidth="1.5"
              />
            )}
            {active && hover !== undefined && (
              <g>
                <line x1={x(hover)} x2={x(hover)} y1={0} y2={bottom} stroke="var(--line-strong)" />
                {active.values.map((value, i) =>
                  value === null ? null : (
                    <circle
                      key={series[i]?.name}
                      cx={x(hover)}
                      cy={y(value)}
                      r="4"
                      fill={series[i]?.color}
                      stroke="var(--panel)"
                      strokeWidth="2"
                    />
                  ),
                )}
              </g>
            )}
          </svg>
        )}
        {active && hover !== undefined && (
          <div
            role="status"
            className="pointer-events-none absolute top-1 z-10 rounded border border-line-strong bg-panel px-2 py-1 text-xs shadow-sm"
            style={
              x(hover) > width / 2 ? { right: width - x(hover) + 10 } : { left: x(hover) + 10 }
            }
          >
            <div className="text-faint">
              {xName} {range(active)}
              {active.from !== active.to && " (highest)"}
            </div>
            {series.map((s, i) => (
              <div key={s.name} className="flex items-center gap-1.5 whitespace-nowrap">
                <span aria-hidden="true" className="h-0.5 w-3" style={{ background: s.color }} />
                <strong className="num">{format(active.values[i] ?? null)}</strong>
                <span className="text-soft">{s.name}</span>
              </div>
            ))}
          </div>
        )}
      </div>
      <figcaption id={hint} className="text-xs text-faint">
        {clipped > 0 &&
          `${number(clipped)} ${clipped === 1 ? "spike reaches" : "spikes reach"} above the scale, up to ${format(Math.max(...data.flatMap((c) => c.values.map((v) => v ?? 0))))}. `}
        <span className="sr-only">Use the arrow keys to read values.</span>
      </figcaption>
      <TableView
        head={[xName, ...series.map((s) => s.name)]}
        rows={() => data.map((c) => [range(c), ...c.values.map((v) => format(v))])}
      />
    </figure>
  );
}

function path(
  data: Column[],
  which: number,
  x: (i: number) => number,
  y: (v: number) => number,
): string {
  let drawing = false;
  return data
    .map((column, i) => {
      const value = column.values[which] ?? null;
      if (value === null) {
        drawing = false;
        return "";
      }
      const command = drawing ? "L" : "M";
      drawing = true;
      // A lone point still needs a visible mark, so draw a zero-length segment.
      return `${command}${x(i).toFixed(1)} ${y(value).toFixed(1)}h0`;
    })
    .join("");
}

export function Legend({ series }: { series: { name: string; color: string }[] }) {
  return (
    <ul className="mb-1 flex flex-wrap gap-x-4 gap-y-1 text-xs text-soft">
      {series.map((s) => (
        <li key={s.name} className="flex items-center gap-1.5">
          <span aria-hidden="true" className="h-0.5 w-4 rounded" style={{ background: s.color }} />
          {s.name}
        </li>
      ))}
    </ul>
  );
}

function TableView({ head, rows }: { head: string[]; rows: () => string[][] }) {
  const [open, setOpen] = useState(false);
  const all = open ? rows() : [];
  return (
    <details className="text-xs" onToggle={(e) => setOpen(e.currentTarget.open)}>
      <summary className="w-fit text-faint hover:text-ink">Show values</summary>
      {open && (
        // eslint-disable-next-line jsx-a11y/no-noninteractive-tabindex
        <div className="mt-1 max-h-60 overflow-auto" tabIndex={0} role="region" aria-label="Values">
          <table className="grid-table num">
            <thead>
              <tr>
                {head.map((h) => (
                  <th key={h}>{h}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {all.slice(0, 500).map((row, i) => (
                <tr key={i}>
                  {row.map((cell, j) => (
                    <td key={j}>{cell}</td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </details>
  );
}

/** Horizontal bars for comparing one measure across named items. */
export function Bars({
  label,
  items,
  format,
}: {
  label: string;
  items: { name: ReactNode; key: string; value: number | null; color?: string; detail?: string }[];
  format: (value: number | null) => string;
}) {
  const max = Math.max(...items.map((i) => i.value ?? 0), Number.EPSILON);
  return (
    <ul aria-label={label} className="flex flex-col gap-2">
      {items.map((item) => (
        <li key={item.key} title={item.detail}>
          <div className="mb-0.5 break-words">{item.name}</div>
          <div className="flex items-center gap-2">
            <div
              className="h-3.5 min-w-px rounded-r"
              style={{
                // Leave room for the number behind the longest bar.
                width: `calc((100% - 6rem) * ${(item.value ?? 0) / max})`,
                background: item.color ?? "var(--soft)",
              }}
            />
            <span className="num">{format(item.value)}</span>
          </div>
        </li>
      ))}
    </ul>
  );
}
