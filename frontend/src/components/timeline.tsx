import { useEffect, useRef } from "react";
import type { ReactNode } from "react";
import type { TimelinePoint } from "../generated/api";
import { number } from "../lib/format";
import { LEFT, RIGHT, useWidth } from "./charts";

export type Mark = "same" | "diverged" | "failed" | "dropped" | "missing";

const COLORS: Record<Mark, string> = {
  same: "--line-strong",
  diverged: "--accent",
  failed: "--bad",
  dropped: "--panel",
  missing: "--panel",
};
/** When several frames share a cell, the most important one decides. */
const RANK: Mark[] = ["missing", "same", "dropped", "failed", "diverged"];

export const markOf = (point: TimelinePoint): Mark =>
  point.status === "ok" ? "same" : point.status === "dropped" ? "dropped" : "failed";

export interface Lane {
  name: string;
  marks: Mark[];
}

/**
 * The frame strip: one cell per frame, one lane per run, and a scrubber below. The scrubber is a
 * native range input, which brings keyboard and screen-reader support.
 */
export function FrameStrip({
  lanes,
  seqs,
  index,
  onIndex,
  annotated = [],
  legend,
}: {
  lanes: Lane[];
  seqs: number[];
  index: number;
  onIndex: (index: number) => void;
  /** Positions with a note. */
  annotated?: number[];
  legend?: ReactNode;
}) {
  const [box, width] = useWidth();
  const canvas = useRef<HTMLCanvasElement>(null);
  const count = seqs.length;
  const laneHeight = 18;
  const height = lanes.length * (laneHeight + 4) + 8;

  useEffect(() => {
    const element = canvas.current;
    const context = element?.getContext("2d");
    if (!element || !context || width === 0) return;
    const draw = (): void => {
      const ratio = window.devicePixelRatio || 1;
      element.width = width * ratio;
      element.height = height * ratio;
      context.scale(ratio, ratio);
      const style = getComputedStyle(element);
      const color = (name: string): string => style.getPropertyValue(name);
      const cells = Math.min(count, Math.floor(width / 3));
      lanes.forEach((lane, row) => {
        const y = 8 + row * (laneHeight + 4);
        for (let cell = 0; cell < cells; cell++) {
          const from = Math.floor((cell * count) / cells);
          const to = Math.max(from + 1, Math.floor(((cell + 1) * count) / cells));
          let mark: Mark = "missing";
          for (const m of lane.marks.slice(from, to)) {
            if (RANK.indexOf(m) > RANK.indexOf(mark)) mark = m;
          }
          const x = Math.floor((cell * width) / cells);
          const w = Math.max(1, Math.floor(((cell + 1) * width) / cells) - x - 1);
          context.fillStyle = color(COLORS[mark]);
          context.fillRect(x, y, w, laneHeight);
          if (mark === "dropped") {
            context.fillStyle = color("--soft");
            context.fillRect(x, y + laneHeight - 3, w, 3);
          }
        }
      });
      context.fillStyle = color("--ink");
      for (const position of annotated) {
        const x = ((position + 0.5) / count) * width;
        context.beginPath();
        context.moveTo(x - 4, 0);
        context.lineTo(x + 4, 0);
        context.lineTo(x, 6);
        context.fill();
      }
      const x = ((index + 0.5) / Math.max(1, count)) * width;
      context.fillRect(x - 1, 4, 2, height - 4);
    };
    draw();
    const observer = new MutationObserver(draw); // the theme changes the colors
    observer.observe(document.documentElement, { attributeFilter: ["data-theme"] });
    return () => observer.disconnect();
  }, [lanes, count, width, height, index, annotated]);

  const summary = lanes
    .map((lane) => {
      const total = lane.marks.filter((m) => m === "diverged" || m === "failed").length;
      return `${lane.name}: ${total} of ${lane.marks.length} frames marked`;
    })
    .join(". ");
  return (
    <div className="flex flex-col gap-1">
      <div className="flex" style={{ paddingRight: RIGHT }}>
        <ul className="shrink-0 pt-2 text-xs text-soft" style={{ width: LEFT }}>
          {lanes.map((lane) => (
            <li key={lane.name} className="flex items-center" style={{ height: laneHeight + 4 }}>
              {lane.name}
            </li>
          ))}
        </ul>
        <div ref={box} className="min-w-0 flex-1">
          <canvas
            ref={canvas}
            role="img"
            aria-label={summary}
            style={{ width, height }}
            className="block cursor-crosshair"
            onPointerDown={(event) => {
              const bounds = event.currentTarget.getBoundingClientRect();
              const position = (event.clientX - bounds.left) / bounds.width;
              onIndex(Math.min(count - 1, Math.max(0, Math.floor(position * count))));
            }}
          />
          <input
            type="range"
            aria-label="Frame"
            aria-valuetext={`Frame ${number(seqs[index] ?? 0)}`}
            className="mt-1 block w-full accent-[var(--candidate)]"
            min={0}
            max={Math.max(0, count - 1)}
            value={index}
            onChange={(e) => onIndex(Number(e.target.value))}
          />
        </div>
      </div>
      {legend}
    </div>
  );
}

const KEYS: Record<string, [Mark, string]> = {
  same: ["same", "unchanged"],
  ok: ["same", "completed"],
  diverged: ["diverged", "output differs"],
  failed: ["failed", "failed"],
  dropped: ["dropped", "dropped"],
};

export function StripLegend({ show }: { show: (keyof typeof KEYS)[] }) {
  return (
    <ul className="flex flex-wrap gap-x-4 gap-y-1 text-xs text-soft">
      {show.map((key) => {
        const [mark, text] = KEYS[key] ?? ["same", key];
        return (
          <li key={key} className="flex items-center gap-1.5">
            <span
              aria-hidden="true"
              className="h-3 w-2 border border-line-strong"
              style={{ background: `var(${COLORS[mark]})` }}
            />
            {text}
          </li>
        );
      })}
      <li className="flex items-center gap-1.5">
        <span aria-hidden="true">▾</span> note
      </li>
    </ul>
  );
}
