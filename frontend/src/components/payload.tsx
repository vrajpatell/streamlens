import type { Media } from "@streamlens/client";
import { useCallback, useEffect, useRef, useState } from "react";
import type { PayloadRef } from "../generated/api";
import { api, mediaPath, url } from "../lib/api";
import { samplesOf } from "../lib/audio";
import { useLoad } from "../lib/hooks";
import { boxOf, isPredictions, type PredictionItem } from "../lib/predictions";
import { ErrorNote } from "./ui";

/** Label and confidence per row. The score is the model's own, not an accuracy. */
export function Predictions({ items }: { items: PredictionItem[] }) {
  if (items.length === 0) return <p className="text-soft">No predictions.</p>;
  return (
    <ul className="flex flex-col gap-1.5" aria-label="Predictions with model confidence">
      {items.slice(0, 10).map((item, index) => (
        <li key={`${item.label}-${index}`} className="grid grid-cols-[1fr_auto] gap-x-3">
          <span className={index === 0 ? "font-semibold" : ""}>{item.label}</span>
          {typeof item.score === "number" && (
            <>
              <span className="num">{item.score.toFixed(3)}</span>
              <span className="col-span-2 h-1.5 rounded-r bg-raised">
                <span
                  className="block h-full rounded-r bg-soft"
                  style={{ width: `${Math.min(1, Math.max(0, item.score)) * 100}%` }}
                />
              </span>
            </>
          )}
        </li>
      ))}
    </ul>
  );
}

export function Value({ value }: { value: unknown }) {
  if (isPredictions(value)) return <Predictions items={value} />;
  const text = typeof value === "string" ? value : JSON.stringify(value, null, 2);
  return (
    <pre
      // Long values scroll, so the region must be reachable by keyboard.
      // eslint-disable-next-line jsx-a11y/no-noninteractive-tabindex
      tabIndex={0}
      className={`max-h-72 overflow-auto break-words whitespace-pre-wrap ${typeof value === "string" ? "font-sans" : "num"}`}
    >
      {text}
    </pre>
  );
}

const frameClass = "mx-auto block max-h-[55vh] w-full max-w-[640px] object-contain";

/** Draws live frames without creating an object URL for each of them. */
export function MediaCanvas({ media, label }: { media: Media | undefined; label: string }) {
  const canvas = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    if (!media?.type.startsWith("image/")) return;
    let current = true;
    createImageBitmap(new Blob([media.data], { type: media.type }))
      .then((bitmap) => {
        const target = canvas.current;
        if (current && target) {
          target.width = bitmap.width;
          target.height = bitmap.height;
          target.getContext("2d")?.drawImage(bitmap, 0, 0);
        }
        bitmap.close();
      })
      .catch(() => undefined); // a damaged frame is skipped; the next one replaces it
    return () => {
      current = false;
    };
  }, [media]);
  return <canvas ref={canvas} role="img" aria-label={label} className={frameClass} />;
}

/** Loudness of the latest chunks of audio as bars, the newest on the right. */
export function Loudness({ levels, name }: { levels: number[]; name: string }) {
  const shown = levels.slice(-60);
  const height = (level: number): number => Math.max(1, ((level + 80) / 80) * 100);
  return (
    <div className="flex flex-col gap-2">
      <svg
        viewBox="0 0 60 100"
        preserveAspectRatio="none"
        className="h-24 w-full border-b border-line-strong"
        role="img"
        aria-label="Loudness of the latest input"
      >
        {shown.map((level, i) => (
          <rect
            key={i}
            x={60 - shown.length + i + 0.15}
            y={100 - height(level)}
            width={0.7}
            height={height(level)}
            fill="var(--baseline)"
          />
        ))}
      </svg>
      <div className="flex flex-wrap items-baseline justify-between gap-x-4">
        <span className="break-words text-soft">{name}</span>
        <span className="num">{(levels.at(-1) ?? 0).toFixed(1)} dB</span>
      </div>
    </div>
  );
}

/** The boxes of a prediction on the image that it describes. The list below it has the text. */
function Boxes({ image, items }: { image: string; items: PredictionItem[] }) {
  const [size, setSize] = useState<[number, number]>();
  const seen = new Set<string>();
  const boxes = items.flatMap((item) => {
    const box = boxOf(item);
    const key = box?.join(" ") ?? "";
    // A ranking repeats one box for every label; only its first label is shown.
    if (!box || seen.has(key)) return [];
    seen.add(key);
    return [{ box, key, label: item.label }];
  });
  if (boxes.length === 0) return null;
  const text = (size?.[0] ?? 0) / 32;
  return (
    <div className="relative mx-auto w-full max-w-[640px]">
      <img
        src={image}
        alt={`Boxes: ${boxes.map((b) => b.label).join(", ")}`}
        className={frameClass}
        onLoad={(e) => setSize([e.currentTarget.naturalWidth, e.currentTarget.naturalHeight])}
      />
      {size && (
        <svg
          viewBox={`0 0 ${size[0]} ${size[1]}`}
          className="pointer-events-none absolute inset-0 h-full w-full"
          aria-hidden="true"
        >
          {boxes.map(({ box: [x0, y0, x1, y1], key, label }) => (
            <g key={key}>
              <rect
                x={x0}
                y={y0}
                width={Math.max(0, x1 - x0)}
                height={Math.max(0, y1 - y0)}
                fill="none"
                stroke="var(--accent)"
                strokeWidth={text / 7}
              />
              <text
                x={x0 + text / 4}
                y={Math.max(y0 - text / 4, text)}
                fontSize={text}
                fill="white"
                stroke="black"
                strokeWidth={text / 5}
                paintOrder="stroke"
              >
                {label}
              </text>
            </g>
          ))}
        </svg>
      )}
    </div>
  );
}

/** Input or output of a recorded frame. */
export function RecordedPayload({
  session,
  seq,
  side,
  payload,
  image,
}: {
  session: string;
  seq: number;
  side: "input" | "output";
  payload: PayloadRef | null;
  /** The recorded input image, on which the boxes of predictions are drawn. */
  image?: string | undefined;
}) {
  const path = mediaPath(session, seq, side);
  const isMedia = payload?.kind === "image" || payload?.kind === "audio";
  const remote = payload !== null && !isMedia && payload.sha256 !== null;
  const { data, error } = useLoad(remote ? path : null, (signal) => api.json(path, signal));
  if (!payload) {
    return (
      <p className="py-4 text-soft">
        {side === "input" ? "The input was not recorded." : "This frame has no output."}
      </p>
    );
  }
  if (payload.kind === "image") {
    return <img src={url(path)} alt={`${side} of frame ${seq}`} className={frameClass} />;
  }
  if (payload.kind === "audio") {
    return (
      // Recorded sensor audio has no captions to offer.
      // eslint-disable-next-line jsx-a11y/media-has-caption
      <audio controls src={url(path)} aria-label={`${side} of frame ${seq}`} className="w-full" />
    );
  }
  if (error) return <ErrorNote error={error} />;
  const value = remote ? data : payload.inline;
  return (
    <div className="flex flex-col gap-3">
      {image && isPredictions(value) && <Boxes key={image} image={image} items={value} />}
      <Value value={value} />
    </div>
  );
}

/** Where the recorded input image of a frame is; undefined if there is none. */
export const inputImage = (session: string, seq: number, input: PayloadRef | null | undefined) =>
  input?.kind === "image" ? url(mediaPath(session, seq, "input")) : undefined;

/** Plays live audio output, one chunk after the other. */
export function useAudioPlayer(enabled: boolean): (media: Media, sampleRate: number) => void {
  const output = useRef<{ context: AudioContext; next: number }>(undefined);
  useEffect(() => {
    if (!enabled) return;
    const context = new AudioContext();
    output.current = { context, next: 0 };
    return () => {
      void context.close();
      output.current = undefined;
    };
  }, [enabled]);
  return useCallback((media, sampleRate) => {
    const playing = output.current;
    const context = playing?.context;
    if (!playing || !context || media.data.length < 2) return;
    const samples = samplesOf(media);
    const buffer = context.createBuffer(1, samples.length, sampleRate);
    buffer.copyToChannel(samples, 0);
    const source = context.createBufferSource();
    source.buffer = buffer;
    source.connect(context.destination);
    const start = Math.max(playing.next, context.currentTime);
    source.start(start);
    playing.next = start + buffer.duration;
  }, []);
}
