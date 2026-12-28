import type { Media } from "@streamlens/client";
import { useCallback, useEffect, useRef } from "react";
import type { PayloadRef } from "../generated/api";
import { api, mediaPath, url } from "../lib/api";
import { useLoad } from "../lib/hooks";
import { ErrorNote } from "./ui";

interface PredictionItem {
  label: string;
  score?: number | null;
}

export function isPredictions(value: unknown): value is PredictionItem[] {
  return (
    Array.isArray(value) && value.every((v) => typeof v === "object" && v !== null && "label" in v)
  );
}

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

/** Input or output of a recorded frame. */
export function RecordedPayload({
  session,
  seq,
  side,
  payload,
}: {
  session: string;
  seq: number;
  side: "input" | "output";
  payload: PayloadRef | null;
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
  return <Value value={remote ? data : payload.inline} />;
}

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
    const view = new DataView(media.data.buffer, media.data.byteOffset, media.data.byteLength);
    const buffer = context.createBuffer(1, Math.floor(view.byteLength / 2), sampleRate);
    const channel = buffer.getChannelData(0);
    for (let i = 0; i < channel.length; i++) channel[i] = view.getInt16(i * 2, true) / 32768;
    const source = context.createBufferSource();
    source.buffer = buffer;
    source.connect(context.destination);
    const start = Math.max(playing.next, context.currentTime);
    source.start(start);
    playing.next = start + buffer.duration;
  }, []);
}
