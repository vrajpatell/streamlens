import type { ConnectOptions } from "@streamlens/client";
import { useEffect, useMemo, useRef, useState } from "react";
import { LineChart } from "../components/charts";
import { MediaCanvas, Value, useAudioPlayer } from "../components/payload";
import {
  Button,
  Check,
  Empty,
  ErrorNote,
  Field,
  Panel,
  Page,
  Readouts,
  Status,
  linkClass,
  type Tone,
} from "../components/ui";
import type { ServerInfo, StreamInfo } from "../generated/api";
import { api } from "../lib/api";
import {
  captureCamera,
  captureMicrophone,
  explainMediaError,
  openCamera,
  type Capture,
} from "../lib/capture";
import { ms, number, percent } from "../lib/format";
import { useLoad } from "../lib/hooks";
import { LiveRun, useLiveRun, type LiveSnapshot } from "../lib/live";
import { link, useRoute } from "../lib/router";

type Source = "device" | "synthetic" | "session" | "manual";

const FAMILY: Record<string, string> = {
  webcam: "image",
  image: "image",
  video: "image",
  microphone: "audio",
  audio: "audio",
};
const family = (input: string): string => FAMILY[input] ?? input;

const SOURCES: Record<string, Source[]> = {
  image: ["synthetic", "device", "session"],
  audio: ["synthetic", "device", "session"],
  text: ["manual", "session"],
  json: ["manual", "session"],
  tensor: ["session"],
};

function sourceName(source: Source, input: string): string {
  if (source === "device") return family(input) === "audio" ? "Microphone" : "Camera";
  if (source === "manual") return "Type below";
  if (source === "session") return "Recorded session";
  return family(input) === "audio" ? "Generated tones" : "Generated scene";
}

interface Settings {
  queueSize: number;
  backpressure: string;
  fps: number;
  width: number;
  dim: boolean;
}

export function Playground({ info }: { info: ServerInfo }) {
  const { params, setParams } = useRoute();
  const stream = info.streams.find((s) => s.name === params.get("stream")) ?? info.streams[0];
  if (!stream) {
    return (
      <Page title="Playground">
        <Panel>
          <Empty>
            This server has no streams. Decorate a function with <code>@sl.stream</code> and
            restart.
          </Empty>
        </Panel>
      </Page>
    );
  }
  return (
    <Workbench
      key={stream.name}
      info={info}
      stream={stream}
      onStream={(name) => setParams({ stream: name })}
    />
  );
}

function Workbench({
  info,
  stream,
  onStream,
}: {
  info: ServerInfo;
  stream: StreamInfo;
  onStream: (name: string) => void;
}) {
  const kind = family(stream.input);
  const choices = SOURCES[kind] ?? ["session"];
  const [source, setSource] = useState<Source>(choices[0] ?? "session");
  const [recorded, setRecorded] = useState("");
  const [settings, setSettings] = useState<Settings>({
    queueSize: 4,
    backpressure: kind === "text" ? "block" : "drop_oldest",
    fps: 15,
    width: 480,
    dim: false,
  });
  const [record, setRecord] = useState(false);
  const [consent, setConsent] = useState(false);
  const [name, setName] = useState("");
  const [play, setPlay] = useState(false);
  const [problem, setProblem] = useState<Error>();
  const [paused, setPaused] = useState(false);
  const [preview, setPreview] = useState<MediaStream>();
  const [run] = useState(() => new LiveRun());
  const capture = useRef<Capture | undefined>(undefined);
  const live = useLiveRun(run);
  const active = live.state !== "idle" && live.state !== "closed";
  const playChunk = useAudioPlayer(play && active);

  useEffect(() => {
    if (live.state !== "closed") return; // also reached when the server ends the session
    capture.current?.stop();
    capture.current = undefined;
  }, [live.state]);
  useEffect(
    () => () => {
      capture.current?.stop();
      void run.stop();
    },
    [run],
  );
  useEffect(() => {
    const { session } = live;
    if (!session || stream.output !== "audio") return;
    return session.on("prediction", (event) => {
      const rate = (event.payload as { sample_rate?: number } | null)?.sample_rate;
      if (event.media && rate) playChunk(event.media, rate);
    });
  }, [live, stream.output, playChunk]);

  const start = async (): Promise<void> => {
    setProblem(undefined);
    setPaused(false);
    setPreview(undefined);
    let camera: MediaStream | undefined;
    try {
      // Ask for the camera first: a denied permission should not leave a session behind.
      if (source === "device" && kind === "image") camera = await openCamera(settings.width);
    } catch (error) {
      setProblem(explainMediaError(error, "camera"));
      return;
    }
    const options: ConnectOptions = {
      stream: stream.name,
      options: {
        queue_size: settings.queueSize,
        backpressure: settings.backpressure,
      },
    };
    if (source === "synthetic") {
      const values: Record<string, number> =
        kind === "audio" ? { seconds: 600 } : { frames: 20_000, fps: settings.fps };
      options.source = {
        type: "synthetic",
        options: { ...values, ...(settings.dim && kind === "image" && { dim_from: 60 }) },
      };
    } else if (source === "session") {
      options.source = { type: "session", name: recorded };
    }
    if (record) {
      options.record = {
        name: name.trim() || `${stream.name} ${new Date().toISOString().slice(0, 16)}`,
        consent: source === "device" ? consent : true,
      };
    }
    const session = await run.start(options);
    if (!session) {
      for (const track of camera?.getTracks() ?? []) track.stop();
      return;
    }
    if (source !== "device") return;
    try {
      capture.current = camera
        ? await captureCamera(session, camera, settings)
        : await captureMicrophone(session);
      if (session.state === "closed") {
        // It ended while the device was starting, so nothing else would switch it off.
        capture.current.stop();
        capture.current = undefined;
        return;
      }
      setPreview(camera);
    } catch (error) {
      setProblem(explainMediaError(error, kind === "audio" ? "microphone" : "camera"));
      await run.stop();
    }
  };
  const set = (changes: Partial<Settings>): void => setSettings((old) => ({ ...old, ...changes }));
  const blocked = source === "session" && !recorded;

  return (
    <Page
      title="Playground"
      intro={stream.description || "Run a stream on live input and watch what it does."}
    >
      <ErrorNote error={problem ?? live.error} />
      <div className="grid gap-3 md:grid-cols-[17rem_minmax(0,1fr)]">
        <Panel title="Setup" className="self-start">
          <form
            className="flex flex-col gap-3"
            onSubmit={(e) => {
              e.preventDefault();
              void start();
            }}
          >
            <Field label="Stream" hint={`${stream.input} in, ${stream.output} out`}>
              {(id) => (
                <select
                  id={id}
                  className="field"
                  value={stream.name}
                  disabled={active}
                  onChange={(e) => onStream(e.target.value)}
                >
                  {info.streams.map((s) => (
                    <option key={s.name}>{s.name}</option>
                  ))}
                </select>
              )}
            </Field>
            <Field label="Source">
              {(id) => (
                <select
                  id={id}
                  className="field"
                  value={source}
                  disabled={active}
                  onChange={(e) => setSource(e.target.value as Source)}
                >
                  {choices.map((c) => (
                    <option key={c} value={c}>
                      {sourceName(c, stream.input)}
                    </option>
                  ))}
                </select>
              )}
            </Field>
            {source === "session" && (
              <RecordedPicker
                kind={kind}
                value={recorded}
                disabled={active}
                onChange={setRecorded}
              />
            )}
            {kind === "image" && (source === "synthetic" || source === "device") && (
              <Field label="Frames per second">
                {(id) => (
                  <input
                    id={id}
                    type="number"
                    min={1}
                    max={60}
                    required
                    className="field num"
                    value={settings.fps}
                    disabled={active}
                    onChange={(e) => set({ fps: e.target.valueAsNumber })}
                  />
                )}
              </Field>
            )}
            {kind === "image" && source === "synthetic" && (
              <Check
                label="Dim the light after 60 frames"
                checked={settings.dim}
                disabled={active}
                onChange={(dim) => set({ dim })}
              />
            )}
            <details>
              <summary className="text-soft hover:text-ink">Queue settings</summary>
              <div className="mt-2 flex flex-col gap-3">
                <Field label="Queue size" hint="Inputs that may wait for the model.">
                  {(id) => (
                    <input
                      id={id}
                      type="number"
                      min={1}
                      max={256}
                      required
                      className="field num"
                      value={settings.queueSize}
                      disabled={active}
                      onChange={(e) => set({ queueSize: e.target.valueAsNumber })}
                    />
                  )}
                </Field>
                <Field label="When the queue is full">
                  {(id) => (
                    <select
                      id={id}
                      className="field"
                      value={settings.backpressure}
                      disabled={active}
                      onChange={(e) => set({ backpressure: e.target.value })}
                    >
                      <option value="drop_oldest">Drop the oldest input</option>
                      <option value="drop_newest">Drop the new input</option>
                      <option value="block">Wait</option>
                    </select>
                  )}
                </Field>
              </div>
            </details>
            {!info.read_only && (
              <fieldset disabled={active} className="flex flex-col gap-2 border-t border-line pt-3">
                <legend className="sr-only">Recording</legend>
                <Check label="Record this session" checked={record} onChange={setRecord} />
                {record && (
                  <>
                    <Field label="Session name">
                      {(id) => (
                        <input
                          id={id}
                          className="field"
                          maxLength={200}
                          placeholder={stream.name}
                          value={name}
                          onChange={(e) => setName(e.target.value)}
                        />
                      )}
                    </Field>
                    {source === "device" && (
                      <Check
                        label={kind === "audio" ? "Store the raw audio" : "Store the raw images"}
                        hint="Needed for replay. Everyone being recorded must agree. Without this, only results are stored."
                        checked={consent}
                        onChange={setConsent}
                      />
                    )}
                  </>
                )}
              </fieldset>
            )}
            {stream.output === "audio" && (
              <Check label="Play the output" checked={play} onChange={setPlay} />
            )}
            <div className="flex gap-2">
              {active ? (
                <>
                  <Button kind="primary" className="flex-1" onClick={() => void run.stop()}>
                    Stop
                  </Button>
                  <Button
                    disabled={live.state !== "open"}
                    onClick={() => {
                      if (paused) live.session?.resume();
                      else live.session?.pause();
                      setPaused(!paused);
                    }}
                  >
                    {paused ? "Resume" : "Pause"}
                  </Button>
                </>
              ) : (
                <Button type="submit" kind="primary" className="flex-1" disabled={blocked}>
                  Start
                </Button>
              )}
            </div>
          </form>
        </Panel>
        <div className="flex min-w-0 flex-col gap-3">
          <StateLine live={live} paused={paused} />
          {source === "manual" ? (
            <Conversation live={live} run={run} kind={kind} />
          ) : (
            <Panes live={live} stream={stream} kind={kind} preview={active ? preview : undefined} />
          )}
          <Measurements live={live} />
          <Events live={live} />
        </div>
      </div>
    </Page>
  );
}

function RecordedPicker({
  kind,
  value,
  disabled,
  onChange,
}: {
  kind: string;
  value: string;
  disabled: boolean;
  onChange: (id: string) => void;
}) {
  const { data, error } = useLoad("recorded", (signal) => api.sessions({ limit: 200 }, signal));
  const usable = data?.sessions.filter((s) => s.inputs_recorded && family(s.input_kind) === kind);
  return (
    <>
      <ErrorNote error={error} />
      <Field
        label="Recorded session"
        hint={usable?.length === 0 ? "No session with matching recorded inputs yet." : undefined}
      >
        {(id) => (
          <select
            id={id}
            className="field"
            value={value}
            disabled={disabled}
            onChange={(e) => onChange(e.target.value)}
          >
            <option value="">Choose…</option>
            {usable?.map((s) => (
              <option key={s.id} value={s.id}>
                {s.name}
              </option>
            ))}
          </select>
        )}
      </Field>
    </>
  );
}

const STATES: Record<LiveSnapshot["state"], [Tone, string]> = {
  idle: ["neutral", "Not running"],
  connecting: ["neutral", "Preparing the model"],
  open: ["good", "Running"],
  reconnecting: ["warn", "Connection lost, reconnecting"],
  closed: ["neutral", "Stopped"],
};

function StateLine({ live, paused }: { live: LiveSnapshot; paused: boolean }) {
  const [tone, text] = STATES[live.state];
  const ready = live.session?.ready;
  const recorded = live.ended?.recorded_session_id;
  return (
    <div className="flex min-h-6 flex-wrap items-center gap-x-4 gap-y-1" role="status">
      <Status tone={paused && live.state === "open" ? "warn" : tone}>
        {paused && live.state === "open" ? "Paused" : text}
      </Status>
      {ready?.recording && live.state !== "closed" && (
        <Status tone="warn">
          Recording {ready.recording_inputs ? "inputs and results" : "results only"}
        </Status>
      )}
      {recorded && (
        <a className={linkClass} href={link(`sessions/${recorded}`)}>
          Open the recorded session
        </a>
      )}
    </div>
  );
}

function Panes({
  live,
  stream,
  kind,
  preview,
}: {
  live: LiveSnapshot;
  stream: StreamInfo;
  kind: string;
  preview: MediaStream | undefined;
}) {
  const { prediction } = live;
  const visual = prediction?.media?.type.startsWith("image/");
  return (
    <div className="grid gap-3 xl:grid-cols-2">
      <Panel title="Input">
        {preview ? (
          <Preview stream={preview} />
        ) : live.input?.media ? (
          <MediaCanvas media={live.input.media} label="Current input frame" />
        ) : (
          <Empty>
            {kind === "audio" && live.state === "open"
              ? "Listening."
              : "Press Start to send input to the stream."}
          </Empty>
        )}
      </Panel>
      <Panel title="Output">
        {prediction ? (
          <div className="flex flex-col gap-3">
            {visual && <MediaCanvas media={prediction.media} label="Annotated output frame" />}
            {stream.output !== "image" && stream.output !== "audio" && (
              <Value value={prediction.payload} />
            )}
            {stream.output === "audio" && <p>Audio chunk {number(prediction.seq)} received.</p>}
          </div>
        ) : (
          <Empty>Results appear here.</Empty>
        )}
      </Panel>
    </div>
  );
}

function Preview({ stream }: { stream: MediaStream }) {
  const video = useRef<HTMLVideoElement>(null);
  useEffect(() => {
    if (video.current) video.current.srcObject = stream;
  }, [stream]);
  return (
    <video
      ref={video}
      autoPlay
      muted
      playsInline
      aria-label="Camera preview"
      className="mx-auto block max-h-[55vh] w-full max-w-[640px] object-contain"
    />
  );
}

function Conversation({ live, run, kind }: { live: LiveSnapshot; run: LiveRun; kind: string }) {
  const [text, setText] = useState(kind === "json" ? "{}" : "");
  const [invalid, setInvalid] = useState("");
  const running = live.turns.some((t) => t.status === "running");
  const send = (): void => {
    if (!text.trim() || !live.session) return;
    if (kind === "json") {
      try {
        live.session.send(JSON.parse(text) as unknown);
        setInvalid("");
      } catch {
        setInvalid("This is not valid JSON.");
      }
      return;
    }
    run.ask(text);
    setText("");
  };
  return (
    <Panel title={kind === "json" ? "Values" : "Conversation"}>
      <div className="flex flex-col gap-3">
        <ol className="flex max-h-96 flex-col gap-3 overflow-y-auto" aria-live="polite">
          {live.turns.map((turn) => (
            <li key={turn.seq} className="flex flex-col gap-1 border-b border-line pb-3">
              <p className="font-semibold break-words">{turn.prompt}</p>
              <p className="max-w-[75ch] break-words whitespace-pre-wrap">
                {turn.answer || (turn.status === "running" ? "Waiting for the first token…" : "")}
              </p>
              <p className="num text-xs text-faint">
                {turn.firstMs !== undefined && `first token ${ms(turn.firstMs)}`}
                {turn.totalMs !== undefined && ` · total ${ms(turn.totalMs)}`}
                {turn.status !== "ok" && turn.status !== "running" && ` · ${turn.status}`}
              </p>
            </li>
          ))}
        </ol>
        {kind === "json" && live.prediction && <Value value={live.prediction.payload} />}
        {live.turns.length === 0 && !live.prediction && (
          <Empty>Press Start, then send {kind === "json" ? "a JSON value" : "some text"}.</Empty>
        )}
        <form
          className="flex flex-wrap items-end gap-2"
          onSubmit={(e) => {
            e.preventDefault();
            send();
          }}
        >
          <div className="min-w-48 flex-1">
            <Field label={kind === "json" ? "JSON value" : "Text"} hint={invalid}>
              {(id) => (
                <input
                  id={id}
                  className="field"
                  value={text}
                  onChange={(e) => setText(e.target.value)}
                />
              )}
            </Field>
          </div>
          <Button type="submit" kind="primary" disabled={live.state !== "open"}>
            Send
          </Button>
          <Button disabled={!running} onClick={() => live.session?.cancel()}>
            Cancel
          </Button>
        </form>
      </div>
    </Panel>
  );
}

function Measurements({ live }: { live: LiveSnapshot }) {
  const m = live.metrics;
  const series = useMemo(
    () => [
      {
        name: "Processing time",
        color: "var(--baseline)",
        points: live.points.map((p) => ({ x: p.seq, y: p.status === "ok" ? p.ms : null })),
      },
    ],
    [live.points],
  );
  return (
    <>
      <Readouts
        items={[
          { name: "Results per second", value: number(m?.fps, 1), title: "Over the last seconds" },
          {
            name: "Latency p95",
            value: ms(m?.latency["total"]?.p95),
            title: "On the server: from acceptance to completion, including queue wait",
          },
          { name: "Queue wait p95", value: ms(m?.latency["queue"]?.p95) },
          {
            name: "Queue depth",
            value: m ? `${m.queue_depth} / ${m.queue_capacity}` : "–",
          },
          { name: "Dropped", value: m ? percent(m.dropped_ratio) : "–" },
          { name: "Errors", value: m ? percent(m.error_rate) : "–" },
          {
            name: "Round trip",
            value: ms(live.roundTripMs),
            title: "Ping to the server and back, measured on this machine's clock",
          },
          ...(m?.tokens_per_second
            ? [{ name: "Tokens per second", value: number(m.tokens_per_second, 1) }]
            : []),
        ]}
      />
      <Panel title="Processing time per input">
        <LineChart
          label="Processing time per input in milliseconds"
          series={series}
          format={(v) => ms(v)}
          xName="Input"
          height={140}
        />
      </Panel>
    </>
  );
}

function Events({ live }: { live: LiveSnapshot }) {
  const newest = [...live.events].reverse().slice(0, 50);
  return (
    <Panel
      title="Events"
      actions={
        live.session && (
          <a className={linkClass} href={link("console", { session: live.session.id })}>
            Server log
          </a>
        )
      }
    >
      {newest.length === 0 ? (
        <p className="text-soft">Drops, errors, and connection changes are listed here.</p>
      ) : (
        // eslint-disable-next-line jsx-a11y/no-noninteractive-tabindex
        <ol className="num max-h-40 overflow-y-auto text-xs" tabIndex={0} aria-label="Events">
          {newest.map((event) => (
            <li key={event.id} className={event.kind === "error" ? "text-bad" : "text-soft"}>
              {new Date(event.at).toLocaleTimeString("en-GB")} {event.kind}
              {event.seq !== undefined && ` #${event.seq}`} {event.text}
            </li>
          ))}
        </ol>
      )}
    </Panel>
  );
}
