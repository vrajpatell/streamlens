import type { ConnectOptions } from "@streamlens/client";
import { useEffect, useMemo, useRef, useState } from "react";
import { LineChart } from "../components/charts";
import { Loudness, MediaCanvas, Value, useAudioPlayer } from "../components/payload";
import {
  Button,
  Check,
  Empty,
  ErrorNote,
  Field,
  Panel,
  Page,
  Readouts,
  Scroll,
  Status,
  linkClass,
  type Tone,
} from "../components/ui";
import type { ServerInfo, StreamInfo } from "../generated/api";
import { api } from "../lib/api";
import { isSilent } from "../lib/audio";
import {
  captureCamera,
  captureMicrophone,
  explainMediaError,
  listMicrophones,
  openCamera,
  sendVideo,
  showPreview,
  type Capture,
  type Microphone,
} from "../lib/capture";
import type { Pace } from "../lib/flow";
import { ms, number, percent } from "../lib/format";
import { asError, useLoad } from "../lib/hooks";
import {
  agreement,
  LiveRun,
  newestShared,
  useLiveRun,
  type LiveEvent,
  type LiveSnapshot,
} from "../lib/live";
import { link, useRoute } from "../lib/router";

type Source = "device" | "synthetic" | "video" | "session" | "manual";

const FAMILY: Record<string, string> = {
  webcam: "image",
  image: "image",
  video: "image",
  microphone: "audio",
  audio: "audio",
};
const family = (input: string): string => FAMILY[input] ?? input;

const SOURCES: Record<string, Source[]> = {
  image: ["synthetic", "device", "video", "session"],
  audio: ["synthetic", "device", "session"],
  text: ["manual", "session"],
  json: ["manual", "session"],
  tensor: ["session"],
};

function sourceName(source: Source, input: string): string {
  if (source === "device") return family(input) === "audio" ? "Microphone" : "Camera";
  if (source === "video") return "Video file";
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
  /** Send smaller images over a slow connection. */
  shrink: boolean;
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
    width: 640,
    dim: false,
    shrink: true,
  });
  const [record, setRecord] = useState(false);
  const [consent, setConsent] = useState(false);
  const [name, setName] = useState("");
  const [play, setPlay] = useState(false);
  const [problem, setProblem] = useState<Error>();
  const [paused, setPaused] = useState(false);
  const [preview, setPreview] = useState<HTMLVideoElement>();
  const [video, setVideo] = useState<File>();
  const [microphones, setMicrophones] = useState<Microphone[]>([]);
  const [microphone, setMicrophone] = useState("");
  const [microphoneName, setMicrophoneName] = useState("");
  const [pace, setPace] = useState<Pace>();
  const [rivalName, setRivalName] = useState("");
  const [run] = useState(() => new LiveRun());
  const [rivalRun] = useState(() => new LiveRun());
  const capture = useRef<Capture | undefined>(undefined);
  const live = useLiveRun(run);
  const rivalLive = useLiveRun(rivalRun);
  const others = info.streams.filter(
    (s) => s.name !== stream.name && family(s.input) === kind && s.output === stream.output,
  );
  const canCompare = source !== "manual" && stream.output !== "audio" && others.length > 0;
  const rival = canCompare ? others.find((s) => s.name === rivalName) : undefined;
  const running = isRunning(live) || isRunning(rivalLive);
  const [starting, setStarting] = useState(false);
  const active = running || starting;
  const lanes: Lane[] = [{ stream, live }, ...(rival ? [{ stream: rival, live: rivalLive }] : [])];
  const playChunk = useAudioPlayer(play && active);

  useEffect(() => {
    if (active) return; // also reached when the server ends the sessions
    capture.current?.stop();
    capture.current = undefined;
  }, [active]);
  useEffect(
    () => () => {
      capture.current?.stop();
      void run.stop();
      void rivalRun.stop();
    },
    [run, rivalRun],
  );
  useEffect(() => {
    const { session } = live;
    if (!session || stream.output !== "audio") return;
    return session.on("prediction", (event) => {
      const rate = (event.payload as { sample_rate?: number } | null)?.sample_rate;
      if (event.media && rate) playChunk(event.media, rate);
    });
  }, [live, stream.output, playChunk]);

  const usesMicrophone = source === "device" && kind === "audio";
  useEffect(() => {
    if (!usesMicrophone) return;
    let current = true;
    const refresh = async (): Promise<void> => {
      const found = await listMicrophones();
      if (current) setMicrophones(found);
    };
    void refresh();
    const media = navigator.mediaDevices as MediaDevices | undefined;
    const onChange = (): void => void refresh();
    media?.addEventListener("devicechange", onChange);
    return () => {
      current = false;
      media?.removeEventListener("devicechange", onChange);
    };
  }, [usesMicrophone, active]); // starting may be what makes the names available

  const stop = async (): Promise<void> => {
    await Promise.all([run.stop(), rivalRun.stop()]);
  };
  const start = async (): Promise<void> => {
    setStarting(true);
    try {
      await begin();
    } finally {
      setStarting(false);
    }
  };
  const begin = async (): Promise<void> => {
    setProblem(undefined);
    setPaused(false);
    setPreview(undefined);
    setPace(undefined);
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
        // Every frame of a file is wanted, and a file can wait.
        backpressure: source === "video" ? "block" : settings.backpressure,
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
    const now = new Date().toISOString().slice(0, 16);
    const connect = (target: LiveRun, to: string): ReturnType<LiveRun["start"]> => {
      const title = name.trim() ? `${name.trim()}${rival ? ` / ${to}` : ""}` : `${to} ${now}`;
      return target.start({
        ...options,
        stream: to,
        ...(record && {
          record: {
            name: title,
            consent: source === "device" || source === "video" ? consent : true,
          },
        }),
      });
    };
    await rivalRun.reset();
    const opened = await Promise.all([
      connect(run, stream.name),
      ...(rival ? [connect(rivalRun, rival.name)] : []),
    ]);
    const sessions = opened.filter((s) => s !== undefined);
    if (sessions.length < opened.length) {
      for (const track of camera?.getTracks() ?? []) track.stop();
      await stop(); // one of two runs alone would not be the comparison that was asked for
      return;
    }
    if (source !== "device" && source !== "video") return;
    try {
      let started: Capture;
      if (source === "video") {
        if (!video) return;
        const file = await sendVideo(sessions, video, settings);
        file.finished
          .then(() => Promise.all([run.finish(), rivalRun.finish()]))
          .catch((error: unknown) => {
            setProblem(asError(error));
            void stop();
          });
        started = file;
      } else if (camera) {
        // Waiting for the model must not look like a slow connection.
        const shrink = settings.shrink && settings.backpressure !== "block";
        started = await captureCamera(sessions, camera, { ...settings, shrink, onPace: setPace });
      } else {
        const opened = await captureMicrophone(sessions, {
          device: microphone,
          echoCancellation: stream.output === "audio" && play,
          onChunk: (samples) => run.hear(samples),
          onPace: setPace,
        });
        setMicrophoneName(opened.name);
        started = opened;
      }
      if (sessions.every((s) => s.state === "closed")) {
        // They ended while the device was starting, so nothing else would switch it off.
        started.stop();
        return;
      }
      capture.current = started;
      setPreview(started.preview);
    } catch (error) {
      const device = kind === "audio" ? "microphone" : "camera";
      setProblem(source === "video" ? asError(error) : explainMediaError(error, device));
      await stop();
    }
  };
  const set = (changes: Partial<Settings>): void => setSettings((old) => ({ ...old, ...changes }));
  const blocked = (source === "session" && !recorded) || (source === "video" && !video);

  return (
    <Page
      title="Playground"
      intro={stream.description || "Run a stream on live input and watch what it does."}
    >
      <ErrorNote error={problem ?? live.error ?? rivalLive.error} />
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
            {usesMicrophone && microphones.length > 0 && (
              <Field label="Microphone">
                {(id) => (
                  <select
                    id={id}
                    className="field"
                    value={microphone}
                    disabled={active}
                    onChange={(e) => setMicrophone(e.target.value)}
                  >
                    <option value="">Chosen by the browser</option>
                    {microphones.map((m) => (
                      <option key={m.id} value={m.id}>
                        {m.name}
                      </option>
                    ))}
                  </select>
                )}
              </Field>
            )}
            {source === "session" && (
              <RecordedPicker
                kind={kind}
                value={recorded}
                disabled={active}
                onChange={setRecorded}
              />
            )}
            {source === "video" && (
              <Field
                label="File"
                hint="Your browser opens the file and sends every frame, as fast as the model takes them."
              >
                {(id) => (
                  <input
                    id={id}
                    type="file"
                    accept="video/*"
                    className="field"
                    disabled={active}
                    onChange={(e) => setVideo(e.target.files?.[0])}
                  />
                )}
              </Field>
            )}
            {canCompare && (
              <Field
                label="Compare with"
                hint={
                  rival &&
                  "Both get the same inputs and share this machine, so each is slower than alone."
                }
              >
                {(id) => (
                  <select
                    id={id}
                    className="field"
                    value={rival?.name ?? ""}
                    disabled={active}
                    onChange={(e) => {
                      setRivalName(e.target.value);
                      void rivalRun.reset(); // its results belong to the stream chosen before
                    }}
                  >
                    <option value="">Nothing</option>
                    {others.map((s) => (
                      <option key={s.name}>{s.name}</option>
                    ))}
                  </select>
                )}
              </Field>
            )}
            {kind === "image" && source !== "session" && (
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
                {(source === "device" || source === "video") && kind === "image" && (
                  <Field label="Largest image width">
                    {(id) => (
                      <input
                        id={id}
                        type="number"
                        min={64}
                        max={3840}
                        required
                        className="field num"
                        value={settings.width}
                        disabled={active}
                        onChange={(e) => set({ width: e.target.valueAsNumber })}
                      />
                    )}
                  </Field>
                )}
                {source === "device" && kind === "image" && (
                  <Check
                    label="Send smaller images if the connection is slow"
                    checked={settings.shrink}
                    disabled={active}
                    onChange={(shrink) => set({ shrink })}
                  />
                )}
                <Field label="When the queue is full">
                  {(id) => (
                    <select
                      id={id}
                      className="field"
                      value={source === "video" ? "block" : settings.backpressure}
                      disabled={active || source === "video"}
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
                    {(source === "device" || source === "video") && (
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
                  <Button kind="primary" className="flex-1" onClick={() => void stop()}>
                    Stop
                  </Button>
                  <Button
                    disabled={lanes.every((lane) => lane.live.state !== "open")}
                    onClick={() => {
                      for (const { live } of lanes) {
                        if (live.state === "closed") continue;
                        if (paused) live.session?.resume();
                        else live.session?.pause();
                      }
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
          <StateLine lanes={lanes} paused={paused} />
          {active && pace && <SlowConnection pace={pace} fps={settings.fps} />}
          {active && usesMicrophone && isSilent(live.levels) && (
            <p role="status" className="text-warn">
              {microphoneName || "The microphone"} delivers only silence. Check that it is not
              muted, also in the system settings, or stop and choose another one under Setup.
            </p>
          )}
          {source === "manual" ? (
            <Conversation live={live} run={run} kind={kind} />
          ) : (
            <Panes
              lanes={lanes}
              kind={kind}
              preview={running ? preview : undefined}
              heard={usesMicrophone ? microphoneName : "Generated or recorded audio"}
            />
          )}
          <Measurements lanes={lanes} />
          <Events lanes={lanes} />
        </div>
      </div>
    </Page>
  );
}

/** A stream and its live run. The second one, if any, gets the same inputs as the first. */
interface Lane {
  stream: StreamInfo;
  live: LiveSnapshot;
}

const isRunning = ({ state }: LiveSnapshot): boolean => state !== "idle" && state !== "closed";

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

function StateLine({ lanes, paused }: { lanes: Lane[]; paused: boolean }) {
  // The run that is furthest from being finished describes both.
  const live =
    lanes.find((l) => l.live.state !== "open" && isRunning(l.live))?.live ??
    lanes.find((l) => isRunning(l.live))?.live ??
    lanes[0]?.live;
  if (!live) return null;
  const [tone, text] = STATES[live.state];
  const ready = live.session?.ready;
  const recorded = lanes.flatMap((l) => l.live.ended?.recorded_session_id ?? []);
  const [baseline, candidate] = recorded;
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
      {baseline && !isRunning(live) && (
        <a
          className={linkClass}
          href={candidate ? link("replay", { baseline, candidate }) : link(`sessions/${baseline}`)}
        >
          {candidate ? "Compare both recordings frame by frame" : "Open the recorded session"}
        </a>
      )}
    </div>
  );
}

/** Says what a connection leaves out, which no server-side number shows. */
function SlowConnection({ pace: { sent, wanted, width }, fps }: { pace: Pace; fps: number }) {
  if (sent >= wanted * 0.8) return null;
  const share = sent / wanted;
  return (
    <p role="status" className="text-warn">
      {width === undefined
        ? `Slow connection: ${percent(1 - share)} of the audio is left out.`
        : `Slow connection: about ${number(share * fps, 1)} of ${number(fps)} frames per second are sent, ${number(width)} pixels wide.`}
    </p>
  );
}

function Panes({
  lanes,
  kind,
  preview,
  heard,
}: {
  lanes: Lane[];
  kind: string;
  preview: HTMLVideoElement | undefined;
  /** Where audio comes from. */
  heard: string;
}) {
  const input = lanes[0]?.live;
  // Runs of the same source are some inputs apart; side by side, both show the same one.
  const shared = lanes.length > 1 ? newestShared(lanes.map((l) => l.live.recent)) : undefined;
  const at = <T extends { seq: number }>(recent: T[], latest: T | undefined): T | undefined =>
    shared === undefined ? latest : (recent.find((p) => p.seq === shared) ?? latest);
  const frame = input && at(input.inputs, input.input)?.media;
  return (
    <div className={`grid gap-3 ${lanes.length > 1 ? "lg:grid-cols-3" : "xl:grid-cols-2"}`}>
      <Panel title="Input">
        {preview ? (
          <Preview video={preview} />
        ) : kind === "audio" && input && input.levels.length > 0 ? (
          <Loudness levels={input.levels} name={heard} />
        ) : frame?.type.startsWith("image/") ? (
          <MediaCanvas media={frame} label="Current input frame" />
        ) : (
          <Empty>
            {kind === "audio" && input?.state === "open"
              ? "Listening."
              : "Press Start to send input to the stream."}
          </Empty>
        )}
      </Panel>
      {lanes.map(({ stream, live }) => {
        const prediction = at(live.recent, live.prediction);
        return (
          <Panel key={stream.name} title={lanes.length > 1 ? stream.name : "Output"}>
            {prediction ? (
              <div className="flex flex-col gap-3">
                {prediction.media?.type.startsWith("image/") && (
                  <MediaCanvas media={prediction.media} label="Annotated output frame" />
                )}
                {stream.output !== "image" && stream.output !== "audio" && (
                  <Value value={prediction.payload} />
                )}
                {stream.output === "audio" && <p>Audio chunk {number(prediction.seq)} received.</p>}
              </div>
            ) : (
              <Empty>Results appear here.</Empty>
            )}
          </Panel>
        );
      })}
    </div>
  );
}

/** The element that frames are taken from, so what it shows is what the stream gets. */
function Preview({ video }: { video: HTMLVideoElement }) {
  const holder = useRef<HTMLDivElement>(null);
  useEffect(() => (holder.current ? showPreview(holder.current, video) : undefined), [video]);
  return <div ref={holder} />;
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

const COLORS = ["var(--baseline)", "var(--candidate)"];

function Measurements({ lanes }: { lanes: Lane[] }) {
  const series = useMemo(
    () =>
      lanes.map(({ stream, live }, index) => ({
        name: lanes.length > 1 ? stream.name : "Processing time",
        color: COLORS[index] ?? "",
        points: live.points.map((p) => ({ x: p.seq, y: p.status === "ok" ? p.ms : null })),
      })),
    [lanes],
  );
  const [first, second] = lanes;
  return (
    <>
      {first && second ? <Versus first={first} second={second} /> : first && <Numbers {...first} />}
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

function Numbers({ live }: Lane) {
  const m = live.metrics;
  return (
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
  );
}

/** Two runs on the same inputs. */
function Versus({ first, second }: { first: Lane; second: Lane }) {
  const { same, both } = agreement(first.live.points, second.live.points);
  const compared = first.stream.output === "predictions" ? "labels" : "answer";
  const rows: [string, (m: NonNullable<LiveSnapshot["metrics"]>) => string][] = [
    ["Results per second", (m) => number(m.fps, 1)],
    ["Inference p50", (m) => ms(m.latency["inference"]?.p50)],
    ["Latency p95", (m) => ms(m.latency["total"]?.p95)],
    ["Dropped", (m) => percent(m.dropped_ratio)],
    ["Errors", (m) => percent(m.error_rate)],
  ];
  return (
    <Panel title="Side by side">
      <div className="flex flex-col gap-2">
        {first.stream.output !== "image" && (
          <p>
            {both === 0
              ? "No input has been answered by both streams yet."
              : `Same ${compared} on ${number(same)} of the last ${number(both)} inputs that both answered (${percent(same / both)}).`}
          </p>
        )}
        <Scroll label="Measurements of both streams">
          <table className="grid-table">
            <thead>
              <tr>
                <th scope="col">Measurement</th>
                <th scope="col">{first.stream.name}</th>
                <th scope="col">{second.stream.name}</th>
              </tr>
            </thead>
            <tbody>
              {rows.map(([title, read]) => (
                <tr key={title}>
                  <th scope="row">{title}</th>
                  {[first, second].map(({ stream, live }) => (
                    <td key={stream.name} className="num">
                      {live.metrics ? read(live.metrics) : "–"}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </Scroll>
      </div>
    </Panel>
  );
}

function Events({ lanes }: { lanes: Lane[] }) {
  const newest: (LiveEvent & { stream: string })[] = lanes
    .flatMap(({ stream, live }) => live.events.map((e) => ({ ...e, stream: stream.name })))
    .sort((a, b) => b.at - a.at || b.id - a.id)
    .slice(0, 50);
  const session = lanes[0]?.live.session;
  return (
    <Panel
      title="Events"
      actions={
        session && (
          <a
            className={linkClass}
            href={link("console", lanes.length > 1 ? {} : { session: session.id })}
          >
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
            <li
              key={`${event.stream} ${event.id}`}
              className={event.kind === "error" ? "text-bad" : "text-soft"}
            >
              {new Date(event.at).toLocaleTimeString("en-GB")}{" "}
              {lanes.length > 1 && `${event.stream}: `}
              {event.kind}
              {event.seq !== undefined && ` #${event.seq}`} {event.text}
            </li>
          ))}
        </ol>
      )}
    </Panel>
  );
}
