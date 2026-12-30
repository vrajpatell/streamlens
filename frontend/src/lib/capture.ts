import { ServerError, type Session } from "@streamlens/client";
import { base } from "./api";
import { Flow, narrower, PaceMeter, type Pace } from "./flow";

export interface Capture {
  stop: () => void;
  /** Shows what is sent; undefined for a microphone. */
  preview?: HTMLVideoElement;
}

/** Turn a browser permission failure into advice. */
export function explainMediaError(error: unknown, device: string): Error {
  const name = error instanceof DOMException ? error.name : "";
  if (name === "NotAllowedError") {
    return new Error(
      `Access to the ${device} was denied. Allow it in the browser's site settings.`,
    );
  }
  if (name === "NotFoundError") return new Error(`No ${device} was found.`);
  if (name === "NotReadableError") return new Error(`Another application is using the ${device}.`);
  if (name === "OverconstrainedError") return new Error(`The chosen ${device} is not connected.`);
  return error instanceof Error ? error : new Error(String(error));
}

function devices(): MediaDevices {
  // Undefined outside of secure contexts, whatever the type declaration says.
  const media = navigator.mediaDevices as MediaDevices | undefined;
  if (!media) throw new Error("Browsers allow camera and microphone only on localhost or HTTPS.");
  return media;
}

export async function openCamera(width: number): Promise<MediaStream> {
  return devices().getUserMedia({ video: { width: { ideal: width } }, audio: false });
}

function createVideo(): HTMLVideoElement {
  const video = document.createElement("video");
  video.muted = true;
  video.playsInline = true;
  return video;
}

/** Encodes what a video element shows as JPEG, at most `width` pixels wide. */
function grabber(video: HTMLVideoElement, width: number, quality: number) {
  const canvas = document.createElement("canvas");
  const context = canvas.getContext("2d");
  return (): Promise<Blob | null> => {
    const scale = Math.min(1, width / video.videoWidth);
    canvas.width = Math.round(video.videoWidth * scale);
    canvas.height = Math.round(video.videoHeight * scale);
    context?.drawImage(video, 0, 0, canvas.width, canvas.height);
    return new Promise((resolve) => canvas.toBlob(resolve, "image/jpeg", quality));
  };
}

/**
 * Send camera frames at `fps`, skipping frames while a connection is behind. Several sessions
 * get exactly the same frames under the same numbers. With `shrink`, images get smaller until the
 * connection carries most of them.
 */
export async function captureCamera(
  sessions: Session[],
  stream: MediaStream,
  {
    fps,
    width,
    shrink,
    onPace,
  }: { fps: number; width: number; shrink: boolean; onPace: (pace: Pace) => void },
): Promise<Capture> {
  const video = createVideo();
  video.srcObject = stream;
  await video.play();
  // The camera may offer less than was asked for.
  let current = Math.min(width, video.videoWidth || width);
  let grab = grabber(video, current, 0.8);
  let encoding = false;
  const flows = new Map(sessions.map((session) => [session, new Flow()]));
  let settled = false;
  const meter = new PaceMeter((pace) => {
    // The first seconds show how the connection is explored, not what it carries.
    if (shrink && settled) {
      const next = narrower(current, pace);
      if (next !== current) grab = grabber(video, (current = next), 0.8);
    }
    if (settled) onPace({ ...pace, width: current });
    settled = true;
  });
  const send = async (): Promise<void> => {
    const open = sessions.filter((s) => s.state === "open");
    if (encoding || open.length === 0) return;
    const ready = open.every((s) => s.pendingInputs === 0 && flows.get(s)?.free);
    meter.count(ready);
    if (!ready) return;
    const timestamp = performance.now();
    encoding = true;
    const blob = await grab();
    encoding = false;
    if (!blob) return;
    for (const session of sessions) {
      if (session.state === "closed") continue;
      const arrival = session.sendImage(blob, { timestamp }).then(() => session.ping());
      void flows.get(session)?.track(arrival);
    }
  };
  const timer = setInterval(() => void send(), 1000 / fps);
  return {
    preview: video,
    stop: () => {
      clearInterval(timer);
      video.srcObject = null;
      for (const track of stream.getTracks()) track.stop();
    },
  };
}

const event = (video: HTMLVideoElement, name: string): Promise<void> =>
  new Promise((resolve, reject) => {
    const settle = (): void => {
      video.removeEventListener(name, settle);
      video.removeEventListener("error", settle);
      if (video.error) reject(new Error(video.error.message || "The video cannot be decoded."));
      else resolve();
    };
    video.addEventListener(name, settle);
    video.addEventListener("error", settle);
  });

/** Resolves once at most `limit` inputs of a session wait for their results. */
function pace(session: Session, limit: number) {
  let sent = -1;
  let done = -1;
  let wake = (): void => undefined;
  const settle = (seq: number | undefined): void => {
    if (seq !== undefined) done = Math.max(done, seq);
    wake();
  };
  const unsubscribe = [
    session.on("prediction", (e) => settle(e.seq)),
    session.on("dropped", (e) => settle(e.seq)),
    session.on("error", (e) => settle(e instanceof ServerError ? e.seq : undefined)),
    session.on("closed", () => settle(undefined)),
  ];
  return {
    send: async (image: Blob): Promise<void> => {
      while (session.state !== "closed" && sent - done >= limit) {
        await new Promise<void>((resolve) => (wake = resolve));
      }
      if (session.state === "closed") return;
      sent = await session.sendImage(image).catch(() => sent); // the session just ended
    },
    stop: () => {
      for (const off of unsubscribe) off();
      wake();
    },
  };
}

/**
 * Send a video file frame by frame, `fps` per second of video, as fast as the slowest session
 * takes them. No frame is skipped, so that every run gets the same inputs. The browser decodes
 * the file; only the frames reach the server.
 */
export async function sendVideo(
  sessions: Session[],
  file: File,
  { fps, width }: { fps: number; width: number },
): Promise<Capture & { finished: Promise<void> }> {
  const video = createVideo();
  const source = URL.createObjectURL(file);
  const seek = async (time: number): Promise<void> => {
    const seeked = event(video, "seeked");
    video.currentTime = time;
    await seeked;
  };
  try {
    const loaded = event(video, "loadeddata");
    video.preload = "auto";
    video.src = source;
    await loaded;
    // Recordings made by browsers do not say how long they are until the end was read.
    if (!Number.isFinite(video.duration)) await seek(Number.MAX_SAFE_INTEGER);
    if (!video.videoWidth) throw new Error("The file has no picture.");
  } catch (error) {
    URL.revokeObjectURL(source);
    const reason = error instanceof Error ? ` (${error.message})` : "";
    throw new Error(
      `This browser cannot read ${file.name}${reason}. MP4 with H.264 and WebM work in most browsers.`,
    );
  }
  const duration = Number.isFinite(video.duration) ? video.duration : video.currentTime;
  const grab = grabber(video, width, 0.9);
  const lanes = sessions.map((session) => pace(session, 4));
  let stopped = false;
  const over = (): boolean => stopped || sessions.every((s) => s.state === "closed");
  const run = async (): Promise<void> => {
    for (let index = 0; !over(); index++) {
      // The middle of the interval, so that rounding never selects the frame before.
      const time = (index + 0.5) / fps;
      if (index > 0 && time >= duration) break;
      await seek(index === 0 ? Math.min(time, duration / 2) : time);
      const image = await grab();
      if (image && !over()) await Promise.all(lanes.map((lane) => lane.send(image)));
    }
  };
  const stop = (): void => {
    stopped = true;
    for (const lane of lanes) lane.stop();
    URL.revokeObjectURL(source);
  };
  const finished = run().catch((error: unknown) => {
    if (!over()) throw error; // stopping takes the file away, which may interrupt a search
  });
  return { preview: video, stop, finished };
}

/** Show the video that frames are taken from. Returns a function that removes it. */
export function showPreview(holder: HTMLElement, video: HTMLVideoElement): () => void {
  video.className = "mx-auto block max-h-[55vh] w-full max-w-[640px] object-contain";
  video.setAttribute("aria-label", video.srcObject ? "Camera preview" : "Video preview");
  holder.replaceChildren(video);
  // Moving an element pauses it. A file is never played, only searched.
  if (video.srcObject) video.play().catch(() => undefined);
  return () => video.remove();
}

/** Chunks of audio that may be on their way before new ones are left out. */
const MAX_AUDIO_DELAY = 20;

/** Send microphone audio in chunks of `chunkMs`; several sessions get the same chunks. */
export async function captureMicrophone(
  sessions: Session[],
  {
    device,
    echoCancellation,
    onChunk,
    onPace,
    chunkMs = 100,
  }: {
    /** Identifier of the microphone; empty for the browser's choice. */
    device: string;
    echoCancellation: boolean;
    onChunk: (samples: Float32Array) => void;
    onPace: (pace: Pace) => void;
    chunkMs?: number;
  },
): Promise<Capture & { name: string }> {
  const stream = await devices().getUserMedia({
    audio: {
      ...(device && { deviceId: { exact: device } }),
      // Made for calls: they silence everything but speech and level out how loud it is.
      noiseSuppression: false,
      autoGainControl: false,
      echoCancellation,
    },
  });
  const context = new AudioContext();
  const stop = (): void => {
    for (const track of stream.getTracks()) track.stop();
    void context.close();
  };
  try {
    await context.audioWorklet.addModule(`${base()}/recorder-worklet.js`);
  } catch (error) {
    stop();
    throw error;
  }
  const chunkSize = Math.round((context.sampleRate * chunkMs) / 1000);
  const recorder = new AudioWorkletNode(context, "streamlens-recorder", {
    numberOfOutputs: 0,
    channelCount: 1,
    channelCountMode: "explicit",
    processorOptions: { chunkSize },
  });
  const flows = new Map(sessions.map((session) => [session, new Flow()]));
  const meter = new PaceMeter(onPace);
  recorder.port.onmessage = (event: MessageEvent<Float32Array>) => {
    onChunk(event.data);
    const open = sessions.filter((s) => s.state === "open");
    if (open.length === 0) return;
    const ready = open.every((s) => (flows.get(s)?.waiting ?? 0) < MAX_AUDIO_DELAY);
    meter.count(ready);
    if (!ready) return;
    for (const session of open) {
      try {
        session.sendAudio(event.data, context.sampleRate);
      } catch {
        continue; // the session is ending
      }
      void flows.get(session)?.track(session.ping());
    }
  };
  context.createMediaStreamSource(stream).connect(recorder);
  return {
    name: stream.getAudioTracks()[0]?.label ?? "",
    stop: () => {
      recorder.port.onmessage = null;
      stop();
    },
  };
}

export interface Microphone {
  id: string;
  name: string;
}

/** Microphones to choose from. Browsers name them only after access was allowed once. */
export async function listMicrophones(): Promise<Microphone[]> {
  const media = navigator.mediaDevices as MediaDevices | undefined;
  const found = (await media?.enumerateDevices().catch(() => [])) ?? [];
  return found
    .filter((d) => d.kind === "audioinput" && d.deviceId && d.deviceId !== "default" && d.label)
    .map((d) => ({ id: d.deviceId, name: d.label }));
}
