import type { Session } from "@streamlens/client";
import { base } from "./api";

export interface Capture {
  stop: () => void;
  /** The camera preview; undefined for a microphone. */
  stream?: MediaStream;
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

/** Send camera frames at `fps`, skipping frames while the connection is behind. */
export async function captureCamera(
  session: Session,
  stream: MediaStream,
  { fps, width }: { fps: number; width: number },
): Promise<Capture> {
  const video = document.createElement("video");
  video.muted = true;
  video.playsInline = true;
  video.srcObject = stream;
  await video.play();
  const canvas = document.createElement("canvas");
  const context = canvas.getContext("2d");
  let encoding = false;
  const timer = setInterval(() => {
    if (encoding || session.pendingInputs > 0 || session.state !== "open") return;
    const scale = Math.min(1, width / video.videoWidth);
    canvas.width = Math.round(video.videoWidth * scale);
    canvas.height = Math.round(video.videoHeight * scale);
    context?.drawImage(video, 0, 0, canvas.width, canvas.height);
    const timestamp = performance.now();
    encoding = true;
    canvas.toBlob(
      (blob) => {
        encoding = false;
        if (blob && session.state === "open") {
          session.sendImage(blob, { timestamp }).catch(() => undefined); // the session just ended
        }
      },
      "image/jpeg",
      0.8,
    );
  }, 1000 / fps);
  return {
    stream,
    stop: () => {
      clearInterval(timer);
      video.srcObject = null;
      for (const track of stream.getTracks()) track.stop();
    },
  };
}

/** Send microphone audio in chunks of `chunkMs`. */
export async function captureMicrophone(session: Session, chunkMs = 100): Promise<Capture> {
  const stream = await devices().getUserMedia({ audio: true });
  const context = new AudioContext();
  await context.audioWorklet.addModule(`${base()}/recorder-worklet.js`);
  const chunkSize = Math.round((context.sampleRate * chunkMs) / 1000);
  const recorder = new AudioWorkletNode(context, "streamlens-recorder", {
    numberOfOutputs: 0,
    channelCount: 1,
    channelCountMode: "explicit",
    processorOptions: { chunkSize },
  });
  recorder.port.onmessage = (event: MessageEvent<Float32Array>) => {
    if (session.state === "open") session.sendAudio(event.data, context.sampleRate);
  };
  context.createMediaStreamSource(stream).connect(recorder);
  return {
    stop: () => {
      recorder.port.onmessage = null;
      for (const track of stream.getTracks()) track.stop();
      void context.close();
    },
  };
}
