import type { Media } from "@streamlens/client";

/** Samples in [-1, 1] of audio as the server sends it: 16-bit little-endian. */
export function samplesOf({ data }: Media): Float32Array<ArrayBuffer> {
  const view = new DataView(data.buffer, data.byteOffset, data.byteLength);
  const samples = new Float32Array(Math.floor(view.byteLength / 2));
  for (let i = 0; i < samples.length; i++) samples[i] = view.getInt16(i * 2, true) / 32768;
  return samples;
}

/** Quietest level that is told apart from silence. */
export const FLOOR_DB = -120;

/** Loudness relative to the loudest possible signal. */
export function decibels(samples: Float32Array): number {
  let sum = 0;
  for (const sample of samples) sum += sample * sample;
  const rms = Math.sqrt(sum / Math.max(1, samples.length));
  return Math.max(FLOOR_DB, 20 * Math.log10(rms));
}

/** Working microphones pick up some noise even in a quiet room; this is less. */
const SILENCE_DB = -80;

/** Whether a microphone has delivered nothing for a while, given one level per chunk. */
export const isSilent = (levels: number[], chunks = 20): boolean =>
  levels.length >= chunks && levels.slice(-chunks).every((level) => level < SILENCE_DB);
