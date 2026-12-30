/** How a capture gets through the connection. */
export interface Pace {
  /** Inputs that were sent, of those that should have been, over the last seconds. */
  sent: number;
  wanted: number;
  /** Width of the images that are sent now. */
  width?: number;
}

/**
 * Limits how many inputs are on their way at once. Without a limit, everything that a slow
 * connection cannot carry waits in buffers, and results describe an ever older past.
 *
 * The limit rises while inputs arrive about as fast as the fastest one did, and falls when they
 * take longer, which means that they wait for each other.
 */
export class Flow {
  #limit = 2;
  #waiting = 0;
  #fastest = Infinity;

  /** Inputs that the server has not confirmed. */
  get waiting(): number {
    return this.#waiting;
  }

  get free(): boolean {
    return this.#waiting < this.#limit;
  }

  /** Count an input until `arrival` settles. */
  async track(arrival: Promise<unknown>): Promise<void> {
    const start = performance.now();
    this.#waiting++;
    const full = !this.free;
    try {
      await arrival;
      this.#adjust(performance.now() - start, full);
    } catch {
      // The connection was lost, so nothing is on its way anymore.
    } finally {
      this.#waiting--;
    }
  }

  #adjust(ms: number, full: boolean): void {
    // An input that had the connection for itself shows how fast it is now.
    this.#fastest = this.#limit === 1 ? ms : Math.min(this.#fastest, ms);
    if (ms > this.#fastest * 1.5 + 50) this.#limit = Math.max(1, this.#limit - 1);
    else if (full) this.#limit = Math.min(32, this.#limit + 1);
  }
}

/** Counts attempts to send, and reports once per `period`. */
export class PaceMeter {
  #sent = 0;
  #wanted = 0;
  #since = performance.now();

  constructor(
    private readonly report: (pace: Pace) => void,
    private readonly period = 2000,
  ) {}

  count(sent: boolean): void {
    this.#wanted++;
    if (sent) this.#sent++;
    const now = performance.now();
    if (now - this.#since < this.period) return;
    this.report({ sent: this.#sent, wanted: this.#wanted });
    this.#sent = 0;
    this.#wanted = 0;
    this.#since = now;
  }
}

/** Images are not made smaller than this. */
const SMALLEST = 320;

/** Width at which about all wanted images fit through a connection that carried only some. */
export function narrower(width: number, { sent, wanted }: Pace): number {
  if (sent >= wanted * 0.8 || width <= SMALLEST) return width;
  // The size of an image grows with its area.
  return Math.max(SMALLEST, Math.round(width * Math.sqrt(Math.max(sent, 1) / wanted)));
}
