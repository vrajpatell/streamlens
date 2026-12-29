export interface PredictionItem {
  label: string;
  score?: number | null;
  box?: unknown;
}

export function isPredictions(value: unknown): value is PredictionItem[] {
  return (
    Array.isArray(value) && value.every((v) => typeof v === "object" && v !== null && "label" in v)
  );
}

/** The corners of a box, given as `{xmin, ymin, xmax, ymax}` or as four numbers. */
export function boxOf({ box }: PredictionItem): [number, number, number, number] | undefined {
  if (typeof box !== "object" || box === null) return undefined;
  const { xmin, ymin, xmax, ymax } = box as Record<string, unknown>;
  const corners = Array.isArray(box) ? (box as unknown[]) : [xmin, ymin, xmax, ymax];
  const valid = corners.length === 4 && corners.every((v) => typeof v === "number");
  return valid ? (corners as [number, number, number, number]) : undefined;
}
