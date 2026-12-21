/** Small timing helpers shared by scripts/compare.ts and the latency experiment. */

export function median(values: readonly number[]): number {
  if (values.length === 0) throw new Error('median of an empty list');
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
}

/**
 * Mean time per call in microseconds.
 *
 * One similarity call takes microseconds, too short to time reliably on its own, so time
 * many calls and divide. A first pass warms up the JIT compiler and is discarded.
 */
export function microsecondsPerCall(fn: () => number, iterations = 10_000): number {
  let sink = 0;
  for (let i = 0; i < 1_000; i++) sink += fn();
  const start = process.hrtime.bigint();
  for (let i = 0; i < iterations; i++) sink += fn();
  const elapsedNs = Number(process.hrtime.bigint() - start);
  // Using the results keeps the engine from optimising the loop away.
  if (Number.isNaN(sink)) throw new Error('similarity function returned NaN');
  return elapsedNs / iterations / 1_000;
}
