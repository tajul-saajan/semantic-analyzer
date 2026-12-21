/**
 * Compare two texts: embed both, then report every metric on raw and normalized vectors.
 *
 *   npm run compare -- "Reduce database latency" "Make SQL queries faster"
 *
 * Both texts get the "query: " prefix, which the E5 model card advises for symmetric
 * similarity tasks (see src/model.ts).
 */
import { embed, loadModel } from '../src/embed.ts';
import { MODEL } from '../src/model.ts';
import type { Vector } from '../src/types/vector.ts';
import { cosineSimilarity, dot, euclideanDistance, l2Norm, normalize } from '../src/vector.ts';

const WARM_RUNS = 5;
const SIMILARITY_ITERATIONS = 10_000;

const [textA, textB, ...rest] = process.argv.slice(2);
if (textA === undefined || textB === undefined || rest.length > 0) {
  console.error('usage: npm run compare -- "<text A>" "<text B>"');
  process.exit(1);
}

function median(values: number[]): number {
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
}

/**
 * One similarity call takes microseconds, below a single timer reading's useful resolution,
 * so time many calls and divide. The first pass warms up the JIT and is discarded.
 */
function timePerCall(fn: () => number): number {
  let sink = 0;
  for (let i = 0; i < 1_000; i++) sink += fn();
  const start = process.hrtime.bigint();
  for (let i = 0; i < SIMILARITY_ITERATIONS; i++) sink += fn();
  const elapsedNs = Number(process.hrtime.bigint() - start);
  if (Number.isNaN(sink)) throw new Error('unreachable: keeps the loop from being optimised away');
  return elapsedNs / SIMILARITY_ITERATIONS / 1_000; // microseconds
}

const { loadMs } = await loadModel();
const first = await embed([textA, textB], 'query');
const warm: number[] = [];
for (let i = 0; i < WARM_RUNS; i++) {
  warm.push((await embed([textA, textB], 'query')).inferenceMs);
}

const [rawA, rawB] = first.vectors;
const [unitA, unitB] = [normalize(rawA), normalize(rawB)];

const metrics = (a: Vector, b: Vector) => ({
  cosine: cosineSimilarity(a, b),
  dot: dot(a, b),
  euclidean: euclideanDistance(a, b),
});
const raw = metrics(rawA, rawB);
const unit = metrics(unitA, unitB);

const fmt = (n: number) => n.toFixed(6);
const ms = (n: number) => `${n.toFixed(1)} ms`;
const us = (n: number) => `${n.toFixed(2)} µs`;

console.log(`
Text A: ${JSON.stringify(textA)}  (${first.tokenCounts[0]} tokens${first.truncated[0] ? ', TRUNCATED' : ''})
Text B: ${JSON.stringify(textB)}  (${first.tokenCounts[1]} tokens${first.truncated[1] ? ', TRUNCATED' : ''})

Model:       ${MODEL.id} @ ${MODEL.revision.slice(0, 10)} (${MODEL.dtype}, ${MODEL.pooling} pooling)
Dimensions:  ${rawA.length}

                     raw vectors      normalized vectors
Magnitude A          ${fmt(l2Norm(rawA)).padEnd(17)}${fmt(l2Norm(unitA))}
Magnitude B          ${fmt(l2Norm(rawB)).padEnd(17)}${fmt(l2Norm(unitB))}
Cosine similarity    ${fmt(raw.cosine).padEnd(17)}${fmt(unit.cosine)}
Dot product          ${fmt(raw.dot).padEnd(17)}${fmt(unit.dot)}
Euclidean distance   ${fmt(raw.euclidean).padEnd(17)}${fmt(unit.euclidean)}

Latency
  Model load (cold start)       ${ms(loadMs)}${loadMs > 30_000 ? '  (likely includes the first-run download)' : ''}
  First inference, 2 texts      ${ms(first.inferenceMs)}
  Warm inference, 2 texts       ${ms(median(warm))}  (median of ${WARM_RUNS})
  Cosine similarity, per call   ${us(timePerCall(() => cosineSimilarity(rawA, rawB)))}  (mean of ${SIMILARITY_ITERATIONS})
  Dot product, per call         ${us(timePerCall(() => dot(unitA, unitB)))}
  Euclidean distance, per call  ${us(timePerCall(() => euclideanDistance(rawA, rawB)))}
`);
