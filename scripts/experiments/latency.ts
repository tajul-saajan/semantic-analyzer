/**
 * Experiment 8: where does the time go?
 *
 *   npm run exp:latency
 *
 * Separates three costs that are easy to conflate:
 *   cold start    - a fresh process importing the library and loading the model (5 processes)
 *   warm inference - embedding text once the model is in memory (20 runs per batch size)
 *   similarity    - comparing vectors that already exist (microseconds per call)
 *
 * The model must already be downloaded; a download would dominate the cold start.
 * Latency depends on the machine and on whatever else it is doing: compare runs on the
 * same machine, and read the spread (min/max), not just the median.
 */
import { execFileSync } from 'node:child_process';
import { mkdtemp, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { embed, loadModel } from '../../src/embed.ts';
import { median } from '../../src/timing.ts';
import type { SourceDocument } from '../../src/types/retrieval.ts';
import { readJson, table, writeReport } from './lib.ts';

const COLD_RUNS = 5;
const WARM_RUNS = 20;
const WARM_UP_RUNS = 3;
const BATCH_SIZES = [1, 8, 14];
const SIMILARITY_REPEATS = 5; // set in similarity-probe.ts; repeated here for the report

const stats = (values: number[]) => ({ median: median(values), min: Math.min(...values), max: Math.max(...values), runs: values });
const ms = (n: number) => n.toFixed(1);

// Cold start, each in a fresh process.
const probe = fileURLToPath(new URL('./cold-start-probe.ts', import.meta.url));
const coldRuns = Array.from({ length: COLD_RUNS }, () => {
  const output = execFileSync(process.execPath, ['--import', 'tsx', probe], { encoding: 'utf8' });
  return JSON.parse(output.trim().split('\n').at(-1)!) as { processStartToScript: number; importMs: number; loadMs: number; firstInferenceMs: number };
});
const cold = {
  importMs: stats(coldRuns.map((r) => r.importMs)),
  loadMs: stats(coldRuns.map((r) => r.loadMs)),
  firstInferenceMs: stats(coldRuns.map((r) => r.firstInferenceMs)),
};

// Warm inference, in this process.
const documents = await readJson<SourceDocument[]>('data/documents.json');
await loadModel();
for (let i = 0; i < WARM_UP_RUNS; i++) await embed([documents[0].text], 'passage');

const warm = [];
for (const size of BATCH_SIZES) {
  const texts = documents.slice(0, size).map((d) => d.text);
  const runs: number[] = [];
  for (let i = 0; i < WARM_RUNS; i++) runs.push((await embed(texts, 'passage')).inferenceMs);
  warm.push({ batchSize: size, ...stats(runs), medianPerText: median(runs) / size });
}

// Similarity on real vectors, each operation timed in its own fresh process (see similarity-probe.ts).
const vectors = (await embed(documents.map((d) => d.text), 'passage')).vectors;
const workDir = await mkdtemp(join(tmpdir(), 'latency-'));
const vectorsPath = join(workDir, 'vectors.json');
await writeFile(vectorsPath, JSON.stringify(vectors));
const similarityProbe = fileURLToPath(new URL('./similarity-probe.ts', import.meta.url));
type ProbeResult = { median: number; min: number; max: number; runs: number[] };
const timeOperation = (operation: string): ProbeResult => {
  const output = execFileSync(process.execPath, ['--import', 'tsx', similarityProbe, operation, vectorsPath], { encoding: 'utf8' });
  return JSON.parse(output.trim().split('\n').at(-1)!) as ProbeResult;
};
const similarity = {
  cosineRaw: timeOperation('cosineRaw'),
  dotNormalized: timeOperation('dotNormalized'),
  euclideanRaw: timeOperation('euclideanRaw'),
  bruteForceTop3Over14Documents: timeOperation('bruteForceTop3'),
};
await rm(workDir, { recursive: true });

const us = (s: { median: number; min: number; max: number }) => [s.median.toFixed(2), s.min.toFixed(2), s.max.toFixed(2)];

await writeReport({
  name: '08-latency',
  title: 'Experiment 8: cold start, warm inference and similarity latency',
  researchQuestion: 'How long do model loading, embedding generation and similarity calculation each take, and how do they compare?',
  command: 'npm run exp:latency',
  data: { cold, warm, similarity, settings: { COLD_RUNS, WARM_RUNS, WARM_UP_RUNS, BATCH_SIZES, SIMILARITY_REPEATS } },
  markdown: [
    `## Cold start (${COLD_RUNS} fresh processes, model already downloaded)`,
    '',
    table(
      ['Stage', 'Median ms', 'Min ms', 'Max ms'],
      [
        ['Import transformers.js + project code', ms(cold.importMs.median), ms(cold.importMs.min), ms(cold.importMs.max)],
        ['Load model into memory', ms(cold.loadMs.median), ms(cold.loadMs.min), ms(cold.loadMs.max)],
        ['First inference (1 short text)', ms(cold.firstInferenceMs.median), ms(cold.firstInferenceMs.min), ms(cold.firstInferenceMs.max)],
      ],
    ),
    '',
    `## Warm inference (${WARM_RUNS} runs per batch size after ${WARM_UP_RUNS} warm-up runs)`,
    '',
    table(
      ['Batch size', 'Median ms', 'Min ms', 'Max ms', 'Median ms per text'],
      warm.map((w) => [w.batchSize, ms(w.median), ms(w.min), ms(w.max), ms(w.medianPerText)]),
    ),
    '',
    `## Similarity on existing vectors (µs per call; median, min, max of ${SIMILARITY_REPEATS} repeats of 10,000 calls)`,
    '',
    'Each operation is timed in its own fresh process. Timing several in one process biased the results by measurement order.',
    '',
    table(
      ['Operation', 'Median µs', 'Min µs', 'Max µs'],
      [
        ['Cosine similarity (raw vectors)', ...us(similarity.cosineRaw)],
        ['Dot product (normalized vectors)', ...us(similarity.dotNormalized)],
        ['Euclidean distance (raw vectors)', ...us(similarity.euclideanRaw)],
        ['Brute-force top-3 over 14 documents', ...us(similarity.bruteForceTop3Over14Documents)],
      ],
    ),
  ],
});
