/**
 * Helper for Experiment 8, not meant to be run directly: times ONE similarity operation in
 * a fresh process and prints the result as JSON on stdout.
 *
 * Why a separate process per operation: when several different functions are timed through
 * the same loop in one process, V8 optimises the loop for the first function and
 * de-optimises it when the next one arrives, so whichever operation is measured first looks
 * about twice as fast. Measured on this project; see docs/04-experiments-and-findings.md.
 *
 * Usage: node --import tsx similarity-probe.ts <operation> <vectors.json>
 */
import { readFileSync } from 'node:fs';
import { rankDocuments } from '../../src/retrieval.ts';
import { median, microsecondsPerCall } from '../../src/timing.ts';
import { cosineSimilarity, dot, euclideanDistance, normalize } from '../../src/vector.ts';

const REPEATS = 5;

const [operation, vectorsPath] = process.argv.slice(2);
const vectors = JSON.parse(readFileSync(vectorsPath, 'utf8')) as number[][];
const [a, b] = vectors;
const [unitA, unitB] = [normalize(a), normalize(b)];
const documents = vectors.map((vector, i) => ({ id: `d${i}`, text: '', vector }));

const operations: Record<string, () => number> = {
  cosineRaw: () => cosineSimilarity(a, b),
  dotNormalized: () => dot(unitA, unitB),
  euclideanRaw: () => euclideanDistance(a, b),
  bruteForceTop3: () => rankDocuments(a, documents, 3).length,
};
const fn = operations[operation];
if (!fn) throw new Error(`unknown operation ${operation}; expected one of ${Object.keys(operations).join(', ')}`);

const runs = Array.from({ length: REPEATS }, () => microsecondsPerCall(fn));
console.log(JSON.stringify({ operation, repeats: REPEATS, median: median(runs), min: Math.min(...runs), max: Math.max(...runs), runs }));
