/**
 * Experiment 2: what does normalization change, and what does it leave alone?
 *
 *   npm run exp:normalization
 *
 * Uses the pairs from Experiment 1. Also checks numerically, on real 384-dimension
 * vectors, the identity ‖u − v‖² = 2 − 2·cos(u, v) for unit vectors u, v.
 */
import { embed } from '../../src/embed.ts';
import { cosineSimilarity, dot, euclideanDistance, l2Norm, normalize } from '../../src/vector.ts';
import { f4, readJson, table, writeReport } from './lib.ts';

interface Pair {
  category: string;
  a: string;
  b: string;
}

const pairs = await readJson<Pair[]>('data/experiments/pairs.json');

const results = [];
for (const pair of pairs) {
  const [rawA, rawB] = (await embed([pair.a, pair.b], 'query')).vectors;
  const [unitA, unitB] = [normalize(rawA), normalize(rawB)];
  const unitCosine = cosineSimilarity(unitA, unitB);
  const unitEuclidean = euclideanDistance(unitA, unitB);
  results.push({
    category: pair.category,
    norms: { rawA: l2Norm(rawA), rawB: l2Norm(rawB), unitA: l2Norm(unitA), unitB: l2Norm(unitB) },
    cosine: { raw: cosineSimilarity(rawA, rawB), normalized: unitCosine },
    dot: { raw: dot(rawA, rawB), normalized: dot(unitA, unitB) },
    euclidean: { raw: euclideanDistance(rawA, rawB), normalized: unitEuclidean },
    identity: {
      squaredDistance: unitEuclidean ** 2,
      twoMinusTwoCosine: 2 - 2 * unitCosine,
      absoluteError: Math.abs(unitEuclidean ** 2 - (2 - 2 * unitCosine)),
    },
    /** For unit vectors, dot should equal cosine. */
    dotMinusCosineNormalized: dot(unitA, unitB) - unitCosine,
  });
}

const allNorms = results.flatMap((r) => [r.norms.rawA, r.norms.rawB]);
const sci = (n: number) => n.toExponential(2);

await writeReport({
  name: '02-normalization',
  title: 'Experiment 2: effect of normalization on each metric',
  researchQuestion: 'Does normalizing embedding vectors change cosine similarity, dot product and Euclidean distance, and do the unit-vector identities hold on real embeddings?',
  command: 'npm run exp:normalization',
  data: { pairs: results, rawNormRange: { min: Math.min(...allNorms), max: Math.max(...allNorms) } },
  markdown: [
    '## Before and after normalization',
    '',
    table(
      ['Category', '‖A‖ raw', '‖B‖ raw', 'Cosine raw', 'Cosine norm.', 'Dot raw', 'Dot norm.', 'Euclid raw', 'Euclid norm.'],
      results.map((r) => [
        r.category,
        f4(r.norms.rawA),
        f4(r.norms.rawB),
        f4(r.cosine.raw),
        f4(r.cosine.normalized),
        f4(r.dot.raw),
        f4(r.dot.normalized),
        f4(r.euclidean.raw),
        f4(r.euclidean.normalized),
      ]),
    ),
    '',
    `Raw vector magnitudes ranged from ${f4(Math.min(...allNorms))} to ${f4(Math.max(...allNorms))}.`,
    '',
    '## Unit-vector identities (floating-point residuals)',
    '',
    table(
      ['Category', '‖u − v‖²', '2 − 2·cos', '|difference|', 'dot − cos (unit)'],
      results.map((r) => [r.category, f4(r.identity.squaredDistance), f4(r.identity.twoMinusTwoCosine), sci(r.identity.absoluteError), sci(r.dotMinusCosineNormalized)]),
    ),
  ],
});
