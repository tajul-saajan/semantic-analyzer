/**
 * Experiment 1: how similar does the model consider each controlled pair of texts?
 *
 *   npm run exp:pairs
 *
 * Each pair is embedded as one batch with the "query: " prefix (symmetric task).
 * Vectors are saved in the JSON so every number can be recomputed independently.
 */
import { embed } from '../../src/embed.ts';
import { cosineSimilarity, dot, euclideanDistance, l2Norm, normalize } from '../../src/vector.ts';
import { f4, f6, readJson, table, writeReport } from './lib.ts';

interface Pair {
  category: string;
  a: string;
  b: string;
}

const pairs = await readJson<Pair[]>('data/experiments/pairs.json');

const results = [];
for (const pair of pairs) {
  const { vectors, tokenCounts } = await embed([pair.a, pair.b], 'query');
  const [rawA, rawB] = vectors;
  const [unitA, unitB] = [normalize(rawA), normalize(rawB)];
  results.push({
    ...pair,
    tokens: { a: tokenCounts[0], b: tokenCounts[1] },
    raw: {
      normA: l2Norm(rawA),
      normB: l2Norm(rawB),
      cosine: cosineSimilarity(rawA, rawB),
      dot: dot(rawA, rawB),
      euclidean: euclideanDistance(rawA, rawB),
    },
    normalized: {
      cosine: cosineSimilarity(unitA, unitB),
      dot: dot(unitA, unitB),
      euclidean: euclideanDistance(unitA, unitB),
    },
    vectors: { a: rawA, b: rawB },
  });
}

const sortedByCosine = [...results].sort((x, y) => y.raw.cosine - x.raw.cosine);

await writeReport({
  name: '01-pairs',
  title: 'Experiment 1: controlled text pairs',
  researchQuestion: 'How similar does the model consider pairs that are identical, related, unrelated, paraphrased, negated, opposite, near-identical identifiers, cross-lingual, abbreviated and ambiguous?',
  command: 'npm run exp:pairs',
  data: results,
  markdown: [
    '## Scores in input order',
    '',
    table(
      ['Category', 'Text A', 'Text B', 'Tokens A/B', 'Cosine', 'Dot (raw)', 'Euclidean (raw)', 'Euclidean (normalized)'],
      results.map((r) => [r.category, r.a, r.b, `${r.tokens.a}/${r.tokens.b}`, f4(r.raw.cosine), f4(r.raw.dot), f4(r.raw.euclidean), f4(r.normalized.euclidean)]),
    ),
    '',
    '## Ordered by cosine similarity',
    '',
    table(['Rank', 'Category', 'Cosine'], sortedByCosine.map((r, i) => [i + 1, r.category, f6(r.raw.cosine)])),
    '',
    'Token counts include the `query: ` prefix and the special start/end tokens.',
  ],
});
