/**
 * Experiment 3: do cosine, dot product and Euclidean distance rank documents the same way?
 *
 *   npm run exp:ranking
 *
 * Ranks the full corpus for each query with every metric, once on raw vectors and
 * once on normalized vectors, and compares the complete orderings.
 */
import { buildIndex } from '../../src/document-index.ts';
import { embed } from '../../src/embed.ts';
import { rankDocuments } from '../../src/retrieval.ts';
import type { IndexedDocument, Metric } from '../../src/types/retrieval.ts';
import { l2Norm, normalize } from '../../src/vector.ts';
import { f4, readJson, table, writeReport } from './lib.ts';

interface Query {
  id: string;
  query: string;
  relevant: string;
}

const METRICS: Metric[] = ['cosine', 'dot', 'euclidean'];

/**
 * Kendall's tau between two orderings of the same ids: 1 = identical order,
 * -1 = reversed. Counts pairs of items ordered the same way minus pairs ordered differently.
 */
function kendallTau(orderA: string[], orderB: string[]): number {
  const positionInB = new Map(orderB.map((id, i) => [id, i]));
  let concordant = 0;
  let discordant = 0;
  for (let i = 0; i < orderA.length; i++) {
    for (let j = i + 1; j < orderA.length; j++) {
      if (positionInB.get(orderA[i])! < positionInB.get(orderA[j])!) concordant++;
      else discordant++;
    }
  }
  return (concordant - discordant) / (concordant + discordant);
}

const queries = await readJson<Query[]>('data/experiments/retrieval-queries.json');
const index = await buildIndex();
const rawDocs = index.documents;
const unitDocs: IndexedDocument[] = rawDocs.map((d) => ({ ...d, vector: normalize(d.vector) }));
const queryVectors = (await embed(queries.map((q) => q.query), 'query')).vectors;

const order = (vector: readonly number[], docs: IndexedDocument[], metric: Metric) =>
  rankDocuments(vector, docs, docs.length, metric).map((r) => r.id);

const results = queries.map((q, i) => {
  const raw = queryVectors[i];
  const unit = normalize(raw);
  const orders = {
    raw: Object.fromEntries(METRICS.map((m) => [m, order(raw, rawDocs, m)])) as Record<Metric, string[]>,
    normalized: Object.fromEntries(METRICS.map((m) => [m, order(unit, unitDocs, m)])) as Record<Metric, string[]>,
  };
  const compare = (set: 'raw' | 'normalized', other: Metric) => ({
    identical: orders[set].cosine.join() === orders[set][other].join(),
    kendallTau: kendallTau(orders[set].cosine, orders[set][other]),
    top1Agrees: orders[set].cosine[0] === orders[set][other][0],
  });
  return {
    id: q.id,
    query: q.query,
    queryNorm: l2Norm(raw),
    orders,
    agreementWithCosine: {
      raw: { dot: compare('raw', 'dot'), euclidean: compare('raw', 'euclidean') },
      normalized: { dot: compare('normalized', 'dot'), euclidean: compare('normalized', 'euclidean') },
    },
  };
});

const docNorms = rawDocs.map((d) => ({ id: d.id, norm: l2Norm(d.vector) })).sort((a, b) => b.norm - a.norm);
const yesNo = (b: boolean) => (b ? 'yes' : 'NO');

await writeReport({
  name: '03-ranking-equivalence',
  title: 'Experiment 3: ranking equivalence across metrics',
  researchQuestion: 'Do cosine similarity, dot product and Euclidean distance produce the same document rankings, on raw and on normalized vectors?',
  command: 'npm run exp:ranking',
  data: { documentNorms: docNorms, queries: results },
  markdown: [
    `## Agreement with the cosine ranking (all ${rawDocs.length} documents)`,
    '',
    'Kendall\'s tau: 1 means the full ordering is identical to cosine\'s, lower values mean more pairs swapped.',
    '',
    table(
      ['Query', 'Raw: dot identical', 'Raw: dot τ', 'Raw: Euclid identical', 'Raw: Euclid τ', 'Normalized: dot identical', 'Normalized: Euclid identical'],
      results.map((r) => {
        const a = r.agreementWithCosine;
        return [r.id, yesNo(a.raw.dot.identical), f4(a.raw.dot.kendallTau), yesNo(a.raw.euclidean.identical), f4(a.raw.euclidean.kendallTau), yesNo(a.normalized.dot.identical), yesNo(a.normalized.euclidean.identical)];
      }),
    ),
    '',
    '## Top 3 per metric on raw vectors',
    '',
    table(
      ['Query', 'Cosine', 'Dot', 'Euclidean'],
      results.map((r) => [r.id, r.orders.raw.cosine.slice(0, 3).join(', '), r.orders.raw.dot.slice(0, 3).join(', '), r.orders.raw.euclidean.slice(0, 3).join(', ')]),
    ),
    '',
    '## Raw document vector magnitudes',
    '',
    table(['Document', '‖v‖'], docNorms.map((d) => [d.id, f4(d.norm)])),
  ],
});
