/**
 * Query-time path: embed the query, score it against every document, print the top K.
 *
 *   npm run search -- "why do my requests get rejected under load?"
 *   npm run search -- "..." --k 5 --metric dot
 *
 * The document index is refreshed first (from cache), so results never use stale vectors.
 */
import { parseArgs } from 'node:util';
import { buildIndex } from '../src/document-index.ts';
import { embed, loadModel } from '../src/embed.ts';
import { rankDocuments } from '../src/retrieval.ts';
import type { Metric } from '../src/types/retrieval.ts';

const METRICS: Metric[] = ['cosine', 'dot', 'euclidean'];

const { values, positionals } = parseArgs({
  allowPositionals: true,
  options: {
    k: { type: 'string', default: '3' },
    metric: { type: 'string', default: 'cosine' },
  },
});
const query = positionals.join(' ').trim();
const k = Number(values.k);
const metric = values.metric as Metric;
if (!query || !Number.isInteger(k) || k < 1 || !METRICS.includes(metric)) {
  console.error(`usage: npm run search -- "<query>" [--k <positive integer>] [--metric ${METRICS.join('|')}]`);
  process.exit(1);
}

const index = await buildIndex();
const { loadMs } = await loadModel();
const queryEmbedding = await embed([query], 'query');

const rankStart = performance.now();
const results = rankDocuments(queryEmbedding.vectors[0], index.documents, k, metric);
const rankMs = performance.now() - rankStart;

console.log(`\nQuery: ${JSON.stringify(query)}\nMetric: ${metric}${metric === 'euclidean' ? ' (lower is closer)' : ' (higher is closer)'}\n`);
for (const r of results) {
  console.log(`#${r.rank}  ${r.score.toFixed(4)}  [${r.id}]\n    ${r.text}\n`);
}
console.log(`Index:   ${index.documents.length} documents (${index.cacheHits} cached, ${index.cacheMisses} embedded now)
Latency: model load ${loadMs.toFixed(1)} ms · query embedding ${queryEmbedding.inferenceMs.toFixed(1)} ms · scoring + sort ${rankMs.toFixed(3)} ms
`);
