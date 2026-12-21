/**
 * Experiment 5: how does a document that covers two unrelated topics behave in search?
 *
 *   npm run exp:mixed-topic
 *
 * Concatenates pairs of corpus documents into one "merged" document, adds it to the
 * corpus (originals kept), and for queries about each topic compares the merged
 * document's score and rank with the single-topic original's.
 */
import { buildIndex } from '../../src/document-index.ts';
import { embed } from '../../src/embed.ts';
import { rankDocuments } from '../../src/retrieval.ts';
import type { IndexedDocument } from '../../src/types/retrieval.ts';
import { cosineSimilarity } from '../../src/vector.ts';
import { f4, readJson, table, writeReport } from './lib.ts';

interface MixedTopicInput {
  merges: { id: string; parts: string[] }[];
  queries: { query: string; topic: string }[];
}

const input = await readJson<MixedTopicInput>('data/experiments/mixed-topic.json');
const index = await buildIndex();
const byId = new Map(index.documents.map((d) => [d.id, d]));

const mergedTexts = input.merges.map((m) => m.parts.map((id) => byId.get(id)!.text).join(' '));
const mergedVectors = (await embed(mergedTexts, 'passage')).vectors;
const merged: IndexedDocument[] = input.merges.map((m, i) => ({ id: m.id, text: mergedTexts[i], vector: mergedVectors[i] }));
const corpus = [...index.documents, ...merged];

const queryVectors = (await embed(input.queries.map((q) => q.query), 'query')).vectors;

const results = input.queries.map((q, i) => {
  const mergedDoc = merged.find((m) => input.merges.find((x) => x.id === m.id)!.parts.includes(q.topic))!;
  const original = byId.get(q.topic)!;
  const ranking = rankDocuments(queryVectors[i], corpus, corpus.length);
  const rankOf = (id: string) => ranking.findIndex((r) => r.id === id) + 1;
  return {
    query: q.query,
    topic: q.topic,
    mergedId: mergedDoc.id,
    cosine: { original: cosineSimilarity(queryVectors[i], original.vector), merged: cosineSimilarity(queryVectors[i], mergedDoc.vector) },
    rank: { original: rankOf(original.id), merged: rankOf(mergedDoc.id) },
    top3: ranking.slice(0, 3).map((r) => ({ id: r.id, score: r.score })),
  };
});

await writeReport({
  name: '05-mixed-topic',
  title: 'Experiment 5: documents that mix unrelated topics',
  researchQuestion: 'How does semantic search behave when a document contains multiple unrelated concepts?',
  command: 'npm run exp:mixed-topic',
  data: { merges: input.merges, results },
  markdown: [
    `Corpus: the ${index.documents.length} original documents plus ${merged.length} merged documents (${corpus.length} total).`,
    '',
    table(
      ['Query', 'Topic', 'Cosine: original', 'Cosine: merged', 'Rank: original', 'Rank: merged'],
      results.map((r) => [r.query, r.topic, f4(r.cosine.original), f4(r.cosine.merged), r.rank.original, r.rank.merged]),
    ),
    '',
    '## Top 3 per query',
    '',
    table(['Query', 'Top 3 (cosine)'], results.map((r) => [r.query, r.top3.map((t) => `${t.id} (${f4(t.score)})`).join(', ')])),
  ],
});
