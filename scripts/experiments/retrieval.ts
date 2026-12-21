/**
 * Experiment 7: can semantic search find documents that share no words with the query?
 *
 *   npm run exp:retrieval
 *
 * Every query is checked first for lexical overlap with its intended document (exact
 * words, and 4-character prefixes as a crude stand-in for stemming). The run refuses
 * to continue if any overlap is found, so "no shared words" is verified, not assumed.
 */
import { buildIndex } from '../../src/document-index.ts';
import { embed } from '../../src/embed.ts';
import { keywordScore, sharedTerms } from '../../src/keyword.ts';
import { rankDocuments } from '../../src/retrieval.ts';
import { f4, readJson, table, writeReport } from './lib.ts';

interface Query {
  id: string;
  query: string;
  relevant: string;
}

const queries = await readJson<Query[]>('data/experiments/retrieval-queries.json');
const index = await buildIndex();

const overlaps = queries.map((q) => {
  const doc = index.documents.find((d) => d.id === q.relevant);
  if (!doc) throw new Error(`${q.id}: unknown document ${q.relevant}`);
  return { id: q.id, ...sharedTerms(q.query, doc.text) };
});
const offending = overlaps.filter((o) => o.exact.length || o.prefix.length);
if (offending.length) {
  throw new Error(`queries share words with their intended document: ${JSON.stringify(offending)}`);
}

const queryVectors = (await embed(queries.map((q) => q.query), 'query')).vectors;

const results = queries.map((q, i) => {
  const ranking = rankDocuments(queryVectors[i], index.documents, index.documents.length);
  const position = ranking.findIndex((r) => r.id === q.relevant);
  return {
    ...q,
    rank: position + 1,
    score: ranking[position].score,
    top3: ranking.slice(0, 3).map((r) => ({ id: r.id, score: r.score })),
    lowestScore: ranking.at(-1)!.score,
    keywordScoreOfRelevant: keywordScore(q.query, index.documents.find((d) => d.id === q.relevant)!.text),
    documentsWithAnyKeywordMatch: index.documents.filter((d) => keywordScore(q.query, d.text) > 0).map((d) => d.id),
  };
});

const hitsAt = (k: number) => results.filter((r) => r.rank <= k).length;
const meanReciprocalRank = results.reduce((sum, r) => sum + 1 / r.rank, 0) / results.length;

await writeReport({
  name: '07-zero-overlap-retrieval',
  title: 'Experiment 7: retrieval without shared words',
  researchQuestion: 'Does semantic search rank the intended document highly when the query shares no words with it?',
  command: 'npm run exp:retrieval',
  data: { overlapCheck: overlaps, results, summary: { queries: results.length, hitsAt1: hitsAt(1), hitsAt3: hitsAt(3), meanReciprocalRank } },
  markdown: [
    `Corpus: ${index.documents.length} documents. Lexical overlap check passed for all ${queries.length} queries.`,
    '',
    table(
      ['Query', 'Intended', 'Rank', 'Cosine', 'Top 3 (cosine)', 'Lowest cosine', 'Docs with any keyword match'],
      results.map((r) => [
        r.query,
        r.relevant,
        r.rank,
        f4(r.score),
        r.top3.map((t) => `${t.id} (${f4(t.score)})`).join(', '),
        f4(r.lowestScore),
        r.documentsWithAnyKeywordMatch.join(', ') || '(none)',
      ]),
    ),
    '',
    `**Summary over ${results.length} queries:** intended document ranked 1st for ${hitsAt(1)}, in the top 3 for ${hitsAt(3)}; mean reciprocal rank ${f4(meanReciprocalRank)}.`,
    '',
    `With ${results.length} hand-written queries over ${index.documents.length} documents, these figures illustrate behaviour; they are not a statistically meaningful quality measurement.`,
  ],
});
