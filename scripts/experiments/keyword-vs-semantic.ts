/**
 * Experiment 6: when is exact keyword matching preferable to semantic retrieval?
 *
 *   npm run exp:keyword
 *
 * A small runbook corpus of error codes, function names and an incident id. Queries are
 * mostly exact identifiers, plus two paraphrase controls where keywords should struggle.
 * Each query is ranked by embedding cosine similarity and by the naive keyword scorer.
 */
import { embed } from '../../src/embed.ts';
import { keywordScore } from '../../src/keyword.ts';
import type { SourceDocument } from '../../src/types/retrieval.ts';
import { cosineSimilarity } from '../../src/vector.ts';
import { f4, readJson, table, writeReport } from './lib.ts';

interface KeywordInput {
  documents: SourceDocument[];
  queries: { query: string; relevant: string; kind: string }[];
}

const input = await readJson<KeywordInput>('data/experiments/keyword-lookup.json');
const docVectors = (await embed(input.documents.map((d) => d.text), 'passage')).vectors;
const queryVectors = (await embed(input.queries.map((q) => q.query), 'query')).vectors;

/**
 * Rank = 1 + number of documents scoring strictly higher. Ties are reported rather than
 * broken arbitrarily, because the keyword scorer often gives many documents the same score.
 */
function rankOf(scores: number[], index: number) {
  const target = scores[index];
  return {
    rank: 1 + scores.filter((s) => s > target).length,
    tiedWith: scores.filter((s, i) => i !== index && s === target).length,
  };
}

const results = input.queries.map((q, qi) => {
  const relevantIndex = input.documents.findIndex((d) => d.id === q.relevant);
  const semantic = docVectors.map((v) => cosineSimilarity(queryVectors[qi], v));
  const keyword = input.documents.map((d) => keywordScore(q.query, d.text));
  const best = (scores: number[]) => {
    const i = scores.indexOf(Math.max(...scores));
    return { id: input.documents[i].id, score: scores[i] };
  };
  const runnerUp = Math.max(...semantic.filter((_, i) => i !== relevantIndex));
  return {
    ...q,
    semantic: { ...rankOf(semantic, relevantIndex), score: semantic[relevantIndex], top: best(semantic), marginOverBestOther: semantic[relevantIndex] - runnerUp, scores: Object.fromEntries(input.documents.map((d, i) => [d.id, semantic[i]])) },
    keyword: { ...rankOf(keyword, relevantIndex), score: keyword[relevantIndex], top: best(keyword), scores: Object.fromEntries(input.documents.map((d, i) => [d.id, keyword[i]])) },
  };
});

const rankCell = (r: { rank: number; tiedWith: number }) => (r.tiedWith ? `${r.rank} (tied with ${r.tiedWith})` : String(r.rank));

await writeReport({
  name: '06-keyword-vs-semantic',
  title: 'Experiment 6: exact keyword matching vs semantic retrieval',
  researchQuestion: 'For exact identifiers (error codes, function names, ticket ids), does semantic retrieval find the right document as reliably as exact keyword matching, and where does keyword matching fail?',
  command: 'npm run exp:keyword',
  data: results,
  markdown: [
    `Corpus: ${input.documents.length} runbook snippets in \`data/experiments/keyword-lookup.json\`. Ranks are for the intended document.`,
    '',
    table(
      ['Query', 'Kind', 'Intended', 'Semantic rank', 'Semantic score', 'Margin over best other', 'Semantic top-1', 'Keyword rank', 'Keyword top-1'],
      results.map((r) => [r.query, r.kind, r.relevant, rankCell(r.semantic), f4(r.semantic.score), f4(r.semantic.marginOverBestOther), r.semantic.top.id, rankCell(r.keyword), r.keyword.top.score > 0 ? r.keyword.top.id : '(no match)']),
    ),
    '',
    'Margin = intended document\'s cosine minus the highest cosine among the other documents; negative means another document scored higher.',
  ],
});
