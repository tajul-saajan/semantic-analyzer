/**
 * A deliberately naive lexical baseline: score = fraction of the query's distinct
 * content words that appear verbatim in the document. No stemming, no synonyms,
 * no TF-IDF or BM25. It exists to show where exact matching beats embeddings and
 * where it fails, not to be a good search engine.
 */
import type { SearchResult, SourceDocument } from './types/retrieval.ts';

/** Very common English words that carry little meaning on their own. */
const STOPWORDS = new Set(
  (
    'a an and are as at be but by can do does for from has have how i if in into is it its ' +
    'me my no not of on or so that the their them then there these they this to was we what ' +
    'when where which while who why will with you your our us should would could get got'
  ).split(' '),
);

/**
 * Lowercased runs of letters, combining marks, digits and underscores.
 * Keeps identifiers like ERR_AUTH_401 whole; \p{M} keeps Bengali vowel signs attached to their word.
 */
export function tokenize(text: string): string[] {
  return text.toLowerCase().match(/[\p{L}\p{M}\p{N}_]+/gu) ?? [];
}

export function contentTokens(text: string): Set<string> {
  return new Set(tokenize(text).filter((token) => !STOPWORDS.has(token)));
}

export function keywordScore(query: string, document: string): number {
  const queryTokens = contentTokens(query);
  if (queryTokens.size === 0) return 0;
  const documentTokens = contentTokens(document);
  let matched = 0;
  for (const token of queryTokens) {
    if (documentTokens.has(token)) matched++;
  }
  return matched / queryTokens.size;
}

export function rankByKeyword(query: string, documents: readonly SourceDocument[], k: number): SearchResult[] {
  if (!Number.isInteger(k) || k < 1) {
    throw new Error(`k must be a positive integer, got ${k}`);
  }
  return documents
    .map((doc) => ({ id: doc.id, text: doc.text, score: keywordScore(query, doc.text) }))
    .sort((a, b) => b.score - a.score || a.id.localeCompare(b.id))
    .slice(0, k)
    .map((result, i) => ({ rank: i + 1, ...result }));
}

/**
 * Content words two texts share, exactly or by a common prefix (a crude stand-in for
 * stemming, so "retrying" and "retries" count as shared). Used to verify that a query
 * really has no lexical overlap with the document it is meant to find. A 4-character
 * prefix over-reports (e.g. "return"/"retry"), which is the safe direction for that check.
 */
export function sharedTerms(a: string, b: string, prefixLength = 4): { exact: string[]; prefix: string[] } {
  const tokensA = [...contentTokens(a)];
  const tokensB = contentTokens(b);
  const exact = tokensA.filter((token) => tokensB.has(token));
  const prefix = tokensA.filter(
    (token) =>
      !tokensB.has(token) &&
      token.length >= prefixLength &&
      [...tokensB].some((other) => other.length >= prefixLength && other.slice(0, prefixLength) === token.slice(0, prefixLength)),
  );
  return { exact, prefix };
}
