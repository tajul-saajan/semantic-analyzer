/**
 * Brute-force (exact) nearest-neighbour search: score the query against every
 * document, sort, keep the top K. O(N·d) to score N documents of d dimensions,
 * plus O(N log N) to sort. No index structure, no approximation.
 */
import type { IndexedDocument, Metric, SearchResult } from './types/retrieval.ts';
import type { Vector } from './types/vector.ts';
import { cosineSimilarity, dot, euclideanDistance } from './vector.ts';

const scorers: Record<Metric, (a: Vector, b: Vector) => number> = {
  cosine: cosineSimilarity,
  dot,
  euclidean: euclideanDistance,
};

export function rankDocuments(
  query: Vector,
  documents: readonly IndexedDocument[],
  k: number,
  metric: Metric = 'cosine',
): SearchResult[] {
  if (!Number.isInteger(k) || k < 1) {
    throw new Error(`k must be a positive integer, got ${k}`);
  }
  const score = scorers[metric];
  const scored = documents.map((doc) => ({ id: doc.id, text: doc.text, score: score(query, doc.vector) }));

  const closerFirst = metric === 'euclidean' ? (a: number, b: number) => a - b : (a: number, b: number) => b - a;
  // Ties are broken by id so the ranking is deterministic.
  scored.sort((a, b) => closerFirst(a.score, b.score) || a.id.localeCompare(b.id));

  return scored.slice(0, k).map((result, i) => ({ rank: i + 1, ...result }));
}
