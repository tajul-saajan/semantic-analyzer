import type { Vector } from './vector.ts';

export type Metric = 'cosine' | 'dot' | 'euclidean';

/** A document as written in data/documents.json. */
export interface SourceDocument {
  id: string;
  text: string;
}

export interface IndexedDocument extends SourceDocument {
  vector: Vector;
}

export interface SearchResult {
  rank: number;
  id: string;
  text: string;
  /** Similarity for cosine and dot (higher is closer); distance for euclidean (lower is closer). */
  score: number;
}

export interface DocumentIndex {
  documents: IndexedDocument[];
  cacheHits: number;
  cacheMisses: number;
  /** Time spent embedding cache misses (0 when everything was cached). */
  embeddingMs: number;
}
