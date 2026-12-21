export interface ModelIdentity {
  id: string;
  revision: string;
  dtype: string;
  pooling: string;
}

export interface CacheFile {
  version: 1;
  /** cache key → embedding vector */
  entries: Record<string, number[]>;
}

export type Embedder = (texts: string[]) => Promise<number[][]>;

export interface CachedEmbeddings {
  vectors: number[][];
  hits: number;
  misses: number;
}
