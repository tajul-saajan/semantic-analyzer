export interface ModelIdentity {
  id: string;
  revision: string;
  dtype: string;
  pooling: string;
  /** Version of the inference library (transformers.js), which also shapes the vectors. */
  library: string;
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
