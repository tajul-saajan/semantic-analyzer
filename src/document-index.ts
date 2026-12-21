/**
 * Indexing-time path: read documents → embed the ones not already cached → keep vectors.
 * Used by both scripts/index-documents.ts and scripts/search.ts, so a search never runs
 * against vectors for out-of-date text.
 */
import { readFile } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';
import { cacheKey, embedWithCache, pruneCache, readCache, writeCache } from './cache.ts';
import { embed, TRANSFORMERS_VERSION } from './embed.ts';
import { MODEL } from './model.ts';
import type { Embedder, ModelIdentity } from './types/cache.ts';
import type { DocumentIndex, SourceDocument } from './types/retrieval.ts';

export const DOCUMENTS_PATH = fileURLToPath(new URL('../data/documents.json', import.meta.url));
export const CACHE_PATH = fileURLToPath(new URL('../.cache/embeddings.json', import.meta.url));

export interface BuildIndexOptions {
  documentsPath?: string;
  cachePath?: string;
  /** Defaults to the real model. Tests pass a fake so they run without it. */
  embedder?: Embedder;
  model?: ModelIdentity;
}

const embedPassages: Embedder = async (texts) => (await embed(texts, 'passage')).vectors;

export async function buildIndex({
  documentsPath = DOCUMENTS_PATH,
  cachePath = CACHE_PATH,
  embedder = embedPassages,
  model = { ...MODEL, library: TRANSFORMERS_VERSION },
}: BuildIndexOptions = {}): Promise<DocumentIndex> {
  const sources = JSON.parse(await readFile(documentsPath, 'utf8')) as SourceDocument[];
  const duplicateId = sources.find((doc, i) => sources.findIndex((other) => other.id === doc.id) !== i);
  if (duplicateId) throw new Error(`duplicate document id: ${duplicateId.id}`);

  const texts = sources.map((doc) => doc.text);
  const keys = texts.map((text) => cacheKey(model, MODEL.prefixes.passage, text));

  const cache = await readCache(cachePath);
  let embeddingMs = 0;
  const { vectors, hits, misses } = await embedWithCache(texts, keys, cache, async (missing) => {
    const start = performance.now();
    const fresh = await embedder(missing);
    embeddingMs = performance.now() - start;
    return fresh;
  });
  // Rewrite the file only if something was added or stale entries need pruning.
  if (misses > 0 || Object.keys(cache.entries).length !== new Set(keys).size) {
    await writeCache(cachePath, pruneCache(cache, keys));
  }

  return {
    documents: sources.map((doc, i) => ({ id: doc.id, text: doc.text, vector: vectors[i] })),
    cacheHits: hits,
    cacheMisses: misses,
    embeddingMs,
  };
}
