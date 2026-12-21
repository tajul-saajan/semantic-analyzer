/**
 * Indexing-time path: read documents → embed the ones not already cached → keep vectors.
 * Used by both scripts/index-documents.ts and scripts/search.ts, so a search never runs
 * against vectors for out-of-date text.
 */
import { readFile } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';
import { cacheKey, embedWithCache, pruneCache, readCache, writeCache } from './cache.ts';
import { embed } from './embed.ts';
import { MODEL } from './model.ts';
import type { DocumentIndex, SourceDocument } from './types/retrieval.ts';

export const DOCUMENTS_PATH = fileURLToPath(new URL('../data/documents.json', import.meta.url));
export const CACHE_PATH = fileURLToPath(new URL('../.cache/embeddings.json', import.meta.url));

export async function buildIndex(documentsPath = DOCUMENTS_PATH, cachePath = CACHE_PATH): Promise<DocumentIndex> {
  const sources = JSON.parse(await readFile(documentsPath, 'utf8')) as SourceDocument[];
  const texts = sources.map((doc) => doc.text);
  const keys = texts.map((text) => cacheKey(MODEL, MODEL.prefixes.passage, text));

  const cache = await readCache(cachePath);
  let embeddingMs = 0;
  const { vectors, hits, misses } = await embedWithCache(texts, keys, cache, async (missing) => {
    const batch = await embed(missing, 'passage');
    embeddingMs = batch.inferenceMs;
    return batch.vectors;
  });
  if (misses > 0 || Object.keys(cache.entries).length !== keys.length) {
    await writeCache(cachePath, pruneCache(cache, keys));
  }

  return {
    documents: sources.map((doc, i) => ({ id: doc.id, text: doc.text, vector: vectors[i] })),
    cacheHits: hits,
    cacheMisses: misses,
    embeddingMs,
  };
}
