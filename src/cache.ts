/**
 * Content-addressed embedding cache.
 *
 * A vector is only valid for the exact text AND the exact model that produced it.
 * So the key hashes both: changing the text, the prefix, the model id, its revision,
 * its weights precision, its pooling or the inference library version yields a new key,
 * and the stale vector is simply never looked up again. No timestamps, no manual invalidation.
 */
import { createHash } from 'node:crypto';
import { mkdir, readFile, writeFile } from 'node:fs/promises';
import { dirname } from 'node:path';
import type { CachedEmbeddings, CacheFile, Embedder, ModelIdentity } from './types/cache.ts';

export function cacheKey(model: ModelIdentity, prefix: string, text: string): string {
  const material = JSON.stringify({
    model: { id: model.id, revision: model.revision, dtype: model.dtype, pooling: model.pooling, library: model.library },
    prefix,
    text,
  });
  return createHash('sha256').update(material).digest('hex');
}

export function emptyCache(): CacheFile {
  return { version: 1, entries: {} };
}

/** A missing or unreadable cache is not an error: it only means everything is embedded again. */
export async function readCache(path: string): Promise<CacheFile> {
  try {
    const parsed = JSON.parse(await readFile(path, 'utf8')) as CacheFile;
    return parsed.version === 1 && parsed.entries ? parsed : emptyCache();
  } catch {
    return emptyCache();
  }
}

export async function writeCache(path: string, cache: CacheFile): Promise<void> {
  await mkdir(dirname(path), { recursive: true });
  await writeFile(path, JSON.stringify(cache));
}

/**
 * Returns a vector for every text, calling the embedder only for keys not in the cache.
 * New vectors are added to `cache`. Misses are embedded in one batch.
 */
export async function embedWithCache(
  texts: string[],
  keys: string[],
  cache: CacheFile,
  embedder: Embedder,
): Promise<CachedEmbeddings> {
  if (texts.length !== keys.length) {
    throw new Error(`got ${texts.length} texts but ${keys.length} keys`);
  }
  const missIndexes = keys.flatMap((key, i) => (key in cache.entries ? [] : [i]));
  if (missIndexes.length > 0) {
    const fresh = await embedder(missIndexes.map((i) => texts[i]));
    missIndexes.forEach((textIndex, j) => {
      cache.entries[keys[textIndex]] = fresh[j];
    });
  }
  return {
    vectors: keys.map((key) => cache.entries[key]),
    hits: texts.length - missIndexes.length,
    misses: missIndexes.length,
  };
}

/** Drops entries whose key is not in `keep`, so the file holds only vectors for current content. */
export function pruneCache(cache: CacheFile, keep: string[]): CacheFile {
  const entries: Record<string, number[]> = {};
  for (const key of keep) {
    if (key in cache.entries) entries[key] = cache.entries[key];
  }
  return { version: 1, entries };
}
