/**
 * Loads the embedding model and turns text into vectors.
 *
 * Returns the raw (unnormalized) pooled vectors so the effect of
 * normalization can be studied explicitly with src/vector.ts.
 */
import { env, pipeline } from '@huggingface/transformers';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { MODEL, type TextRole } from './model.ts';
import type { EmbeddingBatch, LoadedModel } from './types/embedding.ts';

// Keep downloaded model files inside the repository (git-ignored) so they are easy to find and delete.
env.cacheDir = fileURLToPath(new URL('../.model-cache/', import.meta.url));

/**
 * Installed transformers.js version. The library does tokenization, inference and pooling, so
 * an upgrade can change vectors; that is why it is part of the cache key (src/cache.ts).
 */
export const TRANSFORMERS_VERSION: string = JSON.parse(
  readFileSync(new URL('../node_modules/@huggingface/transformers/package.json', import.meta.url), 'utf8'),
).version;

let loaded: Promise<LoadedModel> | undefined;

/** Loads the model once per process; later calls reuse it. */
export function loadModel(): Promise<LoadedModel> {
  loaded ??= (async () => {
    const start = performance.now();
    const extractor = await pipeline('feature-extraction', MODEL.id, {
      revision: MODEL.revision,
      dtype: MODEL.dtype,
    });
    return { extractor, loadMs: performance.now() - start };
  })();
  return loaded;
}

/** Prepends the role prefix the model was trained with. */
export function withPrefix(text: string, role: TextRole): string {
  return MODEL.prefixes[role] + text;
}

export async function embed(texts: string[], role: TextRole): Promise<EmbeddingBatch> {
  if (texts.length === 0) {
    return { vectors: [], inferenceMs: 0, tokenCounts: [], truncated: [] };
  }
  const { extractor } = await loadModel();
  const inputs = texts.map((text) => withPrefix(text, role));

  const tokenCounts = inputs.map((input) => extractor.tokenizer.encode(input).length);

  const start = performance.now();
  // normalize: false on purpose; normalization is done (and taught) in src/vector.ts.
  const output = await extractor(inputs, { pooling: MODEL.pooling, normalize: false });
  const inferenceMs = performance.now() - start;

  const vectors = output.tolist() as number[][];
  for (const vector of vectors) {
    if (vector.length !== MODEL.dimensions) {
      throw new Error(`expected ${MODEL.dimensions} dimensions from ${MODEL.id}, got ${vector.length}`);
    }
  }
  return {
    vectors,
    inferenceMs,
    tokenCounts,
    truncated: tokenCounts.map((count) => count > MODEL.maxTokens),
  };
}
