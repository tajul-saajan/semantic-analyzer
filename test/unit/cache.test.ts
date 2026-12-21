import assert from 'node:assert/strict';
import { mkdtemp, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { describe, it } from 'node:test';
import { cacheKey, embedWithCache, emptyCache, pruneCache, readCache, writeCache } from '../../src/cache.ts';
import type { ModelIdentity } from '../../src/types/cache.ts';

const model: ModelIdentity = { id: 'test/model', revision: 'abc123', dtype: 'fp32', pooling: 'mean', library: '1.0.0' };

/** A fake embedder that records what it was asked to embed. No real model needed. */
function fakeEmbedder() {
  const calls: string[][] = [];
  const embedder = async (texts: string[]) => {
    calls.push(texts);
    return texts.map((t) => [t.length, 1]);
  };
  return { calls, embedder };
}

describe('cache keys', () => {
  const base = cacheKey(model, 'passage: ', 'hello');

  it('are stable for the same inputs', () => assert.equal(cacheKey(model, 'passage: ', 'hello'), base));
  it('change when the text changes', () => assert.notEqual(cacheKey(model, 'passage: ', 'hello!'), base));
  it('change when the prefix changes', () => assert.notEqual(cacheKey(model, 'query: ', 'hello'), base));
  it('change when the model id changes', () => assert.notEqual(cacheKey({ ...model, id: 'other/model' }, 'passage: ', 'hello'), base));
  it('change when the model revision changes', () => assert.notEqual(cacheKey({ ...model, revision: 'def456' }, 'passage: ', 'hello'), base));
  it('change when the weights precision changes', () => assert.notEqual(cacheKey({ ...model, dtype: 'q8' }, 'passage: ', 'hello'), base));
  it('change when pooling changes', () => assert.notEqual(cacheKey({ ...model, pooling: 'cls' }, 'passage: ', 'hello'), base));
  it('change when the inference library version changes', () => assert.notEqual(cacheKey({ ...model, library: '2.0.0' }, 'passage: ', 'hello'), base));
});

describe('embedWithCache', () => {
  const key = (text: string, m = model) => cacheKey(m, 'passage: ', text);

  it('embeds everything on a cold cache, then nothing on a warm one', async () => {
    const cache = emptyCache();
    const { calls, embedder } = fakeEmbedder();
    const texts = ['a', 'bb', 'ccc'];

    const first = await embedWithCache(texts, texts.map((t) => key(t)), cache, embedder);
    assert.deepEqual([first.hits, first.misses], [0, 3]);

    const second = await embedWithCache(texts, texts.map((t) => key(t)), cache, embedder);
    assert.deepEqual([second.hits, second.misses], [3, 0]);
    assert.deepEqual(second.vectors, first.vectors);
    assert.equal(calls.length, 1, 'the embedder must not be called when everything is cached');
  });

  it('re-embeds only the document whose content changed', async () => {
    const cache = emptyCache();
    const { calls, embedder } = fakeEmbedder();
    await embedWithCache(['a', 'bb'], [key('a'), key('bb')], cache, embedder);

    const result = await embedWithCache(['a', 'bb edited'], [key('a'), key('bb edited')], cache, embedder);
    assert.deepEqual([result.hits, result.misses], [1, 1]);
    assert.deepEqual(calls.at(-1), ['bb edited']);
    assert.deepEqual(result.vectors[1], [9, 1]);
  });

  it('re-embeds everything when the model changes', async () => {
    const cache = emptyCache();
    const { embedder } = fakeEmbedder();
    await embedWithCache(['a', 'bb'], [key('a'), key('bb')], cache, embedder);

    const newModel = { ...model, revision: 'def456' };
    const result = await embedWithCache(['a', 'bb'], [key('a', newModel), key('bb', newModel)], cache, embedder);
    assert.deepEqual([result.hits, result.misses], [0, 2]);
  });

  it('rejects mismatched texts and keys', async () => {
    await assert.rejects(embedWithCache(['a'], [], emptyCache(), fakeEmbedder().embedder));
  });
});

describe('pruneCache', () => {
  it('keeps only the listed keys', () => {
    const cache = { version: 1 as const, entries: { keep: [1], stale: [2] } };
    assert.deepEqual(pruneCache(cache, ['keep', 'absent']).entries, { keep: [1] });
  });
});

describe('cache file', () => {
  it('round-trips through disk', async () => {
    const dir = await mkdtemp(join(tmpdir(), 'embedding-cache-'));
    try {
      const path = join(dir, 'nested', 'cache.json');
      await writeCache(path, { version: 1, entries: { k: [0.5, -0.25] } });
      assert.deepEqual((await readCache(path)).entries, { k: [0.5, -0.25] });
    } finally {
      await rm(dir, { recursive: true });
    }
  });

  it('treats a missing or corrupt file as an empty cache', async () => {
    const dir = await mkdtemp(join(tmpdir(), 'embedding-cache-'));
    try {
      assert.deepEqual(await readCache(join(dir, 'missing.json')), emptyCache());
      const corrupt = join(dir, 'corrupt.json');
      await writeFile(corrupt, '{not json');
      assert.deepEqual(await readCache(corrupt), emptyCache());
    } finally {
      await rm(dir, { recursive: true });
    }
  });
});
