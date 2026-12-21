/**
 * The indexing path end to end, on temporary files, with a fake embedder instead of the model.
 * (Importing document-index.ts loads the transformers.js module, but never the model.)
 */
import assert from 'node:assert/strict';
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { after, describe, it } from 'node:test';
import { buildIndex } from '../../src/document-index.ts';
import type { ModelIdentity } from '../../src/types/cache.ts';

const model: ModelIdentity = { id: 'test/model', revision: 'r1', dtype: 'fp32', pooling: 'mean', library: '1.0.0' };

function fakeEmbedder() {
  const calls: string[][] = [];
  const embedder = async (texts: string[]) => {
    calls.push(texts);
    return texts.map((t) => [t.length, 1]);
  };
  return { calls, embedder };
}

const dirs: string[] = [];
after(async () => Promise.all(dirs.map((d) => rm(d, { recursive: true }))));

async function setup(documents: { id: string; text: string }[]) {
  const dir = await mkdtemp(join(tmpdir(), 'document-index-'));
  dirs.push(dir);
  const documentsPath = join(dir, 'documents.json');
  const cachePath = join(dir, 'cache', 'embeddings.json');
  await writeFile(documentsPath, JSON.stringify(documents));
  return { documentsPath, cachePath };
}

describe('buildIndex', () => {
  it('embeds everything once, then serves it from the cache', async () => {
    const paths = await setup([{ id: 'a', text: 'alpha' }, { id: 'b', text: 'beta!' }]);
    const { calls, embedder } = fakeEmbedder();

    const first = await buildIndex({ ...paths, embedder, model });
    assert.deepEqual([first.cacheHits, first.cacheMisses], [0, 2]);
    assert.deepEqual(first.documents.map((d) => [d.id, d.vector]), [['a', [5, 1]], ['b', [5, 1]]]);

    const second = await buildIndex({ ...paths, embedder, model });
    assert.deepEqual([second.cacheHits, second.cacheMisses], [2, 0]);
    assert.equal(calls.length, 1);
  });

  it('re-embeds only the edited document and prunes its stale vector', async () => {
    const paths = await setup([{ id: 'a', text: 'alpha' }, { id: 'b', text: 'beta' }]);
    const { calls, embedder } = fakeEmbedder();
    await buildIndex({ ...paths, embedder, model });

    await writeFile(paths.documentsPath, JSON.stringify([{ id: 'a', text: 'alpha' }, { id: 'b', text: 'beta, edited' }]));
    const index = await buildIndex({ ...paths, embedder, model });

    assert.deepEqual([index.cacheHits, index.cacheMisses], [1, 1]);
    assert.deepEqual(calls.at(-1), ['beta, edited']);
    const stored = JSON.parse(await readFile(paths.cachePath, 'utf8'));
    assert.equal(Object.keys(stored.entries).length, 2, 'the old vector for "beta" is pruned');
  });

  it('re-embeds everything when the model identity changes', async () => {
    const paths = await setup([{ id: 'a', text: 'alpha' }]);
    const { embedder } = fakeEmbedder();
    await buildIndex({ ...paths, embedder, model });
    const index = await buildIndex({ ...paths, embedder, model: { ...model, library: '2.0.0' } });
    assert.equal(index.cacheMisses, 1);
  });

  it('rejects duplicate document ids', async () => {
    const paths = await setup([{ id: 'a', text: 'one' }, { id: 'a', text: 'two' }]);
    await assert.rejects(buildIndex({ ...paths, embedder: fakeEmbedder().embedder, model }), /duplicate document id: a/);
  });
});
