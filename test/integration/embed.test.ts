/**
 * Integration tests against the real model (downloads it on first run).
 *
 * They check properties that must hold for any correct setup, not specific similarity
 * scores, which drift across model versions, weight precisions and CPUs.
 */
import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { embed } from '../../src/embed.ts';
import { MODEL } from '../../src/model.ts';
import { cosineSimilarity, l2Norm } from '../../src/vector.ts';

describe(`embedding with ${MODEL.id}`, () => {
  it('produces one finite vector of the configured dimension per input', async () => {
    const { vectors, tokenCounts } = await embed(['first input', 'second input'], 'passage');
    assert.equal(vectors.length, 2);
    assert.equal(tokenCounts.length, 2);
    for (const v of vectors) {
      assert.equal(v.length, MODEL.dimensions);
      assert.ok(v.every(Number.isFinite));
      assert.ok(l2Norm(v) > 0, 'a mean-pooled vector should not be all zeros');
    }
  });

  it('is deterministic for the same input', async () => {
    const [a] = (await embed(['deterministic?'], 'query')).vectors;
    const [b] = (await embed(['deterministic?'], 'query')).vectors;
    assert.deepEqual(a, b);
  });

  it('gives (nearly) the same vector alone or inside a padded batch', async () => {
    const [alone] = (await embed(['short'], 'query')).vectors;
    const [batched] = (await embed(['short', 'a much longer second input that forces padding'], 'query')).vectors;
    // Padding is masked out of mean pooling, so only float rounding should differ.
    assert.ok(cosineSimilarity(alone, batched) > 0.9999);
  });

  it('treats the prefix as part of the input', async () => {
    const [asQuery] = (await embed(['same text'], 'query')).vectors;
    const [asPassage] = (await embed(['same text'], 'passage')).vectors;
    assert.notDeepEqual(asQuery, asPassage);
  });

  it('flags inputs longer than the model limit as truncated', async () => {
    const long = 'word '.repeat(MODEL.maxTokens + 50);
    const { truncated, vectors } = await embed([long, 'short'], 'passage');
    assert.deepEqual(truncated, [true, false]);
    assert.equal(vectors[0].length, MODEL.dimensions);
  });

  it('returns nothing for no input without loading anything', async () => {
    assert.deepEqual((await embed([], 'query')).vectors, []);
  });
});
