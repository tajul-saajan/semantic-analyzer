import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { rankDocuments } from '../../src/retrieval.ts';
import type { IndexedDocument } from '../../src/types/retrieval.ts';
import { normalize } from '../../src/vector.ts';

const doc = (id: string, vector: number[]): IndexedDocument => ({ id, text: `text of ${id}`, vector });

describe('top-K retrieval', () => {
  const query = [1, 0];
  const documents = [
    doc('far', [-1, 0]), // opposite direction
    doc('near', [0.9, 0.1]),
    doc('nearest', [1, 0.01]),
    doc('side', [0, 1]), // orthogonal
  ];

  it('returns the K closest documents in order', () => {
    const results = rankDocuments(query, documents, 2);
    assert.deepEqual(results.map((r) => r.id), ['nearest', 'near']);
    assert.deepEqual(results.map((r) => r.rank), [1, 2]);
  });

  it('returns the original text with each result', () => {
    assert.equal(rankDocuments(query, documents, 1)[0].text, 'text of nearest');
  });

  it('returns every document when K exceeds the collection', () => {
    assert.deepEqual(rankDocuments(query, documents, 10).map((r) => r.id), ['nearest', 'near', 'side', 'far']);
  });

  it('scores are non-increasing for cosine', () => {
    const scores = rankDocuments(query, documents, 4).map((r) => r.score);
    scores.slice(1).forEach((s, i) => assert.ok(s <= scores[i]));
  });

  it('sorts euclidean ascending (distance, not similarity)', () => {
    const scores = rankDocuments(query, documents, 4, 'euclidean').map((r) => r.score);
    scores.slice(1).forEach((s, i) => assert.ok(s >= scores[i]));
  });

  it('breaks ties deterministically by id', () => {
    const tied = [doc('b', [1, 0]), doc('a', [2, 0])]; // same direction → same cosine
    assert.deepEqual(rankDocuments(query, tied, 2).map((r) => r.id), ['a', 'b']);
  });

  it('rejects a non-positive or fractional K', () => {
    assert.throws(() => rankDocuments(query, documents, 0));
    assert.throws(() => rankDocuments(query, documents, 1.5));
  });

  it('returns nothing for an empty collection', () => {
    assert.deepEqual(rankDocuments(query, [], 3), []);
  });
});

describe('ranking equivalence across metrics', () => {
  // Deterministic pseudo-random vectors (no Math.random, so failures are reproducible).
  let seed = 42;
  const next = () => ((seed = (seed * 1103515245 + 12345) % 2 ** 31) / 2 ** 31) * 2 - 1;
  const randomVector = (d: number) => Array.from({ length: d }, next);

  const raw = Array.from({ length: 50 }, (_, i) => doc(`d${String(i).padStart(2, '0')}`, randomVector(16)));
  const unit = raw.map((d) => ({ ...d, vector: normalize(d.vector) }));
  const query = normalize(randomVector(16));
  const order = (docs: IndexedDocument[], metric: 'cosine' | 'dot' | 'euclidean') =>
    rankDocuments(query, docs, docs.length, metric).map((r) => r.id);

  it('cosine, dot and euclidean agree on unit vectors', () => {
    const byCosine = order(unit, 'cosine');
    assert.deepEqual(order(unit, 'dot'), byCosine);
    assert.deepEqual(order(unit, 'euclidean'), byCosine);
  });

  it('dot product can disagree with cosine on unnormalized vectors', () => {
    // A long vector pointing slightly away beats a short one pointing straight at the query.
    const docs = [doc('aligned-short', [0.1, 0]), doc('tilted-long', [10, 5])];
    const ids = (metric: 'cosine' | 'dot') => rankDocuments([1, 0], docs, 2, metric).map((r) => r.id);
    assert.deepEqual(ids('cosine'), ['aligned-short', 'tilted-long']);
    assert.deepEqual(ids('dot'), ['tilted-long', 'aligned-short']);
  });
});
