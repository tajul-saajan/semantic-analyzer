import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { contentTokens, keywordScore, rankByKeyword, sharedTerms, tokenize } from '../../src/keyword.ts';

describe('tokenize', () => {
  it('lowercases and splits on punctuation and spaces', () => {
    assert.deepEqual(tokenize('Hello, World! HTTP-429'), ['hello', 'world', 'http', '429']);
  });
  it('keeps identifiers with underscores whole', () => {
    assert.deepEqual(tokenize('see ERR_AUTH_401.'), ['see', 'err_auth_401']);
  });
  it('keeps Bengali words whole, including vowel signs', () => {
    assert.deepEqual(tokenize('ডেটাবেস সংযোগ ব্যর্থ'), ['ডেটাবেস', 'সংযোগ', 'ব্যর্থ']);
  });
  it('drops stopwords from content tokens', () => {
    assert.deepEqual([...contentTokens('Why is the cache stale?')], ['cache', 'stale']);
  });
});

describe('keywordScore', () => {
  it('is the fraction of distinct query content words found in the document', () => {
    assert.equal(keywordScore('cache stale values', 'The cache holds values'), 2 / 3);
  });
  it('is 1 for an exact identifier match and 0 for a near miss', () => {
    assert.equal(keywordScore('ERR_AUTH_403', 'Returned as ERR_AUTH_403 when forbidden'), 1);
    assert.equal(keywordScore('ERR_AUTH_403', 'Returned as ERR_AUTH_401 when unauthenticated'), 0);
  });
  it('is 0 for a query made only of stopwords', () => {
    assert.equal(keywordScore('what is it', 'anything'), 0);
  });
});

describe('rankByKeyword', () => {
  const docs = [
    { id: 'b', text: 'cache eviction' },
    { id: 'a', text: 'cache eviction' },
    { id: 'c', text: 'nothing relevant' },
  ];
  it('ranks by score, then by id', () => {
    assert.deepEqual(rankByKeyword('cache eviction', docs, 3).map((r) => r.id), ['a', 'b', 'c']);
  });
  it('rejects an invalid K', () => assert.throws(() => rankByKeyword('x', docs, 0)));
});

describe('sharedTerms', () => {
  it('reports exact shared content words', () => {
    assert.deepEqual(sharedTerms('slow database', 'the database is fast').exact, ['database']);
  });
  it('reports inflections through a shared prefix', () => {
    assert.deepEqual(sharedTerms('retrying requests', 'retries spread out'), { exact: [], prefix: ['retrying'] });
  });
  it('reports nothing for unrelated wording', () => {
    assert.deepEqual(sharedTerms('fail quickly', 'circuit breaker opens'), { exact: [], prefix: [] });
  });
});
