import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { cosineSimilarity, dot, euclideanDistance, l2Norm, normalize, VectorError } from '../../src/vector.ts';

const EPSILON = 1e-12;

function assertClose(actual: number, expected: number, epsilon = EPSILON): void {
  assert.ok(Math.abs(actual - expected) <= epsilon, `expected ${expected}, got ${actual}`);
}

function assertVectorError(fn: () => unknown, code: string): void {
  assert.throws(fn, (error: unknown) => error instanceof VectorError && error.code === code);
}

describe('worked examples (checkable by hand)', () => {
  // a = (3, 4), b = (4, 3)
  const a = [3, 4];
  const b = [4, 3];

  it('dot product: 3·4 + 4·3 = 24', () => assert.equal(dot(a, b), 24));
  it('L2 norm: √(3² + 4²) = 5', () => assert.equal(l2Norm(a), 5));
  it('cosine: 24 / (5·5) = 0.96', () => assertClose(cosineSimilarity(a, b), 0.96));
  it('euclidean: √((3−4)² + (4−3)²) = √2', () => assertClose(euclideanDistance(a, b), Math.SQRT2));
  it('normalize: (3, 4) / 5 = (0.6, 0.8)', () => {
    const [x, y] = normalize(a);
    assertClose(x, 0.6);
    assertClose(y, 0.8);
  });
  it('3-D: (1, 2, 2) has norm 3', () => assert.equal(l2Norm([1, 2, 2]), 3));
});

describe('identical vectors', () => {
  const v = [0.2, -1.5, 3, 7];
  it('have cosine similarity 1', () => assertClose(cosineSimilarity(v, v), 1));
  it('have euclidean distance 0', () => assert.equal(euclideanDistance(v, v), 0));
  it('have dot product equal to the squared norm', () => assertClose(dot(v, v), l2Norm(v) ** 2, 1e-9));
});

describe('orthogonal vectors', () => {
  const a = [1, 0, 0];
  const b = [0, 5, 0];
  it('have dot product 0', () => assert.equal(dot(a, b), 0));
  it('have cosine similarity 0', () => assert.equal(cosineSimilarity(a, b), 0));
  it('are √(‖a‖² + ‖b‖²) apart (Pythagoras)', () => assertClose(euclideanDistance(a, b), Math.sqrt(26)));
});

describe('opposite vectors', () => {
  const a = [1, -2, 3];
  const b = [-2, 4, -6];
  it('have cosine similarity -1', () => assertClose(cosineSimilarity(a, b), -1));
  it('have a negative dot product', () => assert.ok(dot(a, b) < 0));
  it('are ‖a‖ + ‖b‖ apart', () => assertClose(euclideanDistance(a, b), l2Norm(a) + l2Norm(b), 1e-9));
});

describe('different magnitudes, same direction', () => {
  const short = [1, 2, 3];
  const long = [10, 20, 30];
  it('cosine ignores magnitude', () => assertClose(cosineSimilarity(short, long), 1));
  it('dot product grows with magnitude', () => assert.equal(dot(long, long), 100 * dot(short, short)));
  it('euclidean distance is not zero', () => assertClose(euclideanDistance(short, long), 9 * l2Norm(short), 1e-9));
});

describe('normalization', () => {
  const v = [3, -7, 0.5, 12];
  const unit = normalize(v);
  it('produces length 1', () => assertClose(l2Norm(unit), 1));
  it('preserves direction', () => assertClose(cosineSimilarity(v, unit), 1));
  it('is idempotent', () => normalize(unit).forEach((x, i) => assertClose(x, unit[i])));
  it('does not mutate its input', () => assert.deepEqual(v, [3, -7, 0.5, 12]));
  it('makes dot product equal cosine similarity', () => {
    const w = [1, 1, -4, 2];
    assertClose(dot(unit, normalize(w)), cosineSimilarity(v, w));
  });
  it('makes ‖a − b‖² = 2 − 2·cos', () => {
    const w = [1, 1, -4, 2];
    const cos = cosineSimilarity(v, w);
    assertClose(euclideanDistance(unit, normalize(w)) ** 2, 2 - 2 * cos);
  });
});

describe('zero vectors', () => {
  const zero = [0, 0, 0];
  it('have norm 0', () => assert.equal(l2Norm(zero), 0));
  it('cannot be normalized', () => assertVectorError(() => normalize(zero), 'ZERO_VECTOR'));
  it('have undefined cosine similarity', () => assertVectorError(() => cosineSimilarity(zero, [1, 2, 3]), 'ZERO_VECTOR'));
  it('still have a dot product (0) and distance', () => {
    assert.equal(dot(zero, [1, 2, 3]), 0);
    assertClose(euclideanDistance(zero, [1, 2, 2]), 3);
  });
});

describe('empty vectors', () => {
  for (const [name, fn] of [
    ['dot', () => dot([], [])],
    ['l2Norm', () => l2Norm([])],
    ['normalize', () => normalize([])],
    ['cosineSimilarity', () => cosineSimilarity([], [])],
    ['euclideanDistance', () => euclideanDistance([], [])],
  ] as const) {
    it(`${name} rejects them`, () => assertVectorError(fn, 'EMPTY_VECTOR'));
  }
});

describe('mismatched dimensions', () => {
  const a = [1, 2, 3];
  const b = [1, 2];
  it('dot rejects them', () => assertVectorError(() => dot(a, b), 'DIMENSION_MISMATCH'));
  it('cosine rejects them', () => assertVectorError(() => cosineSimilarity(a, b), 'DIMENSION_MISMATCH'));
  it('euclidean rejects them', () => assertVectorError(() => euclideanDistance(a, b), 'DIMENSION_MISMATCH'));
});

describe('non-finite values', () => {
  for (const bad of [NaN, Infinity, -Infinity]) {
    const v = [1, bad, 3];
    it(`rejects ${bad} in every operation`, () => {
      assertVectorError(() => dot(v, [1, 2, 3]), 'NON_FINITE_VALUE');
      assertVectorError(() => l2Norm(v), 'NON_FINITE_VALUE');
      assertVectorError(() => normalize(v), 'NON_FINITE_VALUE');
      assertVectorError(() => cosineSimilarity([1, 2, 3], v), 'NON_FINITE_VALUE');
      assertVectorError(() => euclideanDistance([1, 2, 3], v), 'NON_FINITE_VALUE');
    });
  }
  it('rejects finite inputs whose result overflows', () => {
    assertVectorError(() => l2Norm([1e200, 1e200]), 'NUMERIC_OVERFLOW');
    assertVectorError(() => dot([1e200], [1e200]), 'NUMERIC_OVERFLOW');
    assertVectorError(() => euclideanDistance([1e200], [-1e200]), 'NUMERIC_OVERFLOW');
  });
  it('does not mistake a tiny non-zero vector for the zero vector', () => {
    assertVectorError(() => l2Norm([1e-200, 1e-200]), 'NUMERIC_UNDERFLOW');
    assertVectorError(() => normalize([1e-200, 1e-200]), 'NUMERIC_UNDERFLOW');
    assertVectorError(() => cosineSimilarity([1e-170], [1e-170]), 'NUMERIC_UNDERFLOW');
  });
});

describe('floating-point rounding', () => {
  it('cosine of parallel vectors never exceeds 1', () => {
    const v = [0.1, 0.2, 0.3, 0.7, 1e-8];
    const c = cosineSimilarity(v, v.map((x) => x * 3));
    assert.ok(c <= 1 && c >= -1);
  });
});
