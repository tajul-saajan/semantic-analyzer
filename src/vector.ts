/**
 * Vector operations implemented from scratch, without math libraries.
 *
 * Every function validates its inputs and throws a VectorError instead of
 * returning NaN or Infinity, because a silent NaN in a similarity score
 * poisons every ranking that uses it.
 *
 * All arithmetic uses JavaScript numbers (IEEE 754 float64), even though the
 * model produces float32 values. See docs/02-vector-mathematics.md.
 */

import type { Vector, VectorErrorCode } from './types/vector.ts';

export class VectorError extends Error {
  constructor(
    readonly code: VectorErrorCode,
    message: string,
  ) {
    super(message);
    this.name = 'VectorError';
  }
}

function assertValid(v: Vector, name: string): void {
  if (v.length === 0) {
    throw new VectorError('EMPTY_VECTOR', `${name} is empty`);
  }
  for (let i = 0; i < v.length; i++) {
    if (!Number.isFinite(v[i])) {
      throw new VectorError('NON_FINITE_VALUE', `${name}[${i}] is ${v[i]}`);
    }
  }
}

function assertPair(a: Vector, b: Vector): void {
  assertValid(a, 'a');
  assertValid(b, 'b');
  if (a.length !== b.length) {
    throw new VectorError('DIMENSION_MISMATCH', `dimensions differ: ${a.length} vs ${b.length}`);
  }
}

/** Finite inputs can still overflow, e.g. squaring 1e200. Refuse the result rather than return Infinity. */
function assertFiniteResult(value: number, operation: string): number {
  if (!Number.isFinite(value)) {
    throw new VectorError('NUMERIC_OVERFLOW', `${operation} overflowed to ${value}`);
  }
  return value;
}

/** a · b = Σ aᵢbᵢ. O(n) time, O(1) extra space. */
export function dot(a: Vector, b: Vector): number {
  assertPair(a, b);
  let sum = 0;
  for (let i = 0; i < a.length; i++) {
    sum += a[i] * b[i];
  }
  return assertFiniteResult(sum, 'dot product');
}

/** ‖v‖ = √(Σ vᵢ²), the Euclidean length of v. O(n). */
export function l2Norm(v: Vector): number {
  assertValid(v, 'v');
  let sumOfSquares = 0;
  let hasNonZero = false;
  for (let i = 0; i < v.length; i++) {
    sumOfSquares += v[i] * v[i];
    if (v[i] !== 0) hasNonZero = true;
  }
  // Squaring tiny values can round to 0 (e.g. (1e-200)² underflows). Such a vector has a
  // direction, so reporting its length as 0 would wrongly make it look like the zero vector.
  if (sumOfSquares === 0 && hasNonZero) {
    throw new VectorError('NUMERIC_UNDERFLOW', 'L2 norm underflowed to 0 for a non-zero vector');
  }
  return assertFiniteResult(Math.sqrt(sumOfSquares), 'L2 norm');
}

/** v / ‖v‖: same direction, length 1. Undefined for the zero vector, which has no direction. O(n). */
export function normalize(v: Vector): number[] {
  const norm = l2Norm(v);
  if (norm === 0) {
    throw new VectorError('ZERO_VECTOR', 'cannot normalize a zero vector: it has no direction');
  }
  // map, not `new Array(n)` + assignment: a pre-sized array is "holey" in V8, which measured
  // ~2.2x slower in later dot products (docs/04-experiments-and-findings.md, Experiment 8).
  return v.map((x) => x / norm);
}

/**
 * cos θ = (a · b) / (‖a‖ ‖b‖), in [-1, 1]. Depends only on direction, not length.
 * Undefined if either vector is zero. O(n).
 *
 * The result is clamped to [-1, 1]: rounding can push the ratio for (near-)parallel
 * vectors slightly past 1, e.g. 1.0000000000000002.
 */
export function cosineSimilarity(a: Vector, b: Vector): number {
  const product = dot(a, b);
  const normA = l2Norm(a);
  const normB = l2Norm(b);
  if (normA === 0 || normB === 0) {
    throw new VectorError('ZERO_VECTOR', 'cosine similarity is undefined for a zero vector');
  }
  const cosine = product / (normA * normB);
  return Math.min(1, Math.max(-1, cosine));
}

/** ‖a − b‖ = √(Σ (aᵢ − bᵢ)²), the straight-line distance. 0 means identical. O(n). */
export function euclideanDistance(a: Vector, b: Vector): number {
  assertPair(a, b);
  let sumOfSquares = 0;
  for (let i = 0; i < a.length; i++) {
    const diff = a[i] - b[i];
    sumOfSquares += diff * diff;
  }
  return assertFiniteResult(Math.sqrt(sumOfSquares), 'Euclidean distance');
}
