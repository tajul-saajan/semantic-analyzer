import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { median, microsecondsPerCall } from '../../src/timing.ts';

describe('median', () => {
  it('takes the middle value of an odd-length list', () => assert.equal(median([9, 1, 5]), 5));
  it('averages the two middle values of an even-length list', () => assert.equal(median([4, 1, 3, 2]), 2.5));
  it('does not reorder its input', () => {
    const values = [3, 1, 2];
    median(values);
    assert.deepEqual(values, [3, 1, 2]);
  });
  it('rejects an empty list', () => assert.throws(() => median([])));
});

describe('microsecondsPerCall', () => {
  it('returns a positive duration', () => assert.ok(microsecondsPerCall(() => 1, 100) > 0));
  it('refuses a function that returns NaN', () => assert.throws(() => microsecondsPerCall(() => NaN, 10)));
});
