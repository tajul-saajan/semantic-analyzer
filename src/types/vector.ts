export type Vector = readonly number[];

export type VectorErrorCode =
  | 'EMPTY_VECTOR'
  | 'DIMENSION_MISMATCH'
  | 'NON_FINITE_VALUE'
  | 'ZERO_VECTOR'
  | 'NUMERIC_OVERFLOW'
  | 'NUMERIC_UNDERFLOW';
