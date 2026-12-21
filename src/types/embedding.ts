import type { FeatureExtractionPipeline } from '@huggingface/transformers';

export interface LoadedModel {
  extractor: FeatureExtractionPipeline;
  /** Time to load the model into memory. Includes the download on the very first run. */
  loadMs: number;
}

export interface EmbeddingBatch {
  vectors: number[][];
  /** Wall-clock time of the forward pass for the whole batch. */
  inferenceMs: number;
  /** Token count per input, including the prefix and special tokens. */
  tokenCounts: number[];
  /** True where the input exceeded MODEL.maxTokens and was cut off. */
  truncated: boolean[];
}
