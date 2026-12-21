/**
 * The single place that defines which embedding model the repository uses.
 *
 * To swap models, edit this object. Every field matters for a different model:
 * pooling and prefixes are model-specific, so changing only `id` is not enough.
 * The cache key includes id, revision, dtype, pooling and prefix, so a change
 * here re-embeds everything on the next run. See docs/03-embedding-models.md.
 */
export const MODEL = {
  /** ONNX conversion of the upstream model, loadable by transformers.js. */
  id: 'Xenova/multilingual-e5-small',
  /** Pinned commit of the ONNX repository, so results are reproducible. */
  revision: '761b726dd34fb83930e26aab4e9ac3899aa1fa78',
  /** The original PyTorch model and its model card. */
  upstream: 'intfloat/multilingual-e5-small',
  license: 'MIT',
  /** Full-precision weights (onnx/model.onnx). Quantised variants trade accuracy for size and speed. */
  dtype: 'fp32',
  /** E5 was trained with mean pooling over token vectors. */
  pooling: 'mean',
  dimensions: 384,
  /** Inputs longer than this are truncated by the tokenizer. */
  maxTokens: 512,
  /**
   * E5 was trained with these prefixes. The model card advises "query: " for
   * queries and symmetric tasks, "passage: " for documents being retrieved.
   */
  prefixes: {
    query: 'query: ',
    passage: 'passage: ',
  },
} as const;

export type ModelConfig = typeof MODEL;
export type TextRole = keyof ModelConfig['prefixes'];
