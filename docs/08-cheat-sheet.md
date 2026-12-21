# 8. Cheat sheet

> A quick refresher after working through docs 01–07. Each line links to where it is explained.
> Numbers are for `multilingual-e5-small` as measured in this repository; other models differ.

## Essential definitions

| Term | Meaning |
|---|---|
| **Embedding** | Fixed-length vector of numbers produced from text by a trained model; closeness ≈ relatedness ([01](01-embedding-fundamentals.md)) |
| **Dimension** | Number of values per vector (384 here); individual dimensions are not human-readable |
| **Token** | Word or word piece the model reads; `ERR_AUTH_401` is 7 tokens ([01 §1.8](01-embedding-fundamentals.md#18-tokenization-in-one-page)) |
| **Contextual representation** | Per-token vector after the transformer layers; depends on the whole input |
| **Pooling** | Combining token vectors into one text vector; this model uses the mean ([01 §1.7](01-embedding-fundamentals.md#17-pooling-and-text-aggregation)) |
| **Contrastive learning** | Training that pulls positive pairs together and pushes negatives apart (InfoNCE) |
| **Hard negative** | A wrong example that looks right; teaches fine distinctions |
| **Normalization** | Scaling a vector to length 1; keeps direction, discards magnitude |
| **Top-K** | The K highest-scoring documents for a query |
| **Brute-force search** | Score every document; exact, O(N·d) |
| **ANN** | Approximate nearest-neighbour search (HNSW, IVF); faster, recall < 100% ([05 §5.12](05-semantic-search.md#512-approximate-nearest-neighbour-search-and-vector-databases-introduction)) |
| **RAG** | Retrieve relevant text, then have an LLM answer from it ([05 §5.11](05-semantic-search.md#511-semantic-search-and-rag)) |
| **Hybrid retrieval** | Combine lexical and semantic rankings, e.g. reciprocal rank fusion |

## Formulas

```
dot product        a · b      = Σ aᵢbᵢ
L2 norm            ‖a‖        = √(Σ aᵢ²) = √(a · a)
normalize          â          = a / ‖a‖                    (undefined for the zero vector)
cosine similarity  cos(a, b)  = (a · b) / (‖a‖ ‖b‖)        ∈ [−1, 1], ignores length
Euclidean distance dist(a, b) = ‖a − b‖ = √(Σ (aᵢ − bᵢ)²)  ≥ 0, lower is closer
law of cosines     ‖a − b‖²   = ‖a‖² + ‖b‖² − 2 a·b
```

All O(d). Cosine as implemented = dot + 2 norms = 7 passes including input validation, vs 3 for
`dot`; measured ≈ 2.4× a dot product (Exp 8).
[02](02-vector-mathematics.md)

## Key relationships between metrics

- **Unit vectors:** `cos(a, b) = â · b̂` and `‖â − b̂‖² = 2 − 2 cos(a, b)`.
- So on **normalized** vectors, cosine, dot and Euclidean give **identical rankings** (Exp 3: 8/8 queries).
- On **raw** vectors they can disagree; raw dot product favours long vectors (Exp 3: 0/8 identical, τ 0.52–0.76).
- Normalizing does **not** change cosine (Exp 2).
- **Rule:** use cosine, or normalize once and use dot product.

## Common misconceptions

| Misconception | Reality (this model) |
|---|---|
| Cosine 0.8 = "80% similar" | Unrelated texts score ~0.8; every score measured here lay in 0.7599–1.0 |
| Opposites score negative | Negation 0.96, antonyms 0.95: near-duplicates |
| Unrelated texts score ~0 | PostgreSQL vs Elephant: 0.81 |
| A paraphrase beats a negation | Paraphrase 0.895 < negation 0.960 |
| Similar error codes are distinguished | `ERR_AUTH_401` vs `403`: 0.977; search returned the wrong one |
| Higher score = correct answer | Similarity ≠ relevance ≠ logical equivalence ([06 §6.13](06-engineering-implications.md#613-semantic-similarity-versus-logical-equivalence)) |
| Same dimensions = comparable vectors | Different models or settings = different spaces ([03 §3.9](03-embedding-models.md#39-vectors-from-different-models-are-not-comparable)) |
| The model reads the whole document | Text beyond 512 tokens is silently dropped (Exp 4) |

## Engineering decision criteria

| Question | Choose |
|---|---|
| Query contains an identifier, code, symbol, version? | Exact / lexical search, LSP |
| Natural-language question, wording differs from docs? | Semantic search |
| Both kinds of query? | Hybrid (RRF), optionally plus a re-ranker |
| Negation, permissions, numbers, logic matter? | Exact or structured; embeddings only to find candidates |
| Corpus small enough for the LLM context? | No retrieval: include it |
| < ~10⁴ vectors? | Brute force in memory |
| > ~10⁶ vectors or strict latency? | ANN index / vector database |
| Chunk size? | Topic-coherent, well under the token limit, with metadata |
| Need a relevance threshold? | Calibrate per model, corpus and query type, or avoid one |
| Changing the model? | Full re-embed, dual index, evaluate, then switch |

## Failure modes

| Failure | Cause | Mitigation |
|---|---|---|
| Negated/opposite statement retrieved | Mean pooling of mostly shared tokens; training signal | Exact checks, re-ranker, LLM verification |
| Wrong near-identical identifier | One differing token among many | Lexical search for identifiers; hybrid |
| Relevant chunk ranked low | Dilution by unrelated text | Smaller, coherent chunks |
| Relevant text never matched | Truncation beyond the token limit | Check token counts; chunk |
| Mixed chunk appears for unrelated queries | Multi-topic averaging | Split by topic |
| Same documents on top for every query | Raw dot product on unnormalized vectors (the longest vectors win) | Cosine, or normalize first |
| Results silently degrade after an upgrade | Mixed model versions or settings in one index | Model identity in the cache key; re-embed |
| Threshold accepts everything | Model-specific score floor (~0.76–0.8 here) | Rank and take top K; calibrate if needed |

## Troubleshooting

| Symptom | Check |
|---|---|
| First run takes minutes | Model download (~470 MB) into `.model-cache/`; later loads ~0.8 s |
| `VectorError: DIMENSION_MISMATCH` | Vectors from different models mixed; check `MODEL.dimensions` |
| `VectorError: ZERO_VECTOR` | An empty or degenerate embedding; inspect the input text |
| `VectorError: NUMERIC_UNDERFLOW` | Values so tiny their squares round to 0; rescale before normalizing |
| Search results look stale | Run `npm run index`; check the document actually changed |
| Every result scores ~0.8 | Normal for this model; compare scores relative to each other |
| Scores differ in the last digits across machines | Floating-point summation order; never compare scores for exact equality |
| Experiment results marked "uncommitted changes" | Commit code/inputs before running, for reproducible results |
| Want to free disk space | Delete `.model-cache/` (re-downloaded on next run) and `.cache/` (rebuilt) |

## Important commands

```bash
npm install                     # once
npm test                        # unit tests (no model needed)
npm run test:integration        # integration tests (downloads the model on first run)
npm run typecheck               # TypeScript type check

npm run compare -- "text A" "text B"           # all metrics + latency for two texts
npm run index                                  # build / refresh the document index
npm run search -- "query" [--k 5] [--metric cosine|dot|euclidean]

npm run experiments             # all eight experiments → results/
npm run exp:pairs               # or one at a time: exp:normalization, exp:ranking, exp:dilution,
                                # exp:mixed-topic, exp:keyword, exp:retrieval, exp:latency
```

## When to use and avoid embeddings

**Use** when meaning must be matched across different wording or languages: conceptual search over
docs and code, related-ticket discovery, first-stage retrieval for RAG, clustering by topic.

**Avoid** (or combine with exact methods) when the query is exact, the corpus is small, keyword
search already works, structure exists, results must be explained, or the distinction that matters
is negation, identity or number. [06 §6.17](06-engineering-implications.md#617-when-embeddings-introduce-unnecessary-complexity)
