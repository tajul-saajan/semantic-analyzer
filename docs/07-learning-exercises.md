# 7. Learning exercises

> **Reading order:** after [06 – Engineering implications](06-engineering-implications.md). Next: [08 – Cheat sheet](08-cheat-sheet.md).

Exercises are grouped by level. **Solutions and hints are at the end** ([jump](#solutions-and-hints)):
attempt each exercise before looking. For _predict-before-running_ exercises, write your
prediction and its reasoning down first, then run the command. The point is to find out where
your mental model is wrong.

Exercise ids (B1, I3, A2…) match their solutions.

---

## Beginner

_Conceptual understanding and basic vector calculations. Docs 01–02._

### Conceptual questions

- **B1.** Why can't we measure the similarity of two words by subtracting their token IDs?
- **B2.** One-hot vectors for "PostgreSQL" and "MySQL" have dot product 0. Why is that a problem?
- **B3.** What does it mean that embeddings are _distributed_ representations? Why can't you read the meaning of dimension 17?
- **B4.** State the distributional hypothesis in your own words. Give one pair of words it would wrongly push together.
- **B5.** What is the difference between a token embedding, a contextual representation and a text embedding?
- **B6.** What does mean pooling do, and why does it make a short text sensitive to its shared prefix tokens?
- **B7.** Why does the model need `query: ` and `passage: ` prefixes, and what happens if you mix them up?

### Worked mathematical exercises

Do these by hand, then check with a few lines of code using [src/vector.ts](../src/vector.ts).

- **B8.** `a = (1, 2)`, `b = (2, 1)`. Compute `a · b`, `‖a‖`, `‖b‖`, `cos(a, b)` and `dist(a, b)`.
- **B9.** `a = (2, 0, 0)`, `b = (0, 3, 4)`. Compute the dot product, cosine similarity and Euclidean distance. What is the angle between them?
- **B10.** Normalize `(2, 2, 1)`. Verify the result has length 1.
- **B11.** `u = (1, 0)` and `v = (0.6, 0.8)` are unit vectors. Compute `cos(u, v)` and `‖u − v‖²`, and check that `‖u − v‖² = 2 − 2 cos(u, v)`.
- **B12.** Query `q = (1, 1)`; documents `A = (0.2, 0.2)` and `B = (3, 0)`. Rank A and B by cosine, by dot product and by Euclidean distance. Which metrics agree?
- **B13.** Two **unit** vectors have cosine 0.9. What is their Euclidean distance?
- **B14.** How many bytes do 200,000 vectors of 768 float32 dimensions occupy?
- **B15.** Why does `normalize([0, 0, 0])` throw instead of returning `[0, 0, 0]`?

### Common misconceptions

For each statement, decide whether it is true, and explain.

- **B16.** "Cosine similarity of 0.8 means the texts are 80% similar in meaning."
- **B17.** "Opposite statements have negative cosine similarity."
- **B18.** "Two unrelated texts have cosine similarity near 0."
- **B19.** "If two models both produce 384-dimensional vectors, I can compare their vectors."
- **B20.** "Normalizing vectors changes which document is most similar under cosine similarity."
- **B21.** "A higher similarity score means the document answers the question."

---

## Intermediate

_Experiments, debugging and implementation modifications. Docs 03–05. Run commands from the repository root._

### Predict before running

- **I1.** Case sensitivity. Predict the cosine, then run:
  `npm run compare -- "allow expired tokens" "Allow expired tokens"`.
  (Hint: [03 §3.3](03-embedding-models.md#33-tokenization-encoding-contextualisation-aggregation) shows how `Allow` is tokenized.)
- **I2.** Longer negation. Will a longer shared context make negation _more_ or _less_ visible? Predict, then run:
  `npm run compare -- "The gateway must allow requests with expired tokens during the grace period" "The gateway must not allow requests with expired tokens during the grace period"`.
  Compare with Experiment 1's 0.9598.
- **I3.** Metric choice in search. Predict whether the top result changes, then run both:
  `npm run search -- "my SELECT statements crawl as the dataset grows" --k 5` and the same with `--metric dot`.
- **I4.** Cache behaviour. Edit one sentence in one document of [data/documents.json](../data/documents.json),
  then run `npm run index` twice. Predict the cache hits and misses for each run before you look.
  Restore the document afterwards (`git checkout data/documents.json`) and predict again.
- **I5.** The prefix floor. In [src/model.ts](../src/model.ts), set both prefixes to `''`, run
  `npm run exp:pairs`, and compare with the committed [results/01-pairs.md](../results/01-pairs.md).
  Predict first: will the unrelated pair's score go up, down or stay the same? (This is
  [04 open question 1](04-experiments-and-findings.md#open-questions).) Restore the file and results
  afterwards with `git checkout src/model.ts results/`.

### Debugging scenarios

- **I6.** A teammate's semantic search returns the same two documents at the top for almost every query, whatever the topic. What is the most likely cause? How would you confirm it?
- **I7.** A team switched its embedding weights from fp32 to int8 to save memory. Search quality dropped sharply for documents indexed _before_ the switch, and is fine for new ones. Explain. Why would this repository not have this problem?
- **I8.** Users report that a design document never shows up for questions about its "Decision" section, which is at the end of a 3,000-word document. Diagnose using what Experiment 4 showed, and describe how you would detect this automatically.
- **I9.** The same query returns results in a different order on two runs against an unchanged index. List possible causes in a brute-force system and in an ANN-based one.

### Implementation exercises

- **I10.** `rankDocuments` sorts all N documents to return K. Replace the sort with a top-K selection that costs O(N log K) or O(N·K). Keep all tests in [test/unit/retrieval.test.ts](../test/unit/retrieval.test.ts) passing; tie-breaking must stay deterministic.
- **I11.** Replace the JSON cache with a binary format (e.g. one `Float32Array` per vector, plus a small JSON index of keys). Measure the file size against the 109,619-byte JSON file. Keep [test/unit/cache.test.ts](../test/unit/cache.test.ts) meaningful.
- **I12.** Implement BM25 in [src/keyword.ts](../src/keyword.ts) (term frequency, inverse document frequency, length normalisation), with unit tests on a three-document toy corpus whose scores you computed by hand. Add it as a third column to Experiment 6.
- **I13.** Give `npm run compare` a `--role passage` option, so both texts can be embedded as passages. Does Experiment 1's ordering change?

---

## Advanced

_Architectural reasoning, failure analysis and retrieval design. Doc 06._

- **A1. Hybrid retrieval.** Implement reciprocal rank fusion of the cosine ranking and the keyword (or
  your BM25) ranking. Run it on both the Experiment 6 and Experiment 7 query sets. Does hybrid fix
  `ERR_AUTH_403` without breaking the zero-overlap queries? Report recall@1, recall@3 and MRR for
  each method, and state what eight queries can and cannot tell you.
- **A2. Failure analysis.** A customer-support RAG bot told a customer that "expired tokens are
  accepted during the grace period". The policy document says they are _not_. List every point in
  the pipeline (chunking, embedding, retrieval, ranking, prompting, generation) where this could have
  gone wrong, which experiment in this repository relates to each, and one mitigation per point.
- **A3. Coding-agent context selection.** Design the context-selection pipeline for an agent working
  in a 2-million-line monorepo with services in Go, TypeScript and Python. Specify: chunk
  granularity and metadata; which questions go to grep, to a language server and to semantic search;
  index freshness (developers commit 500 times a day); and the token budget policy. Justify each
  choice with a measurement from this repository or state the assumption.
- **A4. Model migration.** You serve 5 million chunks embedded with `multilingual-e5-small` and want to
  move to `bge-m3` (1024 dimensions) without downtime. Estimate storage before and after, outline the
  migration steps, define the evaluation that decides whether to switch, and plan the rollback.
- **A5. Permission-aware retrieval.** Design retrieval for an internal knowledge base where documents
  have per-team ACLs that change daily. Where are permissions checked? How do you avoid leaking the
  existence of a document through result counts? What happens to the index when someone loses access?
- **A6. Evaluation harness.** Have someone _other than you_ write 30 questions about the 14 documents,
  with the relevant document for each. Build a script that reports recall@1, recall@3 and MRR. Compare
  with Experiment 7. What does the difference tell you about author-written queries?
- **A7. Hub investigation.** [04 open question 3](04-experiments-and-findings.md#open-questions) asks
  whether some documents are close to many queries regardless of topic. Design and run an experiment to
  test it. What would count as evidence for a hub effect, and what would count against it?

### Self-assessment

You have understood the material if you can answer these without looking:

- **S1.** Explain, with the formula, why cosine, dot and Euclidean rankings agree on unit vectors.
- **S2.** Name three kinds of information embeddings tend to lose, with an example of each from this repository.
- **S3.** Why is "cosine > 0.8 means relevant" unreliable? Give three reasons.
- **S4.** What exactly must be included in an embedding cache key, and why each part?
- **S5.** When would you choose brute-force search over a vector database, and vice versa?
- **S6.** Describe the indexing-time and query-time paths of this repository, naming the functions.
- **S7.** When should a coding agent use grep or a language server instead of semantic search?

---

## Solutions and hints

### Beginner solutions

- **B1.** IDs are arbitrary labels assigned by the tokenizer's construction, not positions on a scale of meaning; arithmetic on them is meaningless. [01 §1.2](01-embedding-fundamentals.md#12-why-simpler-representations-are-insufficient).
- **B2.** Every pair of different one-hot vectors has dot product 0, so all words are equally (un)related: the representation contains no similarity information.
- **B3.** A concept is a pattern across many dimensions, and each dimension takes part in many concepts. Training only constrains relative positions; any rotation of the space is equally good, so axes need not align with nameable concepts. [01 §1.3](01-embedding-fundamentals.md#13-dimensions-and-distributed-representations).
- **B4.** Words used in similar contexts get similar vectors. Wrongly pushed together: antonyms such as increase/decrease, allow/deny.
- **B5.** Token embedding: static lookup per token ID. Contextual representation: per-token vector after the transformer layers, depends on the whole input. Text embedding: one pooled vector for the whole input. [01 §1.6](01-embedding-fundamentals.md#16-token-embeddings-contextual-representations-and-document-embeddings).
- **B6.** It averages all token vectors. In a one-word input like `PostgreSQL`, 5 of 8 tokens are prefix and special tokens shared by every input, so they make up a large share of the average.
- **B7.** E5 was trained with them, so its vectors are optimised for prefixed input. Without them or mixed up, vectors are off-distribution; the same text with different prefixes gives different vectors (integration test).
- **B8.** `a·b = 4`; `‖a‖ = ‖b‖ = √5 ≈ 2.236`; `cos = 4/5 = 0.8`; `dist = √((1−2)² + (2−1)²) = √2 ≈ 1.414`.
- **B9.** `a·b = 0`; `cos = 0` (90°, orthogonal); `dist = √(4 + 9 + 16) = √29 ≈ 5.385`.
- **B10.** `‖(2,2,1)‖ = 3`, so `(2/3, 2/3, 1/3)`; `4/9 + 4/9 + 1/9 = 1`. ✓
- **B11.** `cos = 0.6`; `u − v = (0.4, −0.8)`, `‖u − v‖² = 0.16 + 0.64 = 0.8`; `2 − 2·0.6 = 0.8`. ✓
- **B12.** Cosine: A = 1.0 (same direction), B = 3/(√2·3) ≈ 0.707 → **A**. Dot: A = 0.4, B = 3 → **B**. Euclidean: `dist(q, A) = √(0.64 + 0.64) ≈ 1.131`, `dist(q, B) = √(4 + 1) ≈ 2.236` → **A**. Cosine and Euclidean agree here; the dot product disagrees because B is long. (On raw vectors the agreement between cosine and Euclidean is not guaranteed; see [02 §2.9](02-vector-mathematics.md#29-why-all-three-metrics-rank-identically-for-unit-vectors).)
- **B13.** `√(2 − 2·0.9) = √0.2 ≈ 0.447`.
- **B14.** `200,000 × 768 × 4 = 614,400,000` bytes ≈ 614 MB (≈ 586 MiB).
- **B15.** The zero vector has no direction; dividing by its length (0) is undefined. Returning `[0,0,0]` would silently produce a vector that later breaks cosine similarity or ranks arbitrarily. [02 §2.11](02-vector-mathematics.md#211-numerical-precision-and-edge-cases).
- **B16.** False. Cosine is the cosine of an angle, not a percentage, and its distribution is model-specific: for this model, unrelated texts score ~0.8.
- **B17.** False for this model: negation and antonyms scored 0.96 and 0.95 (Exp 1). Other models may separate them more, but negative scores for opposites should not be expected without measuring; training rewards relatedness, and opposites are highly related.
- **B18.** False for this model (0.81 for PostgreSQL/Elephant; lowest seen ~0.76). True-ish for some other models. Always measure.
- **B19.** False. Each model has its own arbitrary space. [03 §3.9](03-embedding-models.md#39-vectors-from-different-models-are-not-comparable).
- **B20.** False. Cosine ignores length, so it is unchanged (Exp 2). Normalization changes the _dot product_ and _Euclidean_ rankings, making them agree with cosine.
- **B21.** False. Similarity measures closeness in the model's space, not relevance or correctness ([06 §6.13](06-engineering-implications.md#613-semantic-similarity-versus-logical-equivalence)).

### Intermediate solutions

The predict-before-running exercises were not run while writing this document, so no answers are
given: the result you measure is the answer. What to look for:

- **I1.** `Allow` and `allow` are different tokens. Expect a high but not perfect score. Compare it with the negation pair: is a capital letter a bigger or smaller change than the word "not"?
- **I2.** If longer shared context dilutes the single differing word further (mean pooling), similarity rises above 0.9598. If the model represents the sentence's stance better with more context, it falls. Your result tells you which effect dominates _for this pair_.
- **I3.** Raw dot product favours long vectors (Exp 3), so `deadlocks` and `caching` may rise. The default is cosine; `dot` here uses the raw, unnormalized vectors.
- **I4.** After the edit, first run: 13 hits, 1 miss; second run: 14 hits, 0 misses. After restoring: 13 hits, 1 miss, because the old vector was pruned when the edited version was indexed (`pruneCache`), so restoring the text means re-embedding it. These numbers follow from the code, not from the model.
- **I5.** If the floor is partly caused by shared prefix tokens, removing them lowers short-input scores, especially for one-word pairs. If it comes from training alone, scores change little. Either result is informative; note that E5 without prefixes is off-distribution, which is itself a confound.
- **I6.** Most likely raw dot product on unnormalized vectors: documents with the longest _vectors_ win regardless of direction. (Whether vector length tracks text length is untested here; [04 open question 4](04-experiments-and-findings.md#open-questions).) Confirm by printing vector norms and comparing the ranking with cosine. Exp 3 shows the pattern. A "hub" effect is the alternative to rule out (A7).
- **I7.** Old vectors were computed with fp32 weights, new query vectors with int8. Slightly different spaces, mixed in one index. This repository includes `dtype` in the cache key, so changing it re-embeds everything ([src/cache.ts](../src/cache.ts)).
- **I8.** Truncation at 512 tokens: the end of the document is never embedded (Exp 4, "long filler, then relevant text" scored exactly like filler alone). Detect by checking `tokenCounts` / `truncated` at indexing time; fix by chunking.
- **I9.** Brute force: unstable sort on tied scores (this repository breaks ties by id), floating-point differences across hardware or libraries, a silently rebuilt index with different settings. ANN: approximate search can visit different candidates with different parameters or after index updates; some implementations use randomised construction.
- **I10.** Hint: keep an array of the best K seen so far, ordered; insert each new candidate if it beats the worst. Or use a binary heap. Reuse the same comparator including the id tie-break.
- **I11.** Expect about 21.5 KB of raw float32 data (14 × 384 × 4 bytes) plus the key index, against 109,619 bytes of JSON.
- **I12.** BM25 score for a term: `idf × (tf × (k₁ + 1)) / (tf + k₁ × (1 − b + b × len/avgLen))`, with typical `k₁ ≈ 1.2`, `b ≈ 0.75`. See Robertson & Zaragoza (2009) in [05 references](05-semantic-search.md#references).
- **I13.** Run it and compare; the model card recommends `query:` for symmetric tasks, so this is exploring off-recommendation behaviour.

### Advanced hints

There is no single right answer; good answers name assumptions and tradeoffs explicitly.

- **A1.** RRF score: `Σ 1/(60 + rank)` over the lists a document appears in. Watch two traps in this repository. (1) `rankByKeyword` ranks _every_ document, including those scoring 0, ordered by id; feed those into RRF and `ERR_AUTH_401` gets keyword rank 2 for the query `ERR_AUTH_403`, its fused score ties exactly with 403's (1/61 + 1/62 both ways), and the id tie-break hands the win back to 401. Drop zero-score documents from the keyword list. (2) In Experiment 7, five of eight queries keyword-match _other_ documents through incidental words, so fusion can push those above the intended document. Hybrid is not automatically better; measure. Eight queries per set cannot show a statistically meaningful difference.
- **A2.** Candidates: the chunk containing "not" was diluted or truncated (Exp 4); negated and positive statements embed as near-duplicates (Exp 1), so a different, positive statement ranked first; top-K too small (Exp 7); prompt did not tell the LLM to quote the source; no verification step. Mitigations: chunking, hybrid retrieval, re-ranking, citations, answer verification against the source text.
- **A3.** Consider: function-level chunks with path and symbol metadata; grep and LSP for names; semantic search for conceptual questions; incremental re-index per commit keyed by content hash; retrieve 20–50 candidates, re-rank, fit to budget. Reference §6.1–6.5 and §6.9 of doc 06.
- **A4.** Storage: 5M × 384 × 4 B ≈ 7.7 GB → 5M × 1024 × 4 B ≈ 20.5 GB (vectors only). Dual index, re-embed in the background, evaluate on a labelled query set with per-language slices, switch reads behind a flag, keep the old index until the new one is proven. [06 §6.11](06-engineering-implications.md#611-embedding-model-migration).
- **A5.** Filter inside the search (pre-filter or filtered ANN), never only after top-K; ACLs as chunk metadata, synchronised from the source of truth; consider per-team indexes; return identical "no results" responses whether documents are hidden or absent. [06 §6.15](06-engineering-implications.md#615-security-and-access-control-implications-of-retrieval).
- **A6.** Expect independently written queries to differ from the author's in vocabulary. The direction and size of the change is what you are measuring.
- **A7.** Evidence for: a few documents appear in top-K far more often than K/N would predict, across topically diverse queries. Against: frequency roughly uniform, or explained by topic. Use many queries, not eight.

### Self-assessment answers

- **S1.** For unit vectors, `dot = cos` and `‖â − b̂‖² = 2 − 2 cos`; distance is a strictly decreasing function of cosine. [02 §2.9](02-vector-mathematics.md#29-why-all-three-metrics-rank-identically-for-unit-vectors).
- **S2.** Negation (allow / do not allow, 0.96), exact identifiers (401/403, 0.98), content beyond the input limit (Exp 4). Also antonyms and minority content in long texts.
- **S3.** Model-specific score distributions; query-dependent score levels; scores change with text length and form; confident-looking wrong results. [06 §6.14](06-engineering-implications.md#614-why-universal-similarity-thresholds-are-unreliable).
- **S4.** Text, prefix (role), model id, revision, weight precision, pooling, inference library version: anything that changes the vector. [05 §5.5](05-semantic-search.md#55-embedding-caching-and-invalidation).
- **S5.** Brute force when the corpus is small or moderate and latency allows, because it is exact and simple; ANN or a vector database when scale or latency demands it. [06 §6.8](06-engineering-implications.md#68-search-latency-and-scalability).
- **S6.** Indexing: `buildIndex` → `cacheKey` → `embedWithCache` → `embed(…, 'passage')` → `writeCache`/`pruneCache`. Query: `embed([query], 'query')` → `rankDocuments`. [05 §5.4](05-semantic-search.md#54-indexing-time-versus-query-time-operations).
- **S7.** Whenever the question contains or concerns an exact name: definitions, references, callers, usages, error codes. [06 §6.4](06-engineering-implications.md#64-exact-symbol-search-ast-analysis-and-language-servers-versus-semantic-search).
