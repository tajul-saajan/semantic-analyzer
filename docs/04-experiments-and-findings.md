# 4. Experiments and findings

> **Reading order:** after [03 – Embedding models](03-embedding-models.md). Next: [05 – Semantic search](05-semantic-search.md).
> **Raw results:** [results/](../results/) (JSON with every vector and score, plus generated Markdown tables).
> **Inputs:** [data/experiments/](../data/experiments/). **Scripts:** [scripts/experiments/](../scripts/experiments/).

This document reports eight controlled experiments with one embedding model. Every claim is
tagged with the kind of knowledge it is:

| Tag | Meaning |
|---|---|
| **[Theory]** | Established knowledge, explained in docs 01–03, true independently of these runs |
| **[Measured]** | Read directly from [results/](../results/); reproducible with the stated command |
| **[Interpretation]** | The author's reading of the measurements; plausible, not proven by them |
| **[Hypothesis]** | A possible explanation that would need a further experiment to test |

**Similarity is not correctness.** A high cosine score means the model places two texts close
together. It does not mean they are equivalent, that one answers the other, or that a document is
relevant to a user. Several experiments below exist to show exactly that gap.

---

## Common setup

- **Model:** `Xenova/multilingual-e5-small` @ `761b726dd3`, fp32 weights, mean pooling, 384 dimensions ([src/model.ts](../src/model.ts)).
- **Runtime:** Node v22.14.0, transformers.js 4.3.2, CPU only, Apple M4 Pro.
- **Code version:** results generated at commit `74f201f` with no uncommitted changes to code, inputs
  or dependencies (recorded in every `results/*.json` under `environment.git`).
- **Prefixes:** `query: ` on both texts for pair comparisons; `query: ` for queries and `passage: `
  for documents in retrieval ([03 §3.3](03-embedding-models.md#33-tokenization-encoding-contextualisation-aggregation)).
- **Similarity:** cosine unless stated otherwise.
- **Reproduce everything:** `npm run experiments` (about two minutes once the model is downloaded).

**Determinism [Measured].** All experiments were run twice, at commits `e9a7c23` and `74f201f`.
Every similarity score in Experiments 1–7 was identical in both runs; only timestamps and latencies
changed. Scores are a deterministic function of model, settings, input text and (slightly) hardware
([02 §2.11](02-vector-mathematics.md#211-numerical-precision-and-edge-cases)).

**On sample size.** Each experiment uses a handful of hand-written inputs: 10 pairs, 8 queries, one
diluted document. That is enough to _demonstrate_ a behaviour and to falsify a confident universal
claim, and **not** enough to estimate how often the behaviour occurs. Read every number as "this
model did this on this input".

**Hypotheses below** are what the theory in docs 01–03 predicts. In the interest of honesty: they
were written down _after_ the runs. The learner's own predictions, recorded _before_ the runs, are
shown under Experiment 1.

---

## Experiment 1: controlled pairs

**Research question.** How similar does the model consider pairs that are identical, related,
unrelated, paraphrased, negated, opposite, near-identical identifiers, cross-lingual, abbreviated
and ambiguous?

**Hypothesis [Theory].** Identity scores 1. Paraphrase, translation and related concepts score high.
Unrelated concepts score lowest. Negation and antonyms score _high_, because the texts share most
tokens and contexts (distributional hypothesis, mean pooling; [01 §1.4, §1.7](01-embedding-fundamentals.md#17-pooling-and-text-aggregation)).
Absolute values sit in the 0.7–1.0 band the model card describes.

**Setup.** Each pair is embedded as one batch of two with the `query: ` prefix; cosine, dot product
and Euclidean distance computed on raw and normalized vectors.
**Controlled variables:** model, prefix, batch composition (always the pair), pooling, precision.
**Input data:** [data/experiments/pairs.json](../data/experiments/pairs.json): the ten pairs below, verbatim.
**Reproduce:** `npm run exp:pairs` → [results/01-pairs.md](../results/01-pairs.md).

**Results [Measured]**, ordered by cosine:

| Rank | Category | Text A | Text B | Tokens A/B | Cosine |
|---|---|---|---|---|---|
| 1 | Identity | PostgreSQL | PostgreSQL | 8/8 | 1.0000 |
| 2 | Exact identifiers | ERR_AUTH_401 | ERR_AUTH_403 | 12/12 | 0.9765 |
| 3 | Negation | Allow expired tokens | Do not allow expired tokens | 12/13 | 0.9598 |
| 4 | Antonyms | Increase memory usage | Decrease memory usage | 10/10 | 0.9545 |
| 5 | Multilingual | Database connection failed | ডেটাবেস সংযোগ ব্যর্থ হয়েছে | 8/15 | 0.9007 |
| 6 | Ambiguity | Bank account | River bank | 7/7 | 0.8992 |
| 7 | Paraphrasing | Reduce database latency | Make SQL queries faster | 10/11 | 0.8950 |
| 8 | Code identifiers | calculateMonthlyRevenue | calcMthRev | 12/11 | 0.8922 |
| 9 | Related concepts | PostgreSQL | MySQL | 8/6 | 0.8771 |
| 10 | Unrelated concepts | PostgreSQL | Elephant | 8/8 | 0.8111 |

**Predictions recorded before the run** ([experiments/predictions.md](../experiments/predictions.md), commit `8105fa2`):

| Question | Predicted | Measured |
|---|---|---|
| Cosine of two unrelated texts | 0 | lowest pair 0.8111; lowest score anywhere ~0.76 |
| Is the full −1…1 range used? | yes | no: every score in every experiment was ≥ 0.76 |
| Negation | close to −1 | 0.9598 (3rd most similar) |
| Antonyms | −1 | 0.9545 (4th) |
| Paraphrasing | close to 1, 2nd | 0.8950 (7th) |
| Exact identifiers | 0.5 | 0.9765 (2nd) |
| Code identifiers | ~0.5 | 0.8922 |
| Most "wrong" pair | ambiguity | ambiguity scored mid-table (0.8992) |

These predictions are the most common mental model of embeddings: similarity is a 0-to-1 measure
of meaning, and opposites are negative. The results contradict it on every point except identity.
That mismatch is the single most important lesson of this repository.

**Observations [Measured].**
1. All ten scores lie between 0.81 and 1.0. The whole span from "unrelated" to "near-identical
   identifiers" is 0.165 wide.
2. Pairs that _mean opposite things_ (negation, antonyms) score higher than pairs that _mean the
   same thing_ (paraphrase, translation).
3. `ERR_AUTH_401` and `ERR_AUTH_403` differ in one of twelve tokens (`1` vs `3`); the negation pair
   differs by one inserted token (`not`), plus `Allow` vs `allow` tokenizing differently.
4. The Bengali translation (0.9007) scores slightly above the English paraphrase (0.8950).

**Possible explanations [Interpretation].**
- _High floor:_ the low training temperature (model card) means unrelated texts are never pushed
  towards 0 ([03 §3.8](03-embedding-models.md#38-model-specific-similarity-distributions)).
- _Negation, antonyms, identifiers:_ mean pooling averages mostly shared tokens, so one differing
  token moves the average little. Training pairs rarely reward separating "allow" from "do not
  allow" or "401" from "403", so nothing teaches the model to amplify that one token.
- _Paraphrase scoring lower:_ "Reduce database latency" and "Make SQL queries faster" share **no**
  tokens; all their similarity has to come from learned meaning, while the negation pair gets
  most of its similarity from shared surface form.

**Alternative explanations [Hypothesis].**
- The shared `query: ` prefix and `<s>`/`</s>` tokens (5 of 7–8 tokens in the one-word inputs) may
  inflate all scores for short texts. Testable: compare scores with and without the prefix, or on
  longer inputs.
- The pair ordering among ranks 5–9 (0.877–0.901) could change with another model, another
  phrasing, or even another random choice of example. Single pairs cannot separate those.

**Limitations.** One example per category; one model; English plus one Bengali sentence; no
measurement of variance across paraphrases.

**Engineering implications.**
- Do not interpret cosine as a probability or a percentage of meaning. Interpret scores only
  relative to other scores from the same model ([06 §6.14](06-engineering-implications.md#614-why-universal-similarity-thresholds-are-unreliable)).
- Embeddings cannot be trusted to distinguish negated or opposite statements: "the feature is
  enabled" vs "the feature is not enabled" may look like near-duplicates ([06 §6.12](06-engineering-implications.md#612-negation-ambiguity-and-exact-identifier-failure-modes)).

**Further questions.** Do larger models (bge-m3) separate negation better? How much of the floor
comes from the prefix? Do ten paraphrases of the same idea score consistently?

---

## Experiment 2: normalization

**Research question.** Does normalizing vectors change cosine similarity, dot product and
Euclidean distance, and do the unit-vector identities hold on real embeddings?

**Hypothesis [Theory].** Cosine is unchanged (it ignores length). The dot product becomes equal
to cosine. Euclidean distance changes, and becomes `√(2 − 2 cos)`
([02 §2.8–2.9](02-vector-mathematics.md#29-why-all-three-metrics-rank-identically-for-unit-vectors)).

**Setup.** The ten Experiment 1 pairs; every metric computed before and after `normalize`.
**Controlled variables:** as Experiment 1. **Input:** [data/experiments/pairs.json](../data/experiments/pairs.json).
**Reproduce:** `npm run exp:normalization` → [results/02-normalization.md](../results/02-normalization.md).

**Results [Measured].**

| Measure | Raw vectors | Normalized vectors |
|---|---|---|
| Vector length | 4.46 – 4.75 | 1.0000 |
| Cosine (all 10 pairs) | identical before and after, to 4 decimals | |
| Dot product, identity pair | 21.0850 | 1.0000 |
| Dot product, unrelated pair | 16.9456 | 0.8111 (= its cosine) |
| Euclidean, unrelated pair | 2.8101 | 0.6147 |
| `|‖u−v‖² − (2 − 2cos)|`, worst pair | | 2.05 × 10⁻¹⁵ |
| `|dot − cos|` on unit vectors, worst pair | | 1.55 × 10⁻¹⁵ |

**Observations [Measured].** Every theoretical prediction held. Raw vectors are not unit length:
this model's mean-pooled outputs have length ≈ 4.5–4.75, which is why raw dot products are ~17–21.

**Explanation [Theory].** Exactly the algebra in [02](02-vector-mathematics.md). The residuals are
float64 rounding.

**Limitations.** Ten pairs; magnitudes vary little in this sample (4.46–4.75), which _understates_
how much raw dot products can mislead with longer or more varied inputs (see Experiment 3).

**Engineering implications.** Normalize once when storing vectors, and you may use the cheapest
operation (dot product) with the semantics of cosine. Check whether your model or library already
normalizes; transformers.js does so only if asked (`normalize: true`).

---

## Experiment 3: ranking equivalence across metrics

**Research question.** Do cosine similarity, dot product and Euclidean distance produce the same
document rankings, on raw and on normalized vectors?

**Hypothesis [Theory].** Identical on normalized vectors (proof in [02 §2.9](02-vector-mathematics.md#29-why-all-three-metrics-rank-identically-for-unit-vectors)).
On raw vectors they may differ, by how much depending on how much vector lengths vary.

**Setup.** The 8 queries of [data/experiments/retrieval-queries.json](../data/experiments/retrieval-queries.json)
rank all 14 documents of [data/documents.json](../data/documents.json) with each metric; full
orderings compared using Kendall's τ (1 = identical order; each swapped pair lowers it).
**Controlled variables:** model, prefixes, corpus, queries.
**Reproduce:** `npm run exp:ranking` → [results/03-ranking-equivalence.md](../results/03-ranking-equivalence.md).

**Results [Measured].**

| | Identical to cosine ranking | Kendall's τ vs cosine |
|---|---|---|
| Normalized: dot | 8 / 8 queries | 1.0 |
| Normalized: Euclidean | 8 / 8 | 1.0 |
| Raw: dot | **0 / 8** | 0.52 – 0.76 |
| Raw: Euclidean | **0 / 8** | 0.80 – 0.96 |

- Raw document lengths ranged from 4.66 (`cap-theorem`) to 4.90 (`deadlocks`).
- In the raw dot-product top 3, `caching` (2nd-longest vector) appeared for all 8 queries and
  `deadlocks` (longest) for 7 of 8.
- For q8 the intended document (`jwt-authentication`) is 2nd by cosine but absent from the raw-dot top 3.

**Observations.** Theory held exactly for normalized vectors. On raw vectors, a length spread of
only about 5% (4.66 to 4.90) was enough to reorder every query's ranking under the dot product.

**Possible explanation [Interpretation].** Cosine scores for different documents are very close
together (Experiment 7: often within 0.01–0.05), so a 5% difference in length is larger than the
differences in angle, and the dot product's length term dominates.

**Alternative explanation [Hypothesis].** Document length in tokens might correlate with vector
length; if so, raw dot product would systematically favour certain kinds of documents. Not tested.

**Limitations.** 14 documents, 8 queries. Kendall's τ over the full list weights changes at the
bottom of the ranking as much as at the top, which matters less for top-K search.

**Engineering implications.** Never use raw dot product with a model trained on cosine similarity.
If a vector database is configured for "dot product", make sure vectors are normalized before
insertion; nothing will warn you if they are not.

---

## Experiment 4: dilution

**Research question.** How does adding irrelevant information to a document affect its
similarity to a query, and what happens beyond the input limit?

**Hypothesis [Theory].** With mean pooling, each unrelated sentence adds off-topic token vectors
to the average, so similarity falls as filler grows. Beyond 512 tokens, text is truncated, so
relevant content placed after the limit is lost completely.

**Setup.** Query _"How does a circuit breaker protect a system from a failing dependency?"_ against
the `circuit-breaker` document with 0, 1, 2, 4, 8 and 16 unrelated sentences (cooking, travel,
gardening) appended. Then the document combined with 4 repetitions of all 16 filler sentences
(about 860 filler tokens), placed before or after it. Rank = position among the 14 corpus documents
with this variant replacing the original.
**Controlled variables:** query, relevant text, filler order and content.
**Input:** [data/experiments/dilution.json](../data/experiments/dilution.json).
**Reproduce:** `npm run exp:dilution` → [results/04-dilution.md](../results/04-dilution.md).

**Results [Measured].**

| Variant | Tokens | Truncated | Cosine | Rank of 14 |
|---|---|---|---|---|
| original (+0) | 59 | no | 0.9151 | 1 |
| +1 sentence | 72 | no | 0.8953 | 1 |
| +2 | 89 | no | 0.8670 | 1 |
| +4 | 118 | no | 0.8512 | 1 |
| +8 | 171 | no | 0.8442 | 1 |
| +16 | 273 | no | 0.8268 | 4 |
| relevant, then long filler | 915 | yes | 0.8141 | 8 |
| long filler, then relevant | 915 | yes | 0.7820 | 14 |
| long filler only | 860 | yes | 0.7820 | 14 |

```mermaid
xychart-beta
    title "Cosine to query as unrelated sentences are appended"
    x-axis "sentences appended" [0, 1, 2, 4, 8, 16]
    y-axis "cosine" 0.80 --> 0.92
    line [0.9151, 0.8953, 0.8670, 0.8512, 0.8442, 0.8268]
```

**Observations [Measured].**
1. Similarity fell with every addition, steeply at first and then more slowly: −0.048 over the
   first two sentences, −0.023 over the next six, −0.017 over the eight after that.
2. The document stayed top-ranked through 8 appended sentences (171 tokens, about two-thirds
   filler) and dropped to 4th at 16.
3. With filler first, the score was **exactly** that of filler alone: the relevant text was
   truncated away and the model never saw it.
4. With the relevant text first, the document survived truncation but was diluted by about 450
   filler tokens, falling to rank 8.

**Explanation [Theory + Interpretation].** Observation 3 is pure theory: identical truncated input
gives an identical vector. Observations 1–2 fit the averaging intuition. The flattening curve fits
too: each extra sentence is a smaller share of a growing average. That intuition is a
simplification; contextual token vectors also change ([01 §1.7](01-embedding-fundamentals.md#17-pooling-and-text-aggregation)).

**Alternative explanation [Hypothesis].** Filler that is _related_ to other corpus documents
(rather than cooking) might move the document towards those documents and change ranks faster.

**Limitations.** One query, one document, one filler style; rank depends on how close the other
13 documents happen to be.

**Engineering implications.** Chunk size is a tradeoff: larger chunks carry more context but
dilute each fact; anything past the token limit is silently ignored. Truncation is silent in
transformers.js. This repository reports token counts and a `truncated` flag for that reason
([src/embed.ts](../src/embed.ts) `embed`; [05 §5.10](05-semantic-search.md#510-document-embedding-granularity)).

---

## Experiment 5: mixed-topic documents

**Research question.** How does semantic search behave when a document contains multiple
unrelated concepts?

**Hypothesis [Theory].** A merged document's vector lies roughly between its parts, so it scores
below each single-topic original for that topic's query, but may still rank high, and may surface
for queries related to _either_ part.

**Setup.** Two merged documents (`deadlocks` + `rate-limiting`; `jwt-authentication` +
`message-queues`) added to the corpus alongside the originals (16 documents); one query per topic.
**Input:** [data/experiments/mixed-topic.json](../data/experiments/mixed-topic.json).
**Reproduce:** `npm run exp:mixed-topic` → [results/05-mixed-topic.md](../results/05-mixed-topic.md).

**Results [Measured].**

| Query | Topic | Cosine original | Cosine merged | Rank original | Rank merged |
|---|---|---|---|---|---|
| How does a database resolve two transactions blocking each other? | deadlocks | 0.8969 | 0.8688 | 1 | 2 |
| How do servers throttle clients that send too many requests? | rate-limiting | 0.8731 | 0.8722 | 1 | 2 |
| How can a server trust a user's identity without looking up a session? | jwt-authentication | 0.8519 | 0.8368 | 4 | 8 |
| How can services communicate asynchronously? | message-queues | 0.8560 | 0.8276 | 1 | 4 |

For the JWT query, the top 3 were `horizontal-scaling` (0.8734), `merged:deadlocks+rate-limiting`
(0.8598) and `deadlocks` (0.8573). Neither the JWT document nor the JWT merge was among them.

**Observations [Measured].** In all four cases the merged document scored below the original. The
deadlocks + rate-limiting merge ranked 2nd for both its topics, and 2nd for the JWT query, which
neither of its parts is about.

**Possible explanations [Interpretation].** Averaging places a merged document "between" topics, close
enough to each to rank high in a small corpus. The JWT query's wording ("without looking up a
session") overlaps more with `horizontal-scaling` ("Session data must then live outside the
instances…") than with the JWT document. That is a retrieval failure caused by the _query_, which
mixed-topic documents then compound.

**Alternative explanation [Hypothesis].** The deadlocks + rate-limiting merge may rank high for many
queries simply because its parts (`deadlocks`) already sit near the centre of this corpus. Note
`deadlocks` also appears in many top-3 lists in Experiments 3 and 7. A "hub" effect like this is
known in high-dimensional nearest-neighbour search, but it is not established here.

**Limitations.** Two merges, four queries, 16 documents.

**Engineering implications.** Split documents into topic-coherent chunks; a chunk about two things
competes weakly for both and can intrude on unrelated queries ([05 §5.10](05-semantic-search.md#510-document-embedding-granularity)).

---

## Experiment 6: keyword versus semantic retrieval

**Research question.** For exact identifiers, does semantic retrieval find the right document as
reliably as exact keyword matching, and where does keyword matching fail?

**Hypothesis [Theory].** Exact matching finds identifiers perfectly when they appear verbatim.
Semantic search confuses near-identical identifiers (Experiment 1: 401 vs 403 at 0.9765). For
reworded queries, keyword matching fails and semantic search can succeed.

**Setup.** An 8-entry runbook corpus (error codes, function names, an incident id). 6 identifier
queries and 2 reworded "control" queries, ranked by cosine and by the naive keyword scorer
([src/keyword.ts](../src/keyword.ts) `keywordScore`: fraction of query words present verbatim).
Ties are reported, not broken.
**Input:** [data/experiments/keyword-lookup.json](../data/experiments/keyword-lookup.json).
**Reproduce:** `npm run exp:keyword` → [results/06-keyword-vs-semantic.md](../results/06-keyword-vs-semantic.md).

**Results [Measured].**

| Query | Intended | Semantic rank | Margin over best other | Keyword rank |
|---|---|---|---|---|
| ERR_AUTH_403 | err-auth-403 | **2** (401 ranked 1st) | −0.0151 | 1 |
| ERR_AUTH_401 | err-auth-401 | 1 | +0.0304 | 1 |
| ERR_DB_503 | err-db-503 | 1 | +0.0292 | 1 |
| calculateMonthlyExpenses | fn-expenses | 1 | +0.0216 | 1 |
| calculateMonthlyChurn | fn-churn | 1 | +0.0352 | 1 |
| INC-20417 | inc-20417 | 1 | +0.0271 | 1 |
| purchase rejected by the bank | err-pay-402 | 1 | +0.0192 | **2**: `fn-expenses` ranked 1st via the word "purchase" |
| user is logged in but not permitted to open this page | err-auth-403 | **2** (401 ranked 1st) | −0.0196 | 1, tied with all 7 others at score 0 |

**Observations [Measured].** Keyword matching: 6/6 identifiers correct, both reworded queries
failed (one matched the wrong document by a shared word, one matched nothing). Semantic search:
5/6 identifiers and 1/2 reworded queries correct, always by narrow margins (≤ 0.035).

**Possible explanations [Interpretation].** For identifiers, everything that distinguishes the
right document is one or two tokens inside a mostly shared string ([03 §3.3](03-embedding-models.md#33-tokenization-encoding-contextualisation-aggregation)).
Semantic search succeeded on five of them by small margins, not by a robust distinction. The
second control failing towards 401 suggests the model represents "authentication error" as a topic
without separating "not signed in" (401) from "signed in but forbidden" (403).

**Limitations.** Eight documents make keyword matching look better than it is at scale (fewer
accidental shared words) and make semantic margins look larger than they would be among
thousands of similar codes.

**Engineering implications.** For identifiers, codes, ticket numbers and symbol names, use exact or
lexical search; for reworded natural-language questions, semantic search; for both, hybrid
retrieval ([05 §5.13](05-semantic-search.md#513-choosing-exact-semantic-or-hybrid-retrieval)).

---

## Experiment 7: retrieval without shared words

**Research question.** Does semantic search rank the intended document highly when the query shares
no words with it?

**Hypothesis [Theory].** Semantic search can bridge vocabulary gaps (its main advantage over lexical
search), so the intended document should usually rank near the top, though not always first.

**Setup.** 8 queries, each written for one document. Before embedding, the script verifies that no
query shares a content word, or a 4-character word prefix, with its intended document, and aborts
otherwise ([src/keyword.ts](../src/keyword.ts) `sharedTerms`). All 14 documents ranked by cosine.
**Input:** [data/experiments/retrieval-queries.json](../data/experiments/retrieval-queries.json).
**Reproduce:** `npm run exp:retrieval` → [results/07-zero-overlap-retrieval.md](../results/07-zero-overlap-retrieval.md).

**Results [Measured].**

| Id | Query | Intended | Rank | Cosine | Top document (cosine) |
|---|---|---|---|---|---|
| q1 | my SELECT statements crawl as the dataset grows | db-indexing | 3 | 0.8202 | cap-theorem (0.8214) |
| q2 | reuse sockets to the SQL server rather than dialing for each call | connection-pooling | **1** | 0.8441 | |
| q3 | remember answers to costly calculations so they aren't recomputed | caching | **1** | 0.8518 | |
| q4 | prevent duplicate orders when a buyer clicks the button repeatedly | idempotency | 2 | 0.8312 | deadlocks (0.8517) |
| q5 | my API calls get rejected once I hammer the endpoint | rate-limiting | 6 | 0.8216 | retries-backoff (0.8430) |
| q6 | give up quickly on an unhealthy remote service to avoid cascading outages | circuit-breaker | 4 | 0.8224 | retries-backoff (0.8475) |
| q7 | nodes losing contact with each other and serving stale reads | cap-theorem | 3 | 0.8261 | circuit-breaker (0.8272) |
| q8 | proving who a caller is with a cryptographically stamped credential | jwt-authentication | 2 | 0.8022 | idempotency (0.8028) |

**Summary:** rank 1 for 2/8, top 3 for 6/8, mean reciprocal rank 0.51. Per query, the spread from best
to worst document was about 0.04–0.08; for q1 the top three were within 0.0012. Keyword matching
scored the intended document 0 for every query, by construction.

**Observations [Measured].** Semantic search placed the intended document in the top 3 for six of
eight queries with zero lexical overlap, something keyword search cannot do at all here. But it
ranked it first only twice, and the winning margins were often in the third or fourth decimal place.

**Possible explanations [Interpretation].** The corpus is 14 documents from one domain (backend
engineering), so all documents are fairly close to all queries and small differences decide.
`retries-backoff` beating `rate-limiting` (q5) and `circuit-breaker` (q6) is semantically
understandable: all three are about failing calls. The model sees topic, not the precise mechanism
asked about.

**Alternative explanations [Hypothesis].** The queries are informal and indirect by design; a more
direct phrasing would likely rank better. A larger model might separate close topics better.

**Limitations.** 8 hand-written queries, one relevant document each, written by the person who wrote
the corpus. **Not a quality measurement**: it would take hundreds of independently written queries
to estimate retrieval quality ([06 §6.16](06-engineering-implications.md#616-how-retrieval-quality-should-be-evaluated)).

**Engineering implications.** Semantic search is a strong _candidate generator_ (top 3–10) and a weak
_decider_ (top 1). Return several results, or re-rank them, rather than trusting the first.

---

## Experiment 8: latency

**Research question.** How long do model loading, embedding generation and similarity calculation
each take, and how do they compare?

**Hypothesis [Theory].** Loading weights dominates cold start; inference costs milliseconds;
similarity costs microseconds (O(d), [02 §2.10](02-vector-mathematics.md#210-computational-complexity));
batching amortises per-call overhead.

**Setup.** Cold start: 5 fresh processes, each importing the library, loading the model and
embedding one short text (model already downloaded). Warm inference: 20 runs at batch sizes 1, 8
and 14 after 3 warm-up runs. Similarity: each operation timed **in its own fresh process**,
10,000 calls × 5 repeats.
**Reproduce:** `npm run exp:latency` → [results/08-latency.md](../results/08-latency.md).

**Results [Measured]** (medians; min–max in the results file):

| Stage | Time |
|---|---|
| First-ever run: download + load (Phase 2 smoke test, one observation) | ~213 s |
| Import transformers.js | 157 ms |
| Load model (cold start, from disk) | 795 ms |
| First inference, one short text | 3.7 ms |
| Warm inference, 1 text | 4.1 ms |
| Warm inference, 8 texts | 22.8 ms (2.8 ms per text) |
| Warm inference, 14 texts | 38.6 ms (2.8 ms per text) |
| Cosine, raw vectors | 1.38 µs |
| Dot product, normalized vectors | 0.55 µs |
| Euclidean distance | 0.54 µs |
| Brute-force top-3 over 14 documents | 19.7 µs |

**Observations [Measured].**
1. Cold start is dominated by loading weights (~0.8 s), not by the first inference.
2. Batching cut per-text cost by about a third (4.1 → 2.8 ms).
3. One query embedding (≈4 ms) costs about as much as 7,500 dot products (at 0.55 µs each).
4. Cosine costs ≈2.5× a dot product: three passes vs one ([02 §2.10](02-vector-mathematics.md#210-computational-complexity)).

**A measurement error found and fixed.** The first run timed all similarity operations in one
process and reported dot product as twice as slow as Euclidean distance, which contradicts the
arithmetic. Investigation showed two separate artefacts:
- V8 optimised the shared timing loop for whichever function was measured first and slowed down
  for later ones (first-measured ≈ 0.52 µs, later ≈ 1.17 µs, regardless of the operation).
- `normalize` produced "holey" arrays, making dot products on normalized vectors 2.3× slower
  (1.20 vs 0.54 µs when isolated).

Both were fixed (commits `ee0cc93`, `74f201f`); the numbers above are from the corrected run.
**Lesson:** micro-benchmarks measure the benchmark harness as much as the code. When a result
contradicts simple arithmetic, suspect the measurement first.

**Limitations.** One machine (Apple M4 Pro, CPU only), short texts. Inference cost grows with input
length; these numbers are for texts of about 10–60 tokens.

**Engineering implications.** Load the model once per process and keep it warm; batch at indexing
time; for small corpora the similarity search is negligible next to embedding the query
([05 §5.9](05-semantic-search.md#59-time-and-space-complexity), [06 §6.8](06-engineering-implications.md#68-search-latency-and-scalability)).

---

## Summary

| Finding | Evidence | Kind |
|---|---|---|
| Scores for this model lie in roughly 0.76–1.0; "unrelated" is ~0.8, not 0 | Exp 1, 7 | Measured |
| Negation and antonyms score as near-duplicates | Exp 1 | Measured (one pair each) |
| Near-identical identifiers are near-identical vectors; 403 retrieved 401 | Exp 1, 6 | Measured |
| Cross-lingual matching (English ↔ Bengali) worked for one sentence | Exp 1 | Measured (one pair) |
| Normalization: cosine unchanged; dot = cosine; distance = √(2 − 2cos) | Exp 2 | Theory, confirmed |
| Metrics agree on normalized vectors, disagree on raw ones | Exp 3 | Theory, confirmed |
| Unrelated text dilutes similarity; text beyond 512 tokens is ignored | Exp 4 | Measured / theory |
| Mixed-topic chunks score lower for each topic and can intrude elsewhere | Exp 5 | Measured (small sample) |
| Exact matching wins for identifiers; semantic wins for rewordings | Exp 6 | Measured (small sample) |
| Semantic search bridges vocabulary gaps but often not to rank 1 | Exp 7 | Measured (8 queries) |
| Model load ≫ inference ≫ similarity | Exp 8 | Measured |

## Open questions

These would need further experiments; none is answered by the data here.

1. How much of the high score floor comes from the shared prefix and special tokens rather than the
   training temperature? (Compare with and without prefixes, and against longer inputs.)
2. Does a larger model (e.g. bge-m3) separate negation, antonyms and identifiers better?
3. Is there a "hub" effect, where some documents (here `deadlocks`) are near many queries regardless of topic?
4. Does vector length correlate with token count or topic?
5. How do these findings change with quantised (int8) weights?
6. What would retrieval quality look like on hundreds of independently written queries?

Exercises that explore these are in [07 – Learning exercises](07-learning-exercises.md).
