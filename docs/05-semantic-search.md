# 5. Semantic search

> **Reading order:** after [04 – Experiments and findings](04-experiments-and-findings.md). Next: [06 – Engineering implications](06-engineering-implications.md).
> **Code:** [src/document-index.ts](../src/document-index.ts) (indexing), [src/cache.ts](../src/cache.ts) (caching),
> [src/retrieval.ts](../src/retrieval.ts) (ranking), [scripts/search.ts](../scripts/search.ts) and [scripts/index-documents.ts](../scripts/index-documents.ts) (entry points).

This document explains retrieval from first principles, then maps each concept onto the
repository's deliberately minimal implementation: no vector database, no framework, about 150
lines.

---

## 5.1 The information retrieval problem

Given a collection of documents and a user's need, expressed as a short query, return the documents
that satisfy the need, best first. Three things make this hard:

1. **The query is a lossy description of the need.** _"my API calls get rejected"_ might mean rate
   limiting, authentication or validation.
2. **Relevance is a human judgement.** No score computed from text alone _is_ relevance; scores are
   proxies for it.
3. **The collection is large,** so every query must be cheap compared to reading every document.

Every retrieval system is a proxy for relevance plus a strategy for computing it cheaply. Lexical
and semantic search differ in the proxy.

## 5.2 Lexical search versus semantic search

| | Lexical (keyword) search | Semantic (embedding) search |
|---|---|---|
| Proxy for relevance | shared words, weighted by rarity (TF-IDF, BM25) | closeness of embedding vectors |
| Representation | sparse: one dimension per vocabulary word | dense: 384 learned dimensions |
| Matches | exact strings (after normalisation such as lower-casing, stemming) | meanings as learned by the model |
| Explainable? | yes: "it contains the words X and Y" | weakly: "the vectors are close" |
| Needs a model? | no | yes, and its vectors are tied to it |
| In this repository | [src/keyword.ts](../src/keyword.ts) `keywordScore` (deliberately naive: no weighting, no stemming) | [src/retrieval.ts](../src/retrieval.ts) `rankDocuments` |

### Why exact keyword matching can miss relevant information

The **vocabulary mismatch problem:** people describe the same thing with different words. In
Experiment 7, eight queries were written to share no content words with their intended documents, and
keyword matching scored every intended document 0. Semantic search placed it in the top 3 for six of
the eight ([04 – Experiment 7](04-experiments-and-findings.md#experiment-7-retrieval-without-shared-words)).

Keyword matching can also match the **wrong** document through an incidental shared word: the query
_"purchase rejected by the bank"_ matched a document about _purchase orders_ rather than the
declined-card entry ([04 – Experiment 6](04-experiments-and-findings.md#experiment-6-keyword-versus-semantic-retrieval)).

### Why semantic search can retrieve irrelevant information

The embedding captures **topic and general meaning**, and compresses away fine distinctions
([01 §1.9](01-embedding-fundamentals.md#19-what-embeddings-preserve-and-what-they-can-lose)). So
semantic search returns documents that are _about the same kind of thing_, which is not the same as
_answering the question_:

- `ERR_AUTH_403` retrieved the `ERR_AUTH_401` entry first (Experiment 6).
- _"my API calls get rejected once I hammer the endpoint"_ ranked `retries-backoff` above
  `rate-limiting`: same neighbourhood (failing calls), wrong mechanism (Experiment 7).
- Negated statements are near-duplicates of their positive forms (Experiment 1).
- **Every** document gets a score, and there is no natural "nothing relevant" signal: the least
  relevant document in Experiment 7 still scored about 0.76.

## 5.3 Document representation and query representation

Documents and queries are both embedded into the same space, but they are different kinds of text:
documents are long and declarative, queries short and often questions. **Asymmetric** models handle
this explicitly. E5 marks them with different prefixes, `passage: ` and `query: `
([03 §3.3](03-embedding-models.md#33-tokenization-encoding-contextualisation-aggregation)), and was
trained on (query, passage) pairs to map a question near its answer, not near other questions.

This repository embeds documents with `embed(texts, 'passage')` ([src/document-index.ts](../src/document-index.ts))
and queries with `embed([query], 'query')` ([scripts/search.ts](../scripts/search.ts)).

## 5.4 Indexing-time versus query-time operations

Retrieval splits into work done **once per document** (indexing) and work done **once per query**.
The whole point of an index is to move cost from the second to the first.

```mermaid
flowchart TB
    subgraph indexing["Indexing time (npm run index): once per document change"]
        D["data/documents.json"] --> K["cacheKey(model, 'passage: ', text)<br/>src/cache.ts"]
        K --> H{"in .cache/embeddings.json?"}
        H -- yes --> V["reuse stored vector"]
        H -- no --> E["embed(missing, 'passage')<br/>src/embed.ts (one batch)"]
        E --> S["store vector under key;<br/>prune keys no longer used"]
        S --> V
    end
    subgraph query["Query time (npm run search): once per query"]
        Q["query text"] --> QE["embed([query], 'query')"]
        QE --> R["rankDocuments(queryVector, documents, k)<br/>src/retrieval.ts"]
        V --> R
        R --> O["top-K: rank, score, id, original text"]
    end
```

| | Indexing time | Query time |
|---|---|---|
| Runs | when documents or the model change | on every query |
| Main cost | embedding every new or changed document (~2.8 ms each in batches, Experiment 8) | embedding the query (~4 ms) plus scoring every document (~1.4 µs each) |
| Code | `buildIndex` in [src/document-index.ts](../src/document-index.ts) | [scripts/search.ts](../scripts/search.ts) → `rankDocuments` |

`npm run search` calls `buildIndex` first, which embeds only cache misses. So a search can never
run against vectors for outdated text, and costs nothing extra when the index is up to date.

## 5.5 Embedding caching and invalidation

Embedding is the expensive step, so vectors are cached on disk in `.cache/embeddings.json`. The
hard question in any cache is **when an entry becomes wrong**. A stored vector is valid only for:

- the **exact text** it was computed from;
- the **exact model**: id, revision, weight precision (dtype) and pooling;
- the **inference library version** (transformers.js), which performs tokenization and pooling;
- the **exact prefix** (role) used.

The cache key is a SHA-256 hash of all of them together ([src/cache.ts](../src/cache.ts) `cacheKey`):

```ts
sha256(JSON.stringify({ model: { id, revision, dtype, pooling, library }, prefix, text }))
```

This is **content addressing**: the key _is_ a fingerprint of everything that determines the value.
Consequences:

- **No invalidation logic is needed.** Edit a document, and its new text has a new key; the old
  vector is never looked up again. Change the model revision, and every key changes.
- **Unchanged documents are free.** Edit one of 14 documents and `npm run index` reports 13 cache
  hits, 1 miss.
- **Stale entries are pruned** on every index build, so the file holds only current vectors
  (`pruneCache`).

Tested without the model, using a fake embedder, in [test/unit/cache.test.ts](../test/unit/cache.test.ts):
text change, prefix change, model id/revision/dtype/pooling/library-version change, partial
re-embedding and pruning. The whole indexing path (`buildIndex` reading documents, embedding misses,
writing and pruning the cache file) is tested the same way in
[test/unit/document-index.test.ts](../test/unit/document-index.test.ts).

**Deliberately not handled** (fine for a learning repository, not for production): concurrent
writers, partial writes on crash (a corrupt file is treated as empty and rebuilt), and storage
efficiency. JSON stores each number as about 20 characters: the 14-vector cache file is 109,619
bytes, about 5× the 21,504 bytes those vectors occupy as float32.

## 5.6 Brute-force nearest-neighbour search

**Nearest-neighbour search:** find the stored vectors closest to a query vector.
**Brute force (exact search):** compute the similarity to _every_ stored vector, then sort.

```ts
// src/retrieval.ts, rankDocuments (simplified)
const scored = documents.map((doc) => ({ ...doc, score: cosineSimilarity(query, doc.vector) }));
scored.sort((a, b) => b.score - a.score || a.id.localeCompare(b.id));
return scored.slice(0, k);
```

It is **exact**: it always returns the true top K under the chosen metric. Its weakness is only cost,
which grows linearly with the collection (§5.9). For 14 documents it took about 20 µs (Experiment 8),
roughly 200 times less than embedding the query.

## 5.7 Top-K retrieval, scoring and ranking

**Top-K** returns the K highest-scoring documents (`--k`, default 3, in `npm run search`). Choosing K
trades recall (did we include the relevant document?) for noise (how much irrelevant text comes
along?). Experiment 7 is a direct argument for K > 1: the intended document was first for only 2 of 8
queries but in the top 3 for 6 of 8.

**Scoring** depends on the metric. Cosine and dot product: higher is closer. Euclidean: lower is closer,
so it sorts ascending (`rankDocuments` handles both).

**Ties** are broken by document id so that results are deterministic (unit test _"breaks ties
deterministically by id"_). Without that, two runs could order equal scores differently.

**Scores rank; they do not certify.** A result's score says how it compares with the other documents
for this query, under this model. It is not a probability of relevance, and it is not comparable
across queries or models ([06 §6.14](06-engineering-implications.md#614-why-universal-similarity-thresholds-are-unreliable)).

## 5.8 How the concepts map to the implementation

| Concept | Where | Notes |
|---|---|---|
| Corpus | [data/documents.json](../data/documents.json) | 14 short backend-engineering documents |
| Document representation | `embed(texts, 'passage')` in [src/embed.ts](../src/embed.ts) | mean-pooled, unnormalized |
| Query representation | `embed([query], 'query')` in [scripts/search.ts](../scripts/search.ts) | |
| Index build | `buildIndex` in [src/document-index.ts](../src/document-index.ts) | embeds cache misses only |
| Cache key and invalidation | `cacheKey`, `embedWithCache`, `pruneCache` in [src/cache.ts](../src/cache.ts) | content addressing (§5.5) |
| Brute-force scoring and top-K | `rankDocuments` in [src/retrieval.ts](../src/retrieval.ts) | any of three metrics; deterministic ties |
| Lexical baseline | `keywordScore`, `rankByKeyword` in [src/keyword.ts](../src/keyword.ts) | for comparison only |
| Entry points | `npm run index`, `npm run search -- "<query>" [--k N] [--metric cosine\|dot\|euclidean]` | |

## 5.9 Time and space complexity

For `N` documents with `d`-dimensional vectors and top-`K` retrieval:

| | Cost | This repository (N = 14, d = 384) |
|---|---|---|
| Index build | N embeddings | ~40 ms (14 texts in one batch) |
| Index storage | N·d numbers: 4·N·d bytes as float32 | 21.5 KB as float32; 110 KB as JSON |
| Query: embed | one embedding, independent of N | ~4 ms |
| Query: score | N similarity computations: O(N·d) | 14 × ~1.4 µs |
| Query: rank | sort O(N log N); a size-K heap would make it O(N log K) | negligible |

**Extrapolation** (arithmetic from the measured per-operation costs, not measured at scale): at one
million documents, float32 storage is 1.5 GB, and scoring one query with the dot product on
normalized vectors (≈0.56 µs) takes about 0.56 s on a single core of this laptop, before the sort.
That is the point where brute force stops being enough for interactive search, and where §5.12
begins.

## 5.10 Document embedding granularity

**Granularity** is how much text goes into one vector: a sentence, a paragraph, a section, a file. It
is one of the most consequential design decisions in a retrieval system, and the experiments show both
of its failure modes:

- **Too much text per vector: dilution.** Appending unrelated sentences lowered the relevant
  document's score with every addition and eventually its rank (1st → 4th at 16 sentences)
  ([Experiment 4](04-experiments-and-findings.md#experiment-4-dilution)).
- **More than one topic per vector: mixed signals.** Merged two-topic documents scored below each
  single-topic original, and one ranked 2nd for a query about neither of its topics
  ([Experiment 5](04-experiments-and-findings.md#experiment-5-mixed-topic-documents)).
- **Beyond the input limit: silent loss.** Text after token 512 is ignored. In Experiment 4, a document
  with its relevant part at the end became indistinguishable from pure filler.
- **Too little text per vector: lost context.** A sentence such as _"It is then dropped."_ is
  meaningless without its neighbours. (Not measured here; a standard consideration.)

**Practical approach:** split documents into topic-coherent chunks well under the model's limit
(often a few hundred tokens), along natural boundaries (sections, paragraphs, functions); attach
metadata such as title and source so a chunk can be traced and filtered; check token counts, because
truncation will not warn you (this repository reports them: `embed` returns `tokenCounts` and
`truncated`).

## 5.11 Semantic search and RAG

**Retrieval-Augmented Generation** (Lewis et al., 2020) combines a retriever with a generative LLM:

```mermaid
flowchart LR
    U["user question"] --> R["retrieve top-K chunks<br/>(semantic, lexical or hybrid)"]
    R --> P["prompt = instructions + chunks + question"]
    P --> L["LLM generates an answer<br/>grounded in the chunks"]
```

The LLM can only use what retrieval puts in front of it. Every failure mode in this repository
therefore becomes a **RAG failure mode**: retrieve `ERR_AUTH_401` for a question about 403 and the LLM
will confidently explain the wrong error; retrieve "do not allow expired tokens" for "allow expired
tokens" and it may state the opposite policy. Retrieval quality bounds answer quality.

This repository implements the "R" only. [06](06-engineering-implications.md) discusses how retrieval
choices affect coding agents and other RAG systems.

## 5.12 Approximate nearest-neighbour search and vector databases (introduction)

When brute force is too slow, **approximate nearest-neighbour (ANN)** indexes trade a little accuracy
for a lot of speed: instead of scoring every vector, they score a cleverly chosen subset.

- **HNSW** (Malkov & Yashunin, 2016) builds a multi-layer graph linking each vector to some of its
  neighbours; search walks the graph from coarse to fine, visiting a small fraction of vectors.
- **IVF** (inverted file) clusters vectors and only searches the clusters nearest the query.
- **Quantisation** (e.g. product quantisation) compresses vectors to save memory and speed up
  distance computation, at some loss of precision.

"Approximate" means **recall below 100%**: sometimes the true nearest neighbour is missed. That is
measured as recall@K against brute-force results, which is one reason brute force stays useful as a
reference.

A **vector database** packages an ANN index with storage, filtering by metadata, updates, replication
and access control. It is the right tool at scale and an unnecessary one for 14, or even 50,000,
documents. Neither is implemented here (project constraint), but the concepts (indexing time vs query
time, metrics, normalization, cache invalidation) are exactly the ones a vector database automates.

## 5.13 Choosing exact, semantic or hybrid retrieval

| Situation | Use | Evidence or reason |
|---|---|---|
| Identifiers, error codes, ticket ids, symbol names, version numbers | **Exact / lexical** | Exp 6: keyword 6/6, semantic confused 401/403 |
| Natural-language questions whose wording differs from the documents | **Semantic** | Exp 7: top 3 for 6/8 with zero shared words; keyword 0 |
| Both kinds of query against the same corpus (most real systems) | **Hybrid** | Combine lexical and semantic rankings, e.g. reciprocal rank fusion |
| Negation, permissions, numbers or logic matter | **Exact or structured**, possibly with semantic as a candidate generator | Exp 1: negation ≈ near-duplicate |
| Small, stable corpus with known queries | Exact, a lookup table, or nothing clever | Embeddings add a model, a cache and invalidation |
| Need explainable results (audit, compliance) | Lexical or structured | "Because the vectors are close" is not an explanation |

**Hybrid retrieval** runs both searches and merges the results. A simple, robust merge is
**reciprocal rank fusion**: each document scores `Σ 1/(c + rank)` over the result lists (c is a
constant, commonly 60), which needs no score calibration between the two systems. A **re-ranker**
(a cross-encoder model that reads query and document together) can then reorder the merged top 20–100
more precisely than either retriever. Neither is implemented here; both are natural extensions
([07 – Advanced exercises](07-learning-exercises.md#advanced)).

## References

- Manning, C., Raghavan, P., Schütze, H. (2008). _Introduction to Information Retrieval_. Cambridge University Press. Free online: [nlp.stanford.edu/IR-book](https://nlp.stanford.edu/IR-book/)
- Robertson, S., Zaragoza, H. (2009). _The Probabilistic Relevance Framework: BM25 and Beyond_. Foundations and Trends in IR 3(4).
- Karpukhin, V. et al. (2020). _Dense Passage Retrieval for Open-Domain Question Answering_. [arXiv:2004.04906](https://arxiv.org/abs/2004.04906)
- Lewis, P. et al. (2020). _Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks_. [arXiv:2005.11401](https://arxiv.org/abs/2005.11401)
- Malkov, Y., Yashunin, D. (2016). _Efficient and robust approximate nearest neighbor search using Hierarchical Navigable Small World graphs_. [arXiv:1603.09320](https://arxiv.org/abs/1603.09320)
- Johnson, J., Douze, M., Jégou, H. (2017). _Billion-scale similarity search with GPUs_ (FAISS). [arXiv:1702.08734](https://arxiv.org/abs/1702.08734)
- Cormack, G., Clarke, C., Büttcher, S. (2009). _Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods_. SIGIR 2009.

_Cited from the author's knowledge of the literature; verify specific claims against the sources._
