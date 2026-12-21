# 6. Engineering implications

> **Reading order:** after [05 – Semantic search](05-semantic-search.md). Next: [07 – Learning exercises](07-learning-exercises.md).

This document connects the experiments to decisions engineers make when building AI systems,
especially retrieval for coding agents and RAG over technical documentation. Each major
recommendation uses the same structure:

> **Recommendation.** What to do.
> **Why:** the reasoning and evidence. **Assumes:** conditions under which it holds.
> **Tradeoff:** what it costs. **Does not apply when:** the exceptions.

Evidence tags refer to [04 – Experiments and findings](04-experiments-and-findings.md). Recommendations
are engineering judgement built on that evidence and on general practice; the experiments alone are
too small to prove them.

---

## 6.1 Semantic retrieval for coding agents

A coding agent (an LLM that reads and edits a repository) cannot read the whole codebase each
turn. It must **select context**: which files, functions and documents to read. Semantic search is
one way to find candidates for questions like _"where do we handle expired sessions?"_, where the
code may say `isTokenStale()` and never "expired session".

> **Recommendation.** Use semantic search to _propose_ candidate locations for conceptual questions;
> use exact tools to _confirm_ and to navigate.
> **Why:** Exp 7 shows semantic search bridging vocabulary gaps (top 3 for 6/8 with zero shared words)
> but rarely deciding correctly at rank 1 (2/8). Exp 6 shows it confusing near-identical identifiers.
> **Assumes:** the agent can afford to read several candidates.
> **Tradeoff:** an embedding index to build and keep fresh (§6.9).
> **Does not apply when:** the question names a symbol (`grep` is faster and exact), or the repository
> is small enough to list and skim.

## 6.2 File-level versus function-level embeddings

| | File-level vectors | Function/class-level vectors |
|---|---|---|
| Number of vectors | one per file | many per file |
| Topic coherence | low: files mix imports, helpers, several concerns | high |
| Dilution | high: a 600-line file averages everything (Exp 4) | low |
| Truncation risk | high: long files exceed 512 tokens, and the tail is silently lost | low |
| Context returned to the agent | the whole file (expensive) | the relevant unit (cheap), plus a pointer to its file |

> **Recommendation.** Embed at the level of syntactic units (functions, classes, sections of docs),
> keep each chunk under the model's token limit, and attach the file path and symbol name as metadata.
> **Why:** Exp 4 (dilution, truncation) and Exp 5 (mixed topics) both penalise large, multi-topic
> chunks.
> **Assumes:** a parser for the language (see §6.4) so chunks follow real boundaries.
> **Tradeoff:** more vectors to store and refresh; small units lose surrounding context (e.g. which
> class a method belongs to). Prepending the file and class name to each chunk is a common mitigation.
> **Does not apply when:** files are small and single-purpose (many configuration files), or the
> question is about a file as a whole ("what does this module do?"), where a file-level summary vector
> can complement unit-level ones.

## 6.3 Repository context selection

Retrieval is only the first step. The agent's real problem is **choosing what to read within a
budget**. A robust pipeline combines several signals:

1. **Explicit signals first:** files the user named, files open in the editor, the current diff,
   stack traces in the error message. These are exact and cheap.
2. **Structural expansion:** definitions and callers of symbols in those files (§6.4).
3. **Semantic candidates:** embedding search for the conceptual parts of the request.
4. **Lexical candidates:** search for identifiers, error strings, config keys mentioned in the request.
5. **Rank, de-duplicate, fit to budget** (§6.5).

Semantic search is one input among several, valuable precisely where the others fail (no shared
vocabulary), weakest where they are strongest (exact names).

## 6.4 Exact symbol search, AST analysis and language servers versus semantic search

| Tool | Answers | Strength | Weakness |
|---|---|---|---|
| Exact text search (`grep`, ripgrep) | "where does this string occur?" | exact, fast, no index needed | misses synonyms; noisy for common words |
| AST analysis (tree-sitter etc.) | "what functions, classes, imports exist?" | understands syntax; precise chunk boundaries | no notion of meaning |
| Language server (LSP) | "where is this defined? who calls it? what type is it?" | resolves names through imports, overloads, scopes | per-language; needs a working build environment |
| Semantic search | "what code is _about_ this concept?" | bridges vocabulary gaps | approximate; confuses near-identical names (Exp 6) |

> **Recommendation.** Never use semantic search for questions that exact or structural tools answer:
> definitions, references, call graphs, usages of an identifier, error-code lookups.
> **Why:** Exp 6. `ERR_AUTH_403` retrieved `ERR_AUTH_401` first; identifiers differing in one token
> score as near-duplicates (Exp 1: 0.9765). An LSP answers "who calls `chargeCustomer`?" correctly; an
> embedding can only say which code looks similar.
> **Assumes:** the tools are available for the language.
> **Does not apply when:** the agent is exploring an unfamiliar codebase without knowing any names yet.
> Then semantic search is how it finds the first name to follow.

## 6.5 Context-window utilization

An LLM's context window is finite and, in practice, quality degrades as it fills with marginal
material. Retrieval that returns ten mediocre chunks can produce a _worse_ answer than three good ones.

> **Recommendation.** Retrieve generously (top 10–50), then **re-rank and cut** to a token budget,
> preferring small, coherent chunks. Show retrieval scores and sources to whatever consumes them.
> **Why:** Exp 7: the right document was often 2nd–6th, so a small K misses it. But Exp 5: a mixed
> chunk can intrude on unrelated queries, so a large K adds noise.
> **Tradeoff:** a re-ranking step (latency, another model).
> **Does not apply when:** the corpus is small enough to include in full; then retrieval is
> unnecessary.

## 6.6 Embedding generation costs

Measured on one laptop CPU (Exp 8): ~2.8–2.9 ms per short text in batches, after a ~0.8 s model load.
Back-of-envelope for **re-embedding** a repository of 50,000 functions averaging ~150 tokens
(extrapolation; longer inputs cost more per text than the short texts measured):

- local CPU: on the order of minutes to tens of minutes, single process;
- hosted API: priced per token, so the full corpus costs on every full re-embedding.

> **Recommendation.** Make indexing **incremental**: embed only new and changed content (§6.9).
> Batch at indexing time.
> **Why:** Exp 8: batching cut per-text cost by a third; the content-addressed cache
> ([05 §5.5](05-semantic-search.md#55-embedding-caching-and-invalidation)) re-embeds only what changed.
> **Does not apply when:** you are migrating models (§6.11): then everything must be re-embedded anyway.

## 6.7 Storage requirements

`N × d × bytes-per-number`. For float32 and d = 384: 1.5 KB per vector, so **1.5 GB per million
chunks**. At d = 1024 (bge-m3): 4 KB per vector, 4 GB per million. Plus the original text, metadata
and index structures.

Choices that change this by large factors:

- **Encoding:** this repository's JSON cache uses ~5× the bytes of float32 (measured:
  [05 §5.5](05-semantic-search.md#55-embedding-caching-and-invalidation)). Fine for 14 documents,
  wasteful for millions. Use binary formats at scale.
- **Precision:** float16 halves storage, int8 quarters it, binary quantisation goes further, each with
  some loss of ranking accuracy. Measure the loss on your own queries.
- **Dimensions:** some newer models allow truncating vectors to fewer dimensions with modest loss
  (Matryoshka representation learning). Model-specific; not applicable to E5-small.

## 6.8 Search latency and scalability

Measured costs per query (Exp 8): embed the query ≈ 4 ms; score one document ≈ 0.56 µs (dot product
on normalized vectors). So brute force is dominated by query embedding until roughly **7,500
documents**, and adds about 0.56 s per million documents on one core.

```mermaid
flowchart LR
    A["< ~10⁴ vectors"] -->|"brute force:<br/>simple, exact"| B["in-process arrays"]
    C["~10⁴ – 10⁶"] -->|"brute force still viable<br/>with float32 arrays,<br/>SIMD, multiple cores"| D["optimised exact search<br/>(e.g. a library like FAISS flat index)"]
    E["> ~10⁶, or<br/>strict latency SLOs"] -->|"approximate search"| F["HNSW / IVF index<br/>or a vector database"]
```

The thresholds are rough orders of magnitude, extrapolated from this repository's measurements, not
measured boundaries; they depend on hardware, `d`, latency targets and query volume.

> **Recommendation.** Start with brute force; move to approximate search only when measured latency
> or cost requires it.
> **Why:** brute force is exact, has no index to build, tune or keep consistent, and is far faster
> than intuition suggests (Exp 8).
> **Tradeoff:** linear cost growth.
> **Does not apply when:** the corpus is already large or growing fast, or many queries per second
> must be served: plan the ANN or vector-database path early. ANN indexes also complicate updates
> and deletions (§6.9).

## 6.9 Index freshness and incremental indexing

An index describes the corpus at the time it was built. Code and documentation change constantly; a
stale index returns deleted functions and misses new ones. For a coding agent that is not a minor
inaccuracy: it can lead the agent to edit code that no longer exists.

> **Recommendation.** Key every vector by a hash of (content, model identity) as this repository
> does, and re-index on change: per commit, or on file save for local tools.
> **Why:** content addressing makes "what changed?" a cache lookup; no timestamps or change
> tracking can drift out of sync ([05 §5.5](05-semantic-search.md#55-embedding-caching-and-invalidation)).
> **Assumes:** a cheap way to enumerate current content (a git tree, a file walk, a CMS change feed).
> **Tradeoff:** deletions need pruning (`pruneCache`); in ANN indexes deletions are often
> expensive or leave tombstones.
> **Does not apply when:** the corpus is immutable (an archive), so building once is enough.

In distributed systems, treat the index as a **derived view** of a source of truth, like a search
index fed from a database via change data capture: it may lag, it can be rebuilt from scratch, and
consumers should tolerate staleness or check the source before acting.

## 6.10 Multilingual retrieval

Exp 1 measured an English sentence and its Bengali translation at 0.9007, above an English paraphrase.
One pair suggests cross-lingual retrieval is _possible_ with this model; it does not establish quality.

> **Recommendation.** If users query in several languages, choose a model trained multilingually and
> **evaluate per language** on real queries; do not assume parity with English.
> **Why:** the model card warns of degradation for lower-resource languages; aggregate benchmarks
> hide per-language gaps.
> **Alternative:** translate queries (or documents) into one language first. That costs a
> translation step and adds error, but lets you use a stronger monolingual model.
> **Does not apply when:** all content and users share one language; then a monolingual model is
> usually stronger at the same size.

## 6.11 Embedding model migration

Vectors from different models (or settings) are incompatible ([03 §3.9](03-embedding-models.md#39-vectors-from-different-models-are-not-comparable)).
A migration is therefore a **full re-index**, like a database schema change that rewrites every row.

> **Recommendation.** Migrate with a dual index: build the new index alongside the old, evaluate both
> on the same query set (§6.16), switch reads, then delete the old one. Store model identity with every
> vector, and refuse to compare vectors with different identities.
> **Why:** mixing vectors fails _silently_: dimensions may even match.
> **Tradeoff:** temporarily double the storage and indexing compute.
> **Does not apply when:** the index is small enough to rebuild in place during a maintenance window.

## 6.12 Negation, ambiguity and exact-identifier failure modes

| Failure | Measured | Backend example where it bites |
|---|---|---|
| Negation | "Allow expired tokens" vs "Do not allow expired tokens": 0.9598 (Exp 1) | A policy RAG bot retrieves the opposite rule and states it confidently |
| Antonyms | "Increase memory usage" vs "Decrease memory usage": 0.9545 (Exp 1) | Retrieving the runbook for scaling _down_ when the alert says scale _up_ |
| Near-identical identifiers | `ERR_AUTH_401` vs `ERR_AUTH_403`: 0.9765; wrong document first (Exp 1, 6) | Incident triage surfaces the wrong error's remediation |
| Ambiguity | "Bank account" vs "River bank": 0.8992, about as close as a true paraphrase (Exp 1) | "Pool" (connection pool, thread pool, IP pool) across a large monorepo |
| Truncation | relevant text after 512 tokens: invisible (Exp 4) | Long design documents whose key decision is at the end |

> **Recommendation.** Where any of these distinctions is load-bearing (permissions, safety policies,
> error codes, versions), do not let embedding similarity decide. Use exact or structured retrieval,
> or use embeddings to fetch candidates and an exact check or a re-ranker (or the LLM, with the full
> text) to decide.
> **Does not apply when:** the distinction does not matter for the task (e.g. clustering support
> tickets by topic, where "can't log in" and "can log in but slowly" may reasonably group together).

## 6.13 Semantic similarity versus logical equivalence

Similarity measures **closeness in the model's space**, which training aligned with "texts that tend
to go together". Logical equivalence means two statements are true in exactly the same situations.
They come apart in both directions:

- **Similar but not equivalent:** negations and antonyms (Exp 1); "retries are idempotent" vs "retries
  are not idempotent".
- **Equivalent but less similar:** a statement and its correctly reworded form ("Reduce database
  latency" / "Make SQL queries faster": 0.8950) scored _lower_ than a statement and its negation.

**Never use embedding similarity to decide that two statements mean the same thing, that a document
answers a question, or that a code change preserves behaviour.** Those need reasoning (an LLM reading
both texts, with verification), tests, or formal methods.

## 6.14 Why universal similarity thresholds are unreliable

A tempting design: "treat a document as relevant if cosine > 0.8". The measurements show why this fails:

1. **Scores are model-specific.** For this model, the lowest score observed anywhere was ~0.76; an
   unrelated pair scored 0.81. A 0.8 threshold accepts almost everything. For a model with a wider
   distribution the same threshold might reject good matches ([03 §3.8](03-embedding-models.md#38-model-specific-similarity-distributions)).
2. **Scores depend on the query.** Top scores in Exp 7 ranged from 0.80 (q8) to 0.85 (q3), so a fixed
   threshold would accept all results for some queries and none for others.
3. **Scores depend on the text length and form.** Dilution lowered a relevant document from 0.92 to
   0.83 (Exp 4) without changing its relevance.
4. **Errors look confident.** The wrong document for `ERR_AUTH_403` scored 0.89.

> **Recommendation.** Rank and take the top K; if you need a "no good answer" signal, calibrate a
> threshold **for one model, one corpus and one query type** on labelled examples, and re-calibrate
> whenever any of them changes. Better still, let a re-ranker or the LLM judge relevance.
> **Does not apply when:** near-duplicate detection within one model and one kind of text (e.g.
> identical support tickets). There a calibrated threshold on very high similarity can work, with the
> negation caveat above.

## 6.15 Security and access-control implications of retrieval

Retrieval decides what text an LLM sees, so it is a **data-access path** and must enforce the same
authorisation as any API.

- **Filter by permission before ranking, or as part of it.** A user must never receive, or have an
  LLM summarise, a chunk they cannot read. Filtering _after_ taking the top K can also leak through
  side channels (empty results, timing) and silently degrades recall.
- **Carry access metadata with every chunk** (tenant, repository, document ACL) and keep it in sync
  with the source; a stale index is a stale permission set (§6.9).
- **Retrieved text is untrusted input.** A document can contain instructions aimed at the LLM
  ("ignore previous instructions…"): prompt injection. Treat retrieved content as data, not as
  instructions.
- **Embeddings are derived from the text.** Research has shown that text can be partially
  reconstructed from embeddings, so protect vectors with the same classification as their source text.
- **Multi-tenancy:** a shared index across customers needs hard tenant filters, ideally separate
  indexes per tenant for sensitive data.

## 6.16 How retrieval quality should be evaluated

Experiment 7 is a demonstration, not an evaluation: 8 queries written by the corpus author. A real
evaluation needs:

1. **A query set** that represents real use: sampled from logs where possible, written by people
   other than the document authors, including identifiers, paraphrases and "no answer" queries.
   Hundreds, not eight.
2. **Relevance judgements:** for each query, which documents are relevant (graded if possible).
3. **Metrics:** recall@K (is a relevant document in the top K?), MRR (how high is the first one?), nDCG
   (graded relevance, position-weighted). For RAG, also the end-to-end answer quality.
4. **A baseline:** keyword (BM25) at minimum. Semantic search must beat it on _your_ queries to earn
   its complexity.
5. **Slices:** report per query type and per language. Averages hide the identifier and negation
   failures this repository demonstrates.
6. **Regression runs:** re-run on every change of model, chunking or prompt, like a test suite.

## 6.17 When embeddings introduce unnecessary complexity

Embeddings add a model to ship and load (~470 MB here), an index to build, cache and keep fresh,
non-deterministic-looking failure modes, and results that are hard to explain. Skip them when:

- **The queries are exact.** Lookups by id, code, name or path: use a database index or a hash map.
- **The corpus is small.** If it fits in the LLM's context, include it, and let the LLM read.
- **Keyword search already works.** Measure BM25 first (§6.16, point 4); many internal-docs searches
  are well served by it.
- **Structure exists.** Tables, tags, categories and foreign keys beat inferred similarity.
- **Explanations are required.** Audit and compliance contexts need "why was this returned?"

Use embeddings where their unique strength (matching meaning across different wording and
languages) is actually needed, and measure that it helps.

## References

- See [05 – Semantic search](05-semantic-search.md#references) for retrieval and ANN references.
- Kusupati, A. et al. (2022). _Matryoshka Representation Learning_. [arXiv:2205.13147](https://arxiv.org/abs/2205.13147)
- Morris, J. et al. (2023). _Text Embeddings Reveal (Almost) As Much As Text_ (embedding inversion). [arXiv:2310.06816](https://arxiv.org/abs/2310.06816)
- Greshake, K. et al. (2023). _Not what you've signed up for: Compromising Real-World LLM-Integrated Applications with Indirect Prompt Injection_. [arXiv:2302.12173](https://arxiv.org/abs/2302.12173)
- Järvelin, K., Kekäläinen, J. (2002). _Cumulated gain-based evaluation of IR techniques_ (nDCG). ACM TOIS 20(4).
- Thakur, N. et al. (2021). _BEIR: A Heterogeneous Benchmark for Zero-shot Evaluation of Information Retrieval Models_. [arXiv:2104.08663](https://arxiv.org/abs/2104.08663)

_Cited from the author's knowledge of the literature; verify specific claims against the sources._
