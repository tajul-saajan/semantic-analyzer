# 3. Embedding models

> **Reading order:** after [02 – Vector mathematics](02-vector-mathematics.md). Next: [04 – Experiments and findings](04-experiments-and-findings.md).
> **Code:** model configuration in [src/model.ts](../src/model.ts); loading and inference in [src/embed.ts](../src/embed.ts).

This document explains how a text embedding model turns text into a vector, how to choose one,
and why the choice is a long-lived engineering commitment. It ends with the rationale for the
model this repository uses.

---

## 3.1 How embedding models differ from generative LLMs

Both are usually transformers, and both start by tokenizing text. They differ in what they are
trained to output.

| | Generative LLM (chat model) | Text embedding model |
|---|---|---|
| Output | the next token, repeatedly → text | one fixed-length vector per input |
| Trained to | predict the next token | place related texts close together (contrastive, [01 §1.4](01-embedding-fundamentals.md#14-how-embeddings-acquire-useful-relationships-during-training)) |
| Typical architecture | decoder (each token sees only earlier tokens) | encoder (each token sees the whole input) |
| Typical size | billions of parameters | tens to hundreds of millions (this one: ~118M) |
| Cost per input | many forward passes, one per generated token | **one** forward pass |
| Deterministic? | usually sampled | yes, same input gives the same vector (verified in [test/integration/embed.test.ts](../test/integration/embed.test.ts)) |

An embedding model **cannot answer questions or generate text**. It can only say how texts relate
to each other. In a RAG system ([05 §5.11](05-semantic-search.md#511-semantic-search-and-rag)) the
embedding model _finds_ relevant passages and the LLM _reads_ them.

(Embedding models can also be built from decoder LLMs, with last-token pooling. The concepts are the
same; the costs are higher.)

## 3.2 The general embedding-generation pipeline

```mermaid
flowchart LR
    A["text"] --> B["add prefix<br/>'query: ' / 'passage: '"]
    B --> C["tokenize<br/>→ token IDs<br/>(truncate at 512)"]
    C --> D["look up token embeddings<br/>(250,037 × 384 table)"]
    D --> E["12 transformer layers<br/>(self-attention: contextualise)"]
    E --> F["mean pooling<br/>(average token vectors,<br/>ignoring padding)"]
    F --> G["384-number vector"]
    G --> H["(optional) normalize<br/>to length 1"]
```

In this repository the steps up to G happen inside `extractor(inputs, { pooling: 'mean', normalize: false })`
([src/embed.ts](../src/embed.ts) `embed`). Normalization is deliberately left to
[src/vector.ts](../src/vector.ts) so its effect can be studied.

## 3.3 Tokenization, encoding, contextualisation, aggregation

**Tokenization** splits text into subword tokens and maps them to integer IDs
([01 §1.8](01-embedding-fundamentals.md#18-tokenization-in-one-page)). This model uses
XLM-RoBERTa's SentencePiece tokenizer with a vocabulary of 250,002 entries (in `tokenizer.json`)
shared across about 100 languages. (The model's embedding table has 250,037 rows, slightly more
than the tokenizer uses.) Special tokens `<s>` and `</s>` mark the start and end. Measured examples:

| Input (with prefix) | Tokens | Count |
|---|---|---|
| `query: PostgreSQL` | `<s>` que ry : Post gre SQL `</s>` | 8 |
| `query: ERR_AUTH_401` | `<s>` que ry : ERR _ AUT H _ 40 **1** `</s>` | 12 |
| `query: ERR_AUTH_403` | `<s>` que ry : ERR _ AUT H _ 40 **3** `</s>` | 12 |
| `query: calcMthRev` | `<s>` que ry : cal c M th Re v `</s>` | 11 |
| `query: Allow expired tokens` | `<s>` que ry : A llow exp i red to kens `</s>` | 12 |
| `query: ডেটাবেস সংযোগ ব্যর্থ হয়েছে` | `<s>` que ry : ডে টা বে স ▁ সংযোগ ▁ ব্য র্থ হয়েছে `</s>` | 15 |

(`▁` marks a word boundary. Token counts are reported by `npm run compare` and in
[results/01-pairs.md](../results/01-pairs.md).)

**Encoding** looks each ID up in the **token embedding table**: 250,037 rows × 384 numbers. That
table alone is about 96 million of the model's roughly 118 million parameters (82%). Most of the
model is vocabulary; the "thinking" layers are comparatively small.

**Contextualisation** passes the sequence through 12 transformer layers of self-attention
(12 heads each, hidden size 384, feed-forward size 1,536; from the model's `config.json`). Each
token's vector becomes a function of the entire input ([01 §1.5](01-embedding-fundamentals.md#15-static-versus-contextual-representations)).

**Aggregation** (pooling) averages the per-token vectors into one ([01 §1.7](01-embedding-fundamentals.md#17-pooling-and-text-aggregation)).

### Prefixes are part of the input

E5 models were trained with every input starting with `query: ` or `passage: `. The model card
advises `query:`/`passage:` for asymmetric retrieval (short question, long answer) and `query:` on
both sides for symmetric tasks such as similarity
([model card FAQ](https://huggingface.co/intfloat/multilingual-e5-small#faq)). This repository
follows that: `compare` and the pair experiments use `query:` for both texts; search uses `query:`
for the query and `passage:` for documents ([src/model.ts](../src/model.ts) `MODEL.prefixes`,
[src/embed.ts](../src/embed.ts) `withPrefix`). The same text with a different prefix produces a
different vector (integration test _"treats the prefix as part of the input"_).

Prefixes are **model-specific**. Other models use different instructions, or none.

## 3.4 Local inference versus hosted embedding APIs

| | Local (this repository) | Hosted API |
|---|---|---|
| Cost | hardware and electricity; no per-call fee | per token |
| Privacy | text never leaves the machine | text is sent to a third party |
| Latency | ~4 ms per short text on a laptop CPU (Experiment 8) | network round trip plus queueing, typically tens to hundreds of ms |
| Availability | no external dependency once downloaded | rate limits, outages, deprecations |
| Model quality ceiling | limited by what fits your hardware | access to large proprietary models |
| Reproducibility | pin an exact file revision | provider may update a model behind the same name |
| Operations | you ship ~470 MB of weights and manage memory | an API key and a client |

For learning, local wins on every row that matters: free, private, reproducible, and inspectable.
For production, the decision usually turns on **data-handling rules** and **volume**.

## 3.5 Model selection criteria

| Criterion | Question to ask | Why it matters |
|---|---|---|
| Task fit | Was it trained for retrieval, similarity, clustering? | Training objective decides what is preserved ([01 §1.9](01-embedding-fundamentals.md#19-what-embeddings-preserve-and-what-they-can-lose)) |
| Language coverage | Are _your_ languages in its training data, with enough of it? | Unseen languages degrade silently |
| Domain fit | Code? Legal? Medical? Error logs? | General models compress away domain-critical detail (Experiment 6) |
| Dimensions | 384? 1024? 3072? | Storage and similarity cost scale linearly with `d` |
| Input limit | 128? 512? 8192 tokens? | Text beyond it is silently dropped (Experiment 4) |
| Size and speed | Parameters, latency on your hardware | Drives cost and cold start |
| Licence | MIT/Apache, or restricted? | Commercial use |
| Benchmarks | MTEB scores **for your task and languages** | A single average hides per-task weakness |
| Evaluation on your data | Does it rank _your_ relevant documents first? | The only result that ultimately counts ([06 §6.16](06-engineering-implications.md#616-how-retrieval-quality-should-be-evaluated)) |

**Benchmarks are a filter, not a decision.** MTEB (Muennighoff et al., 2022) is the standard
leaderboard. Use it to shortlist candidates, then evaluate the shortlist on a sample of your own
queries.

## 3.6 Multilingual and code representation

**Multilingual models** are trained on text pairs across many languages, including translation
pairs, so that a sentence and its translation land close together. Experiment 1 measured
_"Database connection failed"_ vs its Bengali translation at cosine **0.9007**: 5th most similar of
ten pairs, above the English paraphrase pair (0.8950). One pair shows cross-lingual matching
_can_ work for Bengali in this model; it does not measure how well it works in general. The model
card warns that "low-resource languages may see performance degradation".

**Code and identifiers** are a weak spot for general text models. They were trained mostly on
natural language, and identifiers are tokenized into frequency-driven fragments (§3.3). Experiment 6
measured `ERR_AUTH_403` retrieving the `ERR_AUTH_401` runbook entry first. Code-specialised
embedding models exist and should be evaluated for code search
([06 §6.4](06-engineering-implications.md#64-exact-symbol-search-ast-analysis-and-language-servers-versus-semantic-search)).

## 3.7 The model selected for this repository

**`intfloat/multilingual-e5-small`**, loaded as the ONNX conversion `Xenova/multilingual-e5-small`
pinned at revision `761b726dd34fb83930e26aab4e9ac3899aa1fa78`, full-precision (fp32) weights,
through `@huggingface/transformers` 4.3.2 on CPU ([src/model.ts](../src/model.ts)).

### Candidates compared

Facts below are from each model's Hugging Face model card, read 2026-12-21.

| Model | Dims | Max tokens | Licence | Bengali | Notes |
|---|---|---|---|---|---|
| **multilingual-e5-small** (chosen) | 384 | 512 | MIT | yes, among XLM-R's ~100 languages | ~118M params, ~470 MB fp32; needs prefixes |
| BAAI/bge-m3 | 1024 | 8192 | MIT | multilingual (100+ languages) | stronger and long-input, but several times larger; the natural upgrade |
| paraphrase-multilingual-MiniLM-L12-v2 | 384 | 128 | Apache-2.0 | **not** in its 50 listed languages | short input limit |
| all-MiniLM-L6-v2 | 384 | 256 word pieces | Apache-2.0 | no (English) | smallest; useful only as an English-only contrast |

### Why this one

1. **Bengali** is required by the project brief and is covered: XLM-RoBERTa's training languages
   include Bengali, and E5's multilingual training builds on that tokenizer and coverage.
2. **Runs locally, free, on a laptop:** about 0.8 s to load and about 4 ms to embed a short text
   once loaded (Experiment 8).
3. **Permissive licence** (MIT).
4. **512-token limit** is enough for the short documents here and still lets Experiment 4 cross it.
5. **Small enough to understand:** 384 dimensions, a single forward pass, documented training
   objective (Wang et al., 2022; 2024).
6. **Instructive quirks:** the compressed score range (§3.8) and the prefixes teach lessons that
   transfer to every model.

### Tradeoffs accepted

- It is a **small** model: larger models generally separate meanings better. Several failures in
  [04](04-experiments-and-findings.md) might shrink with a larger model. That is untested here.
- **fp32** weights (470 MB) were chosen over quantised ones to keep scores at full precision. A
  quantised variant would be smaller and faster with slightly different scores.

## 3.8 Model-specific similarity distributions

There is no universal meaning for "cosine 0.8". Each model has its own **distribution** of scores.

Measured for this model ([results/](../results/)):

| What | Cosine |
|---|---|
| Lowest score observed in any experiment (query vs unrelated document) | ~0.76 |
| "Unrelated" pair _PostgreSQL vs Elephant_ | 0.8111 |
| Paraphrase _Reduce database latency vs Make SQL queries faster_ | 0.8950 |
| Negation _Allow expired tokens vs Do not allow expired tokens_ | 0.9598 |

The model card attributes the 0.7–1.0 range to the low training temperature (τ = 0.01; see
[01 §1.4](01-embedding-fundamentals.md#14-how-embeddings-acquire-useful-relationships-during-training)).
A second plausible contributor is that every input shares the prefix and special tokens, which
mean pooling averages in (§3.3). That one is a **hypothesis, not tested here**
([04 – open questions](04-experiments-and-findings.md#open-questions)).

**Consequence:** a threshold that works for one model is meaningless for another, and a threshold
copied from a blog post ("> 0.8 means relevant") would, for this model, accept nearly everything
([06 §6.14](06-engineering-implications.md#614-why-universal-similarity-thresholds-are-unreliable)).

## 3.9 Vectors from different models are not comparable

Two models can both output 384 numbers and still be unrelated spaces: each training run settles on
its own arbitrary orientation of axes ([01 §1.3](01-embedding-fundamentals.md#13-dimensions-and-distributed-representations)).
Comparing a vector from model A with one from model B is like comparing a GPS coordinate with a
street address: both are locations, but the numbers do not line up.

The same applies, more subtly, to **the same model with different settings**: a different prefix,
pooling, precision (fp32 vs int8) or revision produces different vectors. Mixing them in one index
corrupts rankings _silently_: the dimensions match, so nothing errors.

The inference library matters too: it does the tokenization, the forward pass and the pooling, so
an upgrade can change vectors.

That is why the cache key includes model id, revision, precision, pooling, prefix and the
transformers.js version
([src/cache.ts](../src/cache.ts) `cacheKey`, tested in [test/unit/cache.test.ts](../test/unit/cache.test.ts)).

## 3.10 Model versioning and re-embedding

Changing the model, or any setting in §3.9, **invalidates every stored vector**. You cannot
convert old vectors; you must re-embed every document with the new model. Implications:

- **Pin exact versions.** This repository pins a commit hash (`MODEL.revision`), not a branch name.
- **Store model identity with vectors.** Otherwise you cannot tell which vectors are stale.
- **Budget re-embedding.** At about 2.8–2.9 ms per text in batches (Experiment 8, this laptop), one
  million short documents is about 47–48 minutes of single-machine compute, before any storage or indexing
  work. That is an extrapolation from 14 documents; measure at your own scale.
- **Migrate with a dual index.** Build the new index alongside the old, compare retrieval quality,
  then switch ([06 §6.11](06-engineering-implications.md#611-embedding-model-migration)).

## 3.11 Changing the model in this repository

Edit the single `MODEL` object in [src/model.ts](../src/model.ts). Every field must match the new
model: `id`, `revision`, `dtype`, `pooling`, `dimensions`, `maxTokens` and `prefixes` (use empty
strings for a model without prefixes). The next `npm run index` re-embeds everything, because every
cache key changes. There is deliberately no environment-variable override: changing only the id
while keeping E5's prefixes and pooling would produce plausible-looking but wrong vectors.

## References

- Model cards (read 2026-12-21): [intfloat/multilingual-e5-small](https://huggingface.co/intfloat/multilingual-e5-small), [Xenova/multilingual-e5-small](https://huggingface.co/Xenova/multilingual-e5-small), [BAAI/bge-m3](https://huggingface.co/BAAI/bge-m3), [sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2), [sentence-transformers/all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
- Wang, L. et al. (2022). _Text Embeddings by Weakly-Supervised Contrastive Pre-training_. [arXiv:2212.03533](https://arxiv.org/abs/2212.03533)
- Wang, L. et al. (2024). _Multilingual E5 Text Embeddings: A Technical Report_. [arXiv:2402.05672](https://arxiv.org/abs/2402.05672)
- Conneau, A. et al. (2019). _Unsupervised Cross-lingual Representation Learning at Scale_ (XLM-R). [arXiv:1911.02116](https://arxiv.org/abs/1911.02116)
- Chen, J. et al. (2024). _BGE M3-Embedding_. [arXiv:2402.03216](https://arxiv.org/abs/2402.03216)
- Muennighoff, N. et al. (2022). _MTEB: Massive Text Embedding Benchmark_. [arXiv:2210.07316](https://arxiv.org/abs/2210.07316)
- Transformers.js documentation: [huggingface.co/docs/transformers.js](https://huggingface.co/docs/transformers.js)

_Model cards were read directly; papers are cited from the author's knowledge. Verify specific claims against the sources._
