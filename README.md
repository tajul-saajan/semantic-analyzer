# Semantic Analyzer: understanding embeddings from first principles

An educational laboratory for **text embeddings, vector similarity and semantic retrieval**,
written in TypeScript on Node.js with a local, free, multilingual embedding model.

The implementation is deliberately small (about 500 lines in `src/`, plus command-line and
experiment scripts; no vector database, no framework) so it can be read completely. The documentation is the main deliverable: it explains not only how embeddings
work, but why, where they fail, and what that means for engineering decisions. Claims about
model behaviour are backed by reproducible experiments whose raw results are committed in
[results/](results/); the few one-off measurements taken during development are labelled as such.

## Objectives

- Understand what embeddings are and how they are trained, without assuming ML background.
- Implement the vector mathematics (dot product, norm, normalization, cosine, Euclidean) by hand.
- Measure, rather than assume, how a real model behaves: paraphrase, negation, identifiers,
  multilingual text, dilution, mixed topics, latency.
- Build a minimal brute-force semantic search with a correct embedding cache.
- Connect the findings to real systems: RAG, coding agents, model migration, evaluation.

## Intended audience

Software engineers who can program and remember school algebra, and who have **no prior
knowledge of machine learning**. Senior engineers can use [docs/06](docs/06-engineering-implications.md)
and [docs/08](docs/08-cheat-sheet.md) as a reference.

## Prerequisites

- **Node.js 22** or newer (developed on v22.14.0) and npm.
- About **500 MB of disk** for the model, downloaded once from Hugging Face on first use.
- Network access for that first download only; everything afterwards runs offline on the CPU.
- No API keys, accounts or GPUs.

## Quick start

```bash
npm install
npm test                                   # 89 unit tests, no model needed (~1 s)
npm run compare -- "Reduce database latency" "Make SQL queries faster"
```

The first command that needs the model downloads it (~470 MB) into `.model-cache/`. That took
about 3.5 minutes on the development machine; afterwards the model loads in under a second.

```bash
npm run index                              # embed the 14 documents (cached afterwards)
npm run search -- "my API calls get rejected once I hammer the endpoint" --k 5
npm run experiments                        # all eight experiments → results/ (under a minute)
```

## Learning path

Read in order. Each document assumes the previous ones.

| # | Document | You will learn | Time |
|---|---|---|---|
| 1 | [Embedding fundamentals](docs/01-embedding-fundamentals.md) | why token IDs and one-hot vectors fail; dense, distributed, contextual representations; contrastive training; pooling; what embeddings lose | 45 min |
| 2 | [Vector mathematics](docs/02-vector-mathematics.md) | dot product, norm, cosine, Euclidean, normalization, with 2-D/3-D worked examples and proofs; precision and edge cases | 45 min |
| 3 | [Embedding models](docs/03-embedding-models.md) | the embedding pipeline; local vs hosted; model selection; score distributions; versioning; why this model | 30 min |
| 4 | [Experiments and findings](docs/04-experiments-and-findings.md) | eight experiments: question, setup, measured results, interpretation, limitations | 60 min |
| 5 | [Semantic search](docs/05-semantic-search.md) | lexical vs semantic; indexing vs query time; caching; complexity; chunking; RAG; ANN | 45 min |
| 6 | [Engineering implications](docs/06-engineering-implications.md) | coding agents, chunking, latency, freshness, migration, failure modes, security, evaluation | 45 min |
| 7 | [Learning exercises](docs/07-learning-exercises.md) | beginner → advanced exercises, with solutions at the end | open-ended |
| 8 | [Cheat sheet](docs/08-cheat-sheet.md) | formulas, decision criteria, failure modes, commands | 10 min |

**Recommended:** before reading doc 4, fill in your own copy of
[experiments/predictions.md](experiments/predictions.md). Being wrong about the results is the
fastest way to fix your mental model. The learner's predictions for this repository, and how they
compared, are in [doc 4, Experiment 1](docs/04-experiments-and-findings.md#experiment-1-controlled-pairs).

## Commands

| Command | What it does |
|---|---|
| `npm test` | Unit tests: vector maths, ranking, cache invalidation, indexing path, keyword baseline, timing |
| `npm run test:integration` | Tests against the real model: dimensions, determinism, prefixes, truncation |
| `npm run typecheck` | TypeScript type check |
| `npm run compare -- "A" "B"` | Model, dimensions, token counts, magnitudes, cosine, dot, Euclidean (raw and normalized), load/inference/similarity latency |
| `npm run index` | Embed [data/documents.json](data/documents.json) into `.cache/embeddings.json`, re-embedding only changed documents |
| `npm run search -- "query" [--k N] [--metric cosine\|dot\|euclidean]` | Brute-force top-K search with scores and original text |
| `npm run experiments` | Run all eight experiments |
| `npm run exp:pairs` | 1: the ten controlled text pairs |
| `npm run exp:normalization` | 2: effect of normalization on each metric |
| `npm run exp:ranking` | 3: do the metrics rank documents identically? |
| `npm run exp:dilution` | 4: unrelated text and the 512-token limit |
| `npm run exp:mixed-topic` | 5: documents mixing two topics |
| `npm run exp:keyword` | 6: exact keyword matching vs semantic retrieval |
| `npm run exp:retrieval` | 7: retrieval with zero shared words |
| `npm run exp:latency` | 8: cold start, warm inference, similarity cost |

Each experiment writes `results/<NN-name>.json` (raw data, including vectors, plus the exact model,
commit, runtime and machine) and `results/<NN-name>.md` (generated tables). Similarity scores are
deterministic: re-running reproduces them exactly on the same setup; latencies vary.

## Repository structure

```
src/
  vector.ts            vector maths from scratch, with input validation
  model.ts             the one place the model and its settings are defined
  embed.ts             load the model, embed text, report tokens and timings
  cache.ts             content- and model-addressed embedding cache
  document-index.ts    indexing-time path: documents → cached vectors
  retrieval.ts         query-time path: brute-force top-K by any metric
  keyword.ts           naive keyword baseline and lexical-overlap check
  timing.ts            median and per-call timing helpers
  types/               shared TypeScript types
scripts/
  compare.ts           npm run compare
  index-documents.ts   npm run index
  search.ts            npm run search
  experiments/         one script per experiment, plus helpers and probes
data/
  documents.json       14 short backend-engineering documents (the search corpus)
  experiments/         exact inputs of every experiment
experiments/
  predictions.md       predictions template (filled in before running)
results/               generated experiment results, JSON and Markdown (committed)
test/
  unit/                deterministic tests, no model
  integration/         tests against the real model
docs/                  the learning material (01–08)
```

Git-ignored: `.model-cache/` (downloaded weights) and `.cache/` (document embeddings). Both are
rebuilt automatically.

### Changes from the suggested structure

The project brief suggested README plus docs 01–08; all are present as specified. Two directories
were added: `results/`, to keep machine-generated results separate from hand-written documentation,
and `experiments/predictions.md`, so that predictions can be committed before results exist.

## The model

[`intfloat/multilingual-e5-small`](https://huggingface.co/intfloat/multilingual-e5-small) via its ONNX
conversion `Xenova/multilingual-e5-small`, pinned to revision `761b726dd3…`, fp32 weights, mean
pooling, 384 dimensions, 512-token limit, MIT licence, about 100 languages including Bengali, run with
[`@huggingface/transformers`](https://huggingface.co/docs/transformers.js) 4.3.2.
Rationale, alternatives and how to swap it: [docs/03 §3.7](docs/03-embedding-models.md#37-the-model-selected-for-this-repository).

## Scope and known limitations

**In scope:** one local embedding model, hand-written vector maths, brute-force retrieval over a tiny
corpus, controlled experiments, extensive documentation.

**Deliberately out of scope** (project constraints): vector databases, ANN indexes, retrieval
frameworks, re-rankers, hybrid retrieval, web interfaces, training or fine-tuning models. These are
explained in the docs and suggested as exercises.

**Limitations to keep in mind:**

- **Small samples.** Experiments use 10 pairs, 8 queries, 14 documents. They _demonstrate_ behaviours;
  they do not measure how often those behaviours occur or estimate retrieval quality.
- **One model.** Findings describe `multilingual-e5-small`. Score ranges in particular are
  model-specific; other models may behave differently on every experiment.
- **One machine.** Latencies were measured on an Apple M4 Pro CPU; expect different absolute numbers
  elsewhere.
- **Author-written queries.** Retrieval queries were written by the corpus author, which likely
  flatters or otherwise biases results ([docs/07, exercise A6](docs/07-learning-exercises.md#advanced)).
- **Simple cache.** JSON on disk, single writer, no locking: correct for learning, not for production.
- **Bengali coverage** is demonstrated by a single sentence pair.

## Licence

No licence has been chosen yet for this repository's own code and documentation. The model is
MIT-licensed; dependencies carry their own licences.
