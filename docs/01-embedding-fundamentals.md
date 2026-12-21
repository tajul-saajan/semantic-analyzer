# 1. Embedding fundamentals

> **Reading order:** this is the first document. Next: [02 – Vector mathematics](02-vector-mathematics.md).
> **Assumes:** you can program and remember school algebra. No machine-learning background.

This document explains what an embedding is and why it exists. It deliberately separates
**general concepts** (true of embeddings in general) from **architecture-specific details**
(true of transformer models such as the one in this repository). Sections marked
_Architecture-specific_ describe the latter.

---

## 1.1 The problem: computers compare text by spelling, people compare it by meaning

A support engineer searches the runbook for _"my API calls get rejected once I hammer the
endpoint"_. The relevant page says _"A token bucket … responds with HTTP 429 and a
Retry-After header."_ The two texts share **no content words** (only "the")
([data/experiments/retrieval-queries.json](../data/experiments/retrieval-queries.json), query `q5`).

Every exact-matching technique (string equality, `LIKE '%…%'`, keyword search) compares
**characters**. It cannot know that "hammer the endpoint" and "rate limit" are about the same
thing, or that "PostgreSQL" is closer to "MySQL" than to "Elephant".

We want a representation of text in which **closeness of representation means closeness of
meaning**, and which a computer can compare cheaply. An embedding is such a representation:
a fixed-length list of numbers (a **vector**) produced from text by a trained model.

## 1.2 Why simpler representations are insufficient

### Token IDs are labels, not meanings

Models first split text into **tokens** (words or word pieces; see [§1.8](#18-tokenization-in-one-page))
and give each token an integer ID from a vocabulary. Suppose
`postgres = 4021`, `mysql = 4022`, `elephant = 17`.

It is tempting to treat these numbers as positions and say `postgres` is "close to" `mysql`
because 4021 − 4022 = −1. But IDs are assigned by the tokenizer's construction procedure
(frequency, merge order), not by meaning. Whether IDs 4021 and 4022 are related is an
accident, and arithmetic on IDs (4021 + 17) is meaningless. **An ID is a name, not a
description.** It is like comparing two people by their passport numbers.

### One-hot vectors: honest, but every pair is equally different

The honest way to turn a vocabulary of `V` tokens into vectors is **one-hot encoding**: a vector
of length `V` with a single 1 at the token's position and 0 elsewhere.

```
vocabulary:   [database, elephant, mysql, postgres]
postgres  = [0, 0, 0, 1]
mysql     = [0, 0, 1, 0]
elephant  = [0, 1, 0, 0]
```

This no longer pretends IDs are quantities, but it has two fatal problems:

1. **No similarity information.** The dot product (defined in
   [02 §2.3](02-vector-mathematics.md#23-dot-product)) of any two different one-hot vectors is 0.
   `postgres` is exactly as different from `mysql` as from `elephant`. Geometrically, every token
   is at right angles to every other.
2. **Size.** A realistic vocabulary has tens or hundreds of thousands of tokens. The tokenizer
   used here has about 250,000 entries (it is XLM-RoBERTa's; see
   [03 §3.7](03-embedding-models.md#37-the-model-selected-for-this-repository)). Each vector would
   be 250,000 numbers, almost all zero.

**Bag-of-words** (count how often each vocabulary word appears in a document) sums one-hot
vectors. It inherits both problems: documents that use different words for the same idea
look unrelated. That is precisely the `q5` failure above, and the reason lexical search
needs extra machinery such as synonyms and stemming.

### Dense embeddings: few dimensions, every dimension used

A **dense embedding** maps each item to a vector of, typically, a few hundred to a few thousand
real numbers, all of them generally non-zero. The model in this repository produces **384**
numbers per text ([src/model.ts](../src/model.ts), `MODEL.dimensions`).

| | One-hot | Dense embedding |
|---|---|---|
| Length | vocabulary size (~250,000) | chosen by the model designer (384 here) |
| Non-zero values | exactly one | nearly all |
| Similar items have similar vectors | no, all pairs equally distant | yes, by training |
| Where values come from | the item's position in a list | learned from data |

The decisive difference is the last row: **dense vectors are learned**, and the training
process arranges them so that useful relationships become geometric ones (§1.4).

## 1.3 Dimensions and distributed representations

A natural first guess is that each of the 384 dimensions stores one human concept: dimension 17
is "databaseness", dimension 203 is "negativity". This is **not** how embeddings work.

Embeddings are **distributed representations**: a concept is encoded as a _pattern across many
dimensions_, and each dimension takes part in many concepts. An analogy: in RGB colour, "orange"
is not stored in one channel; it is a particular combination of red, green and blue, and the
red channel also takes part in purple, pink and brown.

Why use a few hundred dimensions instead of one per concept? Because with real numbers, `d`
dimensions can hold far more than `d` distinguishable directions. Two random directions in 384
dimensions are almost always nearly at right angles, so there is room for a very large number of
"mostly independent" directions. That is what lets 384 numbers represent the open-ended space of
sentences.

### Why individual dimensions are not human-readable

1. **Nothing in training asks for it.** Training (§1.4) only rewards relative positions: similar
   texts close, dissimilar far. Any rotation of the whole space preserves every distance and
   angle, so a model with its axes rotated arbitrarily is _exactly as good_. There is no
   pressure for the axes to line up with concepts a person would name.
2. **Distributed encoding.** Even where a direction does correspond to something interpretable
   (research has found directions loosely tracking properties such as sentiment), it is generally
   a _combination_ of dimensions, not a single one.

> **Engineering consequence:** never build logic on individual dimensions ("if `v[17] > 0.3` the
> text is about databases"). Only the relationships between whole vectors are meaningful, and only
> within one model (see [03 §3.9](03-embedding-models.md#39-vectors-from-different-models-are-not-comparable)).

## 1.4 How embeddings acquire useful relationships during training

An embedding model starts with random numbers. It becomes useful because training repeatedly
adjusts those numbers to satisfy an objective. Two families of objective matter here.

### The distributional hypothesis

> "You shall know a word by the company it keeps." (J. R. Firth, 1957)

The **distributional hypothesis** (Harris, 1954) states that words occurring in similar
contexts tend to have similar meanings. "PostgreSQL" and "MySQL" appear near "query", "table",
"index", "replication"; "Elephant" appears near "zoo", "trunk", "savanna" (though also, in
technical text, near "PostgreSQL", whose logo is an elephant).

Word2vec (Mikolov et al., 2013) turned this into training: adjust each word's vector so it is
good at predicting the words around it. Words with similar neighbours receive similar vectors,
_not because anyone defined similarity, but because similar vectors are the cheapest way to make
similar predictions_.

This is the root of one of the most important limitations, measured in Experiment 1:
**the hypothesis captures "used in similar contexts", which is not the same as "means the same
thing".** "Increase" and "decrease" occur in nearly identical contexts (memory _usage_, _latency_,
_by 10%_). A distributional signal pushes them _together_, even though they are opposites.

### Contrastive learning (how sentence embedding models are trained)

Modern text-embedding models, including the one used here, are trained mainly with
**contrastive learning** on **pairs** of texts:

- A **positive pair** is two texts that should be close: a question and the passage that answers
  it, a title and its abstract, a sentence and its translation.
- **Negatives** are texts that should be far from the anchor. Commonly, the other examples in the
  same training batch serve as negatives ("in-batch negatives").
- **Hard negatives** are negatives that _look_ similar but are wrong: a passage on the same topic
  that does not answer the question. They teach fine distinctions that random negatives cannot.

The standard loss is **InfoNCE** (van den Oord et al., 2018). For an anchor `q`, its positive `p⁺`
and negatives `p₁…pₙ`:

```
                    exp(sim(q, p⁺) / τ)
loss = −log ───────────────────────────────────────
             exp(sim(q, p⁺)/τ) + Σᵢ exp(sim(q, pᵢ)/τ)
```

Read it as: "turn similarities into probabilities with a softmax, and maximise the probability
that the positive is picked out of the line-up." `sim` is usually cosine similarity, and `τ`
(temperature) controls how sharply small similarity differences are amplified.

**Intuitive model:** training is a crowd of magnets. Each step pulls matched pairs together and
pushes the line-up apart. Over millions of steps, texts that are interchangeable _for the training
tasks_ end up near each other.

> **Model-specific detail with visible consequences.** The E5 models were trained with a very low
> temperature, `τ = 0.01`. The model card states this is why their cosine similarities
> "distribute around 0.7 to 1.0" ([model card FAQ](https://huggingface.co/intfloat/multilingual-e5-small#faq)).
> Experiment 1 measured exactly this: even _PostgreSQL vs Elephant_ scored 0.81
> ([results/01-pairs.md](../results/01-pairs.md)). A low temperature means only _relative_ order
> matters during training, so the model has no reason to push unrelated texts towards 0. This is
> a property of _this model's training_, not of embeddings in general; other models spread scores
> differently ([03 §3.8](03-embedding-models.md#38-model-specific-similarity-distributions)).

What the objective rewards is what the model learns. If training pairs rarely hinge on a single
"not", the model gets little signal to separate "allow" from "do not allow". That is consistent
with Experiment 1, though one pair cannot prove the cause (see
[04 – Experiment 1](04-experiments-and-findings.md#experiment-1-controlled-pairs)).

## 1.5 Static versus contextual representations

| | Static | Contextual |
|---|---|---|
| Example | word2vec, GloVe | BERT, XLM-RoBERTa, E5 (transformer encoders) |
| One vector per | vocabulary entry | token _occurrence_ in a given text |
| "bank" in "bank account" vs "river bank" | **identical** vector | **different** vectors |

A **static** embedding is a lookup table: each word has one vector, whatever the sentence. It
cannot represent ambiguity.

A **contextual** model computes each token's vector from the whole input, so "bank" next to
"river" receives a different vector from "bank" next to "account".

_Architecture-specific:_ in transformer encoders, the contextualisation is done by
**self-attention** layers (Vaswani et al., 2017). In each layer, every token's vector is updated
with a weighted mix of every other token's vector, the weights depending on how relevant the
tokens are to each other. After several layers (12 in the model used here) each token vector
reflects its context.

## 1.6 Token embeddings, contextual representations and document embeddings

Three different things are all loosely called "embeddings". Keep them apart:

```mermaid
flowchart LR
    T["text: 'River bank'"] --> K["tokens<br/>&lt;s&gt; que ry : River bank &lt;/s&gt;"]
    K --> E["1. token embeddings<br/>(static lookup table,<br/>one vector per token ID)"]
    E --> C["2. contextual representations<br/>(after 12 transformer layers,<br/>one vector per token)"]
    C --> P["pooling<br/>(average the token vectors)"]
    P --> D["3. text embedding<br/>(one 384-number vector)"]
```

1. **Token embeddings:** the model's first layer, a static lookup table from token ID to vector.
   Same token, same vector.
2. **Contextual representations:** the per-token vectors after the transformer layers. Same token
   in different contexts, different vectors. A text of `n` tokens yields `n` vectors.
3. **Text (sentence/document) embedding:** a _single_ vector for the whole input, produced by
   **pooling** the contextual vectors. This is what the repository compares and searches.

When this repository says "embedding" without qualification, it means (3).

## 1.7 Pooling and text aggregation

A search system needs one vector per text, but the encoder produces one per token. **Pooling**
combines them. Common choices:

- **Mean pooling:** average the token vectors (ignoring padding). Used by E5 and by this
  repository ([src/model.ts](../src/model.ts) `MODEL.pooling = 'mean'`).
- **CLS pooling:** use the vector of a special first token that training taught to summarise the
  input.
- **Last-token pooling:** common for embedding models built from generative (decoder) LLMs.

**Pooling is fixed by how the model was trained.** Using CLS pooling on a model trained with mean
pooling produces vectors the model was never optimised for. That is why pooling is part of the
model configuration and part of the cache key ([src/cache.ts](../src/cache.ts) `cacheKey`).

**Mean pooling has consequences you can predict.** An average is pulled towards whatever most of
its inputs are:

- **Shared tokens dominate short texts.** _"Allow expired tokens"_ and _"Do not allow expired
  tokens"_ share most of their tokens; the average changes little when one "not" is added. In
  this model every input also begins with the same `query: ` or `passage: ` prefix tokens; for a
  one-word input such as `PostgreSQL`, 5 of its 8 tokens are prefix and special tokens. (Token
  breakdowns measured with this model's tokenizer are in
  [04 – Experiment 1](04-experiments-and-findings.md#experiment-1-controlled-pairs).)
- **Unrelated text dilutes long texts.** Adding off-topic sentences adds off-topic token vectors to
  the average and moves it away from the relevant meaning: measured in
  [Experiment 4](04-experiments-and-findings.md#experiment-4-dilution).

Both are _simplified_ explanations: the token vectors are contextual, so adding "not" also changes
its neighbours' vectors. The averaging intuition predicts the direction of these effects; it does
not compute their size.

## 1.8 Tokenization in one page

Before any of this, text is split into tokens. Models such as this one use **subword**
tokenizers (SentencePiece; Kudo & Richardson, 2018): common words stay whole, rare words split
into frequent pieces. Measured with this repository's model:

```
"PostgreSQL"     → Post | gre | SQL
"ERR_AUTH_401"   → ERR | _ | AUT | H | _ | 40 | 1
"calcMthRev"     → cal | c | M | th | Re | v
"Allow"          → A | llow           (capitalised: split)
"allow"          → allow              (lower case: one token)
```

Subwords mean **no text is ever out of vocabulary**, but also that identifiers are cut into
pieces chosen for frequency, not meaning. `ERR_AUTH_401` and `ERR_AUTH_403` differ in exactly one
of their 12 tokens. See [03 §3.3](03-embedding-models.md#33-tokenization-encoding-contextualisation-aggregation).

## 1.9 What embeddings preserve and what they can lose

| Usually preserved | Often weakened or lost |
|---|---|
| Topic and domain (databases vs zoology) | **Negation** (_allow_ vs _do not allow_) |
| Paraphrase (same idea, different words) | **Polarity and antonyms** (_increase_ vs _decrease_) |
| Cross-lingual equivalence (in multilingual models) | **Exact identifiers and numbers** (_401_ vs _403_) |
| Word-sense disambiguation by context (partly) | **Word order and roles** (who did what to whom) |
| | **Content beyond the input limit** (silently truncated) |
| | **Minority content in long texts** (averaged away) |

The general rule: **an embedding keeps what its training objective needed to tell apart, and
compresses away the rest.** A 384-number summary of a 500-token passage _must_ lose information;
the question is only which. These are tendencies of models like this one, demonstrated here on
a handful of examples ([04](04-experiments-and-findings.md)), not guarantees about every model.

## 1.10 When to use embeddings, and when not to

**Use them when** the question is "which texts are _about_ the same thing as this one?", and
wording varies: support search, deduplicating similar tickets, finding related documentation,
first-stage retrieval for RAG.

**Do not rely on them alone when** the distinction that matters is one they compress away:
exact identifiers, error codes, version numbers, negation and permissions, numbers, legal or
logical equivalence. Use exact search, structured queries or a hybrid
([05 §5.13](05-semantic-search.md#513-choosing-exact-semantic-or-hybrid-retrieval)).

## References

- Harris, Z. (1954). _Distributional Structure_. Word, 10(2–3).
- Firth, J. R. (1957). _A synopsis of linguistic theory 1930–1955_. In Studies in Linguistic Analysis.
- Mikolov, T. et al. (2013). _Efficient Estimation of Word Representations in Vector Space_. [arXiv:1301.3781](https://arxiv.org/abs/1301.3781)
- Vaswani, A. et al. (2017). _Attention Is All You Need_. [arXiv:1706.03762](https://arxiv.org/abs/1706.03762)
- van den Oord, A., Li, Y., Vinyals, O. (2018). _Representation Learning with Contrastive Predictive Coding_ (InfoNCE). [arXiv:1807.03748](https://arxiv.org/abs/1807.03748)
- Kudo, T., Richardson, J. (2018). _SentencePiece_. [arXiv:1808.06226](https://arxiv.org/abs/1808.06226)
- Reimers, N., Gurevych, I. (2019). _Sentence-BERT_. [arXiv:1908.10084](https://arxiv.org/abs/1908.10084)
- Ettinger, A. (2020). _What BERT Is Not: Lessons from a New Suite of Psycholinguistic Diagnostics for Language Models_ (negation). [arXiv:1907.13528](https://arxiv.org/abs/1907.13528)
- Wang, L. et al. (2022). _Text Embeddings by Weakly-Supervised Contrastive Pre-training_ (E5). [arXiv:2212.03533](https://arxiv.org/abs/2212.03533)
- Model card: [intfloat/multilingual-e5-small](https://huggingface.co/intfloat/multilingual-e5-small), consulted 2026-12-21.

_The papers above are cited from the author's knowledge of the literature; the model card was read
directly. Verify specific claims against the sources before relying on them._
