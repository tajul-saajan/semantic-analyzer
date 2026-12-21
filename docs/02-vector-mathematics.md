# 2. Vector mathematics

> **Reading order:** after [01 – Embedding fundamentals](01-embedding-fundamentals.md). Next: [03 – Embedding models](03-embedding-models.md).
> **Code:** every operation here is implemented, without libraries, in [src/vector.ts](../src/vector.ts)
> and tested in [test/unit/vector.test.ts](../test/unit/vector.test.ts).

Embeddings turn "how similar are these texts?" into "how close are these vectors?". This document
defines the measures of closeness used in this repository, builds each from two- and
three-dimensional examples you can check by hand, and only then moves to 384 dimensions.

---

## 2.1 Vectors and vector spaces

A **vector** here is simply an ordered list of `d` real numbers: `a = (a₁, a₂, …, a_d)`. `d` is its
**dimension**. All vectors from one embedding model have the same dimension (384 for
`multilingual-e5-small`).

Geometrically, a vector is an **arrow from the origin** to the point with those coordinates. In
two dimensions, `a = (3, 4)` is the arrow from `(0, 0)` to `(3, 4)`. The set of all such arrows,
with addition and scaling, is a **vector space**, written ℝᵈ.

You cannot picture 384 dimensions, and you do not need to. Every formula below is defined
coordinate by coordinate and works identically in any dimension; the 2-D pictures give the
intuition and the formulas carry it upwards.

In code, a vector is `readonly number[]` ([src/types/vector.ts](../src/types/vector.ts)).

## 2.2 Direction and magnitude

Every non-zero vector has two independent properties:

- **Magnitude (length):** how long the arrow is.
- **Direction:** which way it points.

`(3, 4)` and `(30, 40)` point the same way; the second is ten times longer. For text embeddings,
**direction carries the meaning**; magnitude is a by-product of the model. Experiment 2 measured
raw magnitudes between 4.46 and 4.75 for this model ([results/02-normalization.md](../results/02-normalization.md)),
varying with the input in ways not designed to mean anything. Several of the questions below come
down to: _does this measure look at direction only, or at magnitude too?_

## 2.3 Dot product

**Definition.** Multiply matching coordinates and add:

```
a · b = a₁b₁ + a₂b₂ + … + a_d b_d = Σᵢ aᵢbᵢ
```

**Worked example (2-D).** `a = (3, 4)`, `b = (4, 3)`:
`a · b = 3·4 + 4·3 = 12 + 12 = 24`.

**Worked example (3-D).** `u = (1, 2, 2)`, `v = (2, 1, 2)`:
`u · v = 1·2 + 2·1 + 2·2 = 2 + 2 + 4 = 8`.

**Geometric meaning.** The dot product equals

```
a · b = ‖a‖ ‖b‖ cos θ
```

where `θ` is the angle between the arrows (derived in [§2.5](#25-cosine-similarity)). So it mixes
**both** properties: it grows when the vectors point the same way _and_ when they are long.

| Angle θ | cos θ | Sign of a · b | Meaning |
|---|---|---|---|
| 0° | 1 | positive, maximal | same direction |
| 90° | 0 | zero | perpendicular ("orthogonal") |
| 180° | −1 | negative | opposite directions |

**Code:** `dot(a, b)` in [src/vector.ts](../src/vector.ts).

## 2.4 L2 norm (magnitude)

**Definition.** The length of `a`, by Pythagoras extended to `d` dimensions:

```
‖a‖ = √(a₁² + a₂² + … + a_d²) = √(a · a)
```

**Worked examples.** `‖(3, 4)‖ = √(9 + 16) = √25 = 5`. `‖(1, 2, 2)‖ = √(1 + 4 + 4) = 3`.

"L2" names the family: the L1 norm sums absolute values `Σ|aᵢ|` ("Manhattan" length), L2 sums
squares and takes the root. Only L2 is used in this repository.

**Code:** `l2Norm(v)` in [src/vector.ts](../src/vector.ts).

## 2.5 Cosine similarity

**Definition.** The cosine of the angle between two vectors:

```
cos(a, b) = (a · b) / (‖a‖ ‖b‖)
```

It ranges from −1 (opposite) through 0 (perpendicular) to 1 (same direction), and **ignores
magnitude entirely**: `cos((1,2,3), (10,20,30)) = 1`.

**Derivation (why the dot product measures the angle).** Take the triangle formed by `a`, `b`
and the side `a − b`. The **law of cosines** says:

```
‖a − b‖² = ‖a‖² + ‖b‖² − 2‖a‖‖b‖ cos θ
```

Expand the left side using only the definition of the dot product:

```
‖a − b‖² = (a − b)·(a − b) = a·a − 2 a·b + b·b = ‖a‖² + ‖b‖² − 2 a·b
```

The two right-hand sides are equal, so `a·b = ‖a‖‖b‖ cos θ`, and dividing by the lengths gives
the cosine. Nothing in this argument depends on `d`: it holds in 384 dimensions exactly as in 2.

**Worked example (2-D).** `a = (3, 4)`, `b = (4, 3)`: `cos = 24 / (5 · 5) = 0.96` (θ ≈ 16.3°).

**Worked example (3-D).** `u = (1, 2, 2)`, `v = (2, 1, 2)`: `cos = 8 / (3 · 3) = 8/9 ≈ 0.889`.

**Why it is the default for text embeddings:** meaning lives in direction (§2.2), and cosine
measures exactly direction. Most text-embedding models, E5 included, are trained with cosine
similarity inside their loss ([01 §1.4](01-embedding-fundamentals.md#14-how-embeddings-acquire-useful-relationships-during-training)).

> **Simplification:** "cosine similarity" is not a metric in the strict mathematical sense (it
> does not satisfy the triangle inequality); it is a similarity score. `1 − cos` is often called
> "cosine distance", also not a true metric. This rarely matters for ranking.

**Code:** `cosineSimilarity(a, b)` in [src/vector.ts](../src/vector.ts).

## 2.6 Euclidean distance

**Definition.** The straight-line distance between the arrow tips:

```
dist(a, b) = ‖a − b‖ = √((a₁ − b₁)² + … + (a_d − b_d)²)
```

**Worked examples.** `dist((3,4), (4,3)) = √(1 + 1) = √2 ≈ 1.414`.
`dist((1,2,2), (2,1,2)) = √(1 + 1 + 0) = √2`.

It is a **distance**, not a similarity: **smaller means closer**, and 0 means identical. It
depends on magnitude: `(1,2,3)` and `(10,20,30)` point the same way (cosine 1) but are
`9·‖(1,2,3)‖ ≈ 33.7` apart.

**Code:** `euclideanDistance(a, b)` in [src/vector.ts](../src/vector.ts). Rankings by this metric
sort ascending ([src/retrieval.ts](../src/retrieval.ts) `rankDocuments`).

## 2.7 Normalization

**Definition.** Divide a vector by its length to get a **unit vector** (length 1) pointing the
same way:

```
â = a / ‖a‖
```

**Worked examples.** `(3, 4) / 5 = (0.6, 0.8)`; check: `√(0.36 + 0.64) = 1`.
`(1, 2, 2) / 3 = (⅓, ⅔, ⅔)`.

Normalization **discards magnitude and keeps direction**. The zero vector has length 0 and no
direction, so it cannot be normalized: the code throws `VectorError('ZERO_VECTOR')` instead of
dividing by zero (§2.10).

**Code:** `normalize(v)` in [src/vector.ts](../src/vector.ts).

## 2.8 Why cosine similarity equals the dot product for unit vectors

If `‖â‖ = ‖b̂‖ = 1`, the denominator of cosine is `1 · 1`:

```
cos(â, b̂) = (â · b̂) / (1 · 1) = â · b̂
```

And because cosine ignores length, `cos(â, b̂) = cos(a, b)`. So **after normalization, the dot
product _is_ the cosine similarity of the original vectors**. This is why vector databases and
many libraries normalize once at indexing time and then use the cheaper dot product.

**Check (3-D).** `û = (⅓, ⅔, ⅔)`, `v̂ = (⅔, ⅓, ⅔)`:
`û · v̂ = 2/9 + 2/9 + 4/9 = 8/9`, the same as `cos(u, v)` in §2.5.

**Measured (384-D):** across the ten Experiment 2 pairs, the dot product of normalized vectors
differed from cosine by at most about 1.6 × 10⁻¹⁵, which is floating-point rounding
([results/02-normalization.md](../results/02-normalization.md)).

## 2.9 Why all three metrics rank identically for unit vectors

**Claim.** For unit vectors, ordering documents by highest cosine, highest dot product, or
**lowest** Euclidean distance gives the same order.

**Proof.** Cosine and dot are equal (§2.8), so they agree. For distance, expand as in §2.5 with
`‖â‖ = ‖b̂‖ = 1`:

```
‖â − b̂‖² = ‖â‖² + ‖b̂‖² − 2 â·b̂ = 2 − 2 cos(a, b)
```

So `dist = √(2 − 2 cos)`. As `cos` increases, `2 − 2 cos` decreases, and so does its square
root. Distance is a **strictly decreasing function of cosine**, so the nearest document by
distance is the most similar by cosine, and likewise down the list. ∎

**Check (3-D).** `‖û − v̂‖² = (⅓ − ⅔)² + (⅔ − ⅓)² + 0 = 2/9`, and `2 − 2·(8/9) = 2/9`. ✓

**Measured.** On normalized vectors, cosine, dot and Euclidean produced **identical full
rankings** of all 14 documents for all 8 queries of Experiment 3; the identity above held to
within about 2 × 10⁻¹⁵ on every Experiment 2 pair.

### Without normalization, they can disagree

**Dot product vs cosine.** Query `q = (1, 0)`, documents `A = (0.1, 0)` (same direction, short)
and `B = (10, 5)` (26.6° away, long):

| | Cosine | Dot |
|---|---|---|
| A | **1.000** | 0.1 |
| B | 0.894 | **10** |

Cosine prefers A; the dot product prefers B because B is long. (Unit test: _"dot product can
disagree with cosine on unnormalized vectors"_ in [test/unit/retrieval.test.ts](../test/unit/retrieval.test.ts).)

**Euclidean vs cosine.** `q = (1, 0)`, `A = (3, 0)` (same direction, far away),
`B = (0.8, 0.6)` (36.9° away, close by): cosine prefers A (1.0 vs 0.8), Euclidean prefers B
(`dist = 0.632` vs `2`).

**Measured on real raw embeddings (Experiment 3):** no query had a raw dot-product ranking identical
to its cosine ranking (Kendall's τ 0.52–0.76), and the two documents with the longest vectors
(`deadlocks`, `caching`) dominated raw-dot top-3 lists. Raw Euclidean disagreed less
(τ 0.80–0.96) ([results/03-ranking-equivalence.md](../results/03-ranking-equivalence.md)).

> **Rule:** use cosine, _or_ normalize and then use any of the three. Use raw dot product only if
> the model was trained for it and its documentation says magnitude is meaningful.

## 2.10 Computational complexity

For vectors of dimension `d`:

| Operation | Arithmetic passes | Passes as implemented (incl. validation) | Time | Extra space |
|---|---|---|---|---|
| `dot` | 1 | 3 (check a, check b, multiply-add) | O(d) | O(1) |
| `l2Norm` | 1 | 2 (check, sum of squares) | O(d) | O(1) |
| `euclideanDistance` | 1 | 3 | O(d) | O(1) |
| `cosineSimilarity` (dot + two norms) | 3 | 7 | O(d) | O(1) |
| `normalize` | 2 (norm, then divide) | 3 | O(d) | O(d), the new vector |

Every function first checks its inputs (`assertValid` loops over each vector looking for
non-finite values), so the implementation makes more passes than the arithmetic needs. That is a
deliberate trade of speed for safety ([§2.11](#211-numerical-precision-and-edge-cases)); a
production library would validate once at the boundary, not on every call.

Searching `N` documents by brute force costs `N` similarity computations, O(N·d), plus sorting
(see [05 §5.9](05-semantic-search.md#59-time-and-space-complexity)).

**Measured (Experiment 8, d = 384, one process per operation):** dot product and Euclidean
distance ≈ 0.55 µs, cosine ≈ 1.35 µs per call ([results/08-latency.md](../results/08-latency.md)).
The pass counts predict cosine ≈ 7/3 ≈ 2.3× a dot product; measured ≈ 2.4×. Normalizing once at
index time and then using the dot product is the standard optimisation.

## 2.11 Numerical precision and edge cases

Computers store real numbers approximately. The model computes in **float32** (about 7
significant decimal digits); `tolist()` converts the values to JavaScript numbers, and all
arithmetic in `src/vector.ts` happens in **float64** (about 16 digits).

| Case | Problem | What the code does |
|---|---|---|
| Empty vector | No length, no direction; formulas are meaningless | throws `EMPTY_VECTOR` |
| Different dimensions | Coordinates do not correspond; usually means two models were mixed | throws `DIMENSION_MISMATCH` |
| `NaN` / `±Infinity` in input | One NaN makes every result NaN, and NaN compares false with everything, silently corrupting a sort | throws `NON_FINITE_VALUE` |
| Zero vector in cosine or normalize | Division by zero | throws `ZERO_VECTOR` |
| Overflow (`(1e200)² = Infinity`) | Finite inputs, infinite result | throws `NUMERIC_OVERFLOW` |
| Underflow (`(1e-200)² = 0`) | A non-zero vector's length rounds to 0 and would be mistaken for the zero vector | throws `NUMERIC_UNDERFLOW` |
| Cosine of parallel vectors | Rounding can yield `1.0000000000000002` | result clamped to [−1, 1] |

Why throw rather than return `0` or `NaN`? Because **a silently wrong similarity score produces a
plausible-looking wrong ranking**. A loud error at the point of failure is far cheaper to debug.
Every case above has a test in [test/unit/vector.test.ts](../test/unit/vector.test.ts).

Two further precision facts worth knowing:

- **Order of summation matters slightly.** Floating-point addition is not associative, so
  different implementations (a GPU, a SIMD library, this loop) can differ in the last digits.
  Never compare similarity scores for exact equality across systems.
- **Rounding residuals are tiny here.** Experiment 2's identity checks had errors around 10⁻¹⁵,
  far below any difference that changes a ranking in this corpus (the smallest ranking-deciding gap
  in Experiment 7 was about 10⁻⁴).

## 2.12 How the mathematics maps to the code

| Concept | Function | File |
|---|---|---|
| a · b | `dot` | [src/vector.ts](../src/vector.ts) |
| ‖a‖ | `l2Norm` | [src/vector.ts](../src/vector.ts) |
| a / ‖a‖ | `normalize` | [src/vector.ts](../src/vector.ts) |
| cos(a, b) | `cosineSimilarity` | [src/vector.ts](../src/vector.ts) |
| ‖a − b‖ | `euclideanDistance` | [src/vector.ts](../src/vector.ts) |
| Input validation | `assertValid`, `assertPair`, `assertFiniteResult` | [src/vector.ts](../src/vector.ts) |
| Ranking by any metric | `rankDocuments` | [src/retrieval.ts](../src/retrieval.ts) |

An implementation detail with a measured effect: `normalize` builds its result with `Array.map`.
An earlier version pre-sized the array (`new Array(n)`) and filled it. In V8 that creates a
"holey" array, and later dot products on it measured about **2.2× slower** (1.20 µs vs 0.54 µs,
a one-off measurement during development, not in `results/`).
Fast enough either way for 14 documents, but a reminder that micro-level choices show up in
micro-benchmarks ([04 – Experiment 8](04-experiments-and-findings.md#experiment-8-latency)).

## 2.13 From 2-D to 384-D: what changes and what does not

**Unchanged:** every definition, every identity in §2.8–2.9, every complexity bound.

**Changed, and counter-intuitive:**

- **Random directions are nearly perpendicular.** In high dimensions, two random unit vectors
  almost always have cosine close to 0. A trained model does not produce random directions.
  This model packs all text into a narrow cone, which is why even unrelated pairs score about
  0.8 ([03 §3.8](03-embedding-models.md#38-model-specific-similarity-distributions)).
- **Small differences, big consequences.** With all scores between about 0.76 and 1.0, the gaps
  that decide rankings are small: 0.0012 separated the top three documents for one query in
  Experiment 7. Intuitions from 2-D drawings, where angles look large, overstate how far apart
  real embeddings are.

## References

- Strang, G. _Introduction to Linear Algebra_ (any edition): dot product, norms, law of cosines.
- 3Blue1Brown, _Essence of Linear Algebra_, chapter "Dot products and duality": [youtube.com/@3blue1brown](https://www.youtube.com/@3blue1brown)
- Goldberg, D. (1991). _What Every Computer Scientist Should Know About Floating-Point Arithmetic_. ACM Computing Surveys 23(1).
