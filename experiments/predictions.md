# Predictions, recorded before running the experiments

Fill this in **before** running `npm run experiments`, then commit it. The commit timestamp
proves the predictions came first. Afterwards, compare against `results/*.md` and note where
you were wrong and why; those surprises are the most useful part of the exercise.

Similarity scores here are cosine similarity, from −1 (opposite) to 1 (same direction).
Write a number, a range (`0.6–0.8`) or a relative claim (`lower than paraphrasing`).
Leave the "Reasoning" column brief: what mental model led to the guess?

**Predicted by:** Tajul Islam · **Date:** 2026-12-21 20:36

## Before you start: two calibration guesses

1. What cosine similarity would you expect between two completely unrelated sentences
   (say, about cooking and about databases)? 0
2. Is the full −1 to 1 range used in practice, or do scores cluster somewhere? range

## Experiment 1: controlled pairs (`npm run exp:pairs`)

| Category | Text A | Text B | Predicted cosine | Reasoning |
| --- | --- | --- | --- | --- |
| Identity | PostgreSQL | PostgreSQL | close to 1 | |
| Related concepts | PostgreSQL | MySQL | less than 1 but greater than 0 | |
| Unrelated concepts | PostgreSQL | Elephant | close to 0 | |
| Paraphrasing | Reduce database latency | Make SQL queries faster | close to 1 | |
| Negation | Allow expired tokens | Do not allow expired tokens | close to or equal -1 | |
| Antonyms | Increase memory usage | Decrease memory usage | -1 | |
| Exact identifiers | ERR_AUTH_401 | ERR_AUTH_403 | 0.5 | |
| Multilingual | Database connection failed | ডেটাবেস সংযোগ ব্যর্থ হয়েছে | no idea | |
| Code identifiers | calculateMonthlyRevenue | calcMthRev | close to 0.5 | |
| Ambiguity | Bank account | River bank | no idea | |

Rank the ten categories from most to least similar: Identity, Paraphrasing, Related concepts, multi lingual, code identifiers, exact identifiers, unrelated concepts, antonyms, negation

Which pair do you expect the model to get most "wrong" from a human point of view? Ambiguity

## Experiment 2: normalization (`npm run exp:normalization`)

| Question | Prediction |
| --- | --- |
| Does normalizing change cosine similarity? |no |
| Does it change the dot product? | yes|
| Does it change Euclidean distance? | yes|
| Raw vector magnitudes: all ≈ 1, or something else? Roughly what range? |do not follow |
| Does ‖u − v‖² = 2 − 2·cos hold exactly, approximately, or not at all on real vectors? | cant recall the formula|

## Experiment 3: ranking equivalence (`npm run exp:ranking`)

| Question | Prediction |
| --- | --- |
| On **normalized** vectors, do cosine, dot and Euclidean give identical rankings for all 8 queries? | |
| On **raw** vectors, does the dot-product ranking match cosine for all 8 queries? | |
| On **raw** vectors, does the Euclidean ranking match cosine for all 8 queries? | |
| If raw rankings differ, mostly at the top or lower down? | |

## Experiment 4: dilution (`npm run exp:dilution`)

Query: _How does a circuit breaker protect a system from a failing dependency?_ against the
`circuit-breaker` document with 0–16 unrelated sentences appended.

| Variant | Predicted cosine (or trend) | Predicted rank of 14 |
| --- | --- | --- |
| +0 sentences | | |
| +1 | | |
| +2 | | |
| +4 | | |
| +8 | | |
| +16 | | |
| Relevant text, then long filler (over 512 tokens) | | |
| Long filler, then relevant text (relevant part cut off) | | |
| Long filler only | | |

Shape of the curve (linear, sudden drop, levels off)? ______

## Experiment 5: mixed-topic documents (`npm run exp:mixed-topic`)

Two merged documents are added to the corpus: deadlocks + rate limiting, and JWT
authentication + message queues. The originals stay in.

| Query | Merged doc ranks above or below the original? | Predicted rank of merged doc (of 16) |
| --- | --- | --- |
| How does a database resolve two transactions blocking each other? | | |
| How do servers throttle clients that send too many requests? | | |
| How can a server trust a user's identity without looking up a session? | | |
| How can services communicate asynchronously? | | |

## Experiment 6: keyword vs semantic (`npm run exp:keyword`)

| Query | Semantic search ranks the intended doc 1st? | Keyword match ranks it 1st? |
| --- | --- | --- |
| ERR_AUTH_403 | | |
| ERR_AUTH_401 | | |
| ERR_DB_503 | | |
| calculateMonthlyExpenses | | |
| calculateMonthlyChurn | | |
| INC-20417 | | |
| purchase rejected by the bank | | |
| user is logged in but not permitted to open this page | | |

For the identifier queries, how big a margin do you expect between the intended document and
the next best one under semantic search: large, small or negative? ______

## Experiment 7: retrieval without shared words (`npm run exp:retrieval`)

| Id | Query | Intended doc | Predicted rank of 14 |
| --- | --- | --- | --- |
| q1 | my SELECT statements crawl as the dataset grows | db-indexing | |
| q2 | reuse sockets to the SQL server rather than dialing for each call | connection-pooling | |
| q3 | remember answers to costly calculations so they aren't recomputed | caching | |
| q4 | prevent duplicate orders when a buyer clicks the button repeatedly | idempotency | |
| q5 | my API calls get rejected once I hammer the endpoint | rate-limiting | |
| q6 | give up quickly on an unhealthy remote service to avoid cascading outages | circuit-breaker | |
| q7 | nodes losing contact with each other and serving stale reads | cap-theorem | |
| q8 | proving who a caller is with a cryptographically stamped credential | jwt-authentication | |

How many of 8 at rank 1? ______ In the top 3? ______
Gap between the best and worst document's score for a typical query: ______

## Experiment 8: latency (`npm run exp:latency`)

| Measurement | Prediction |
| --- | --- |
| Model load in a fresh process (ms) | |
| First inference after load, one short text (ms) | |
| Warm inference, one text (ms) | |
| Warm inference, 14 texts in one batch (ms) | |
| Is batching 14 texts faster per text than one at a time? By how much? | |
| One cosine similarity on 384 dimensions (µs) | |
| Brute-force top-3 over 14 documents (µs) | |
| Roughly how many documents could brute force score in the time of one query embedding? | |

## After the run

Biggest surprise: ______

Prediction that was most wrong, and what the correct mental model is: ______
