# Evaluation

## What is measured

HotpotQA questions need facts from two Wikipedia paragraphs. The benchmark pools the paragraphs of all
questions in a split, including HotpotQA's distractors, into one corpus and asks each system for 5 chunks.

- **Both found** (headline): share of questions where both needed paragraphs were retrieved
- **Recall**: average share of the needed paragraphs that were retrieved
- **Answer in context**: share where the answer text appears in the retrieved chunks, leaving out yes/no questions
- **Bridge and comparison**: the headline for each question type
- **Answers correct** (only with `--answers`): Claude's short answer against the reference

"Both found" is a retrieval metric. It is not answer accuracy, and must not be described as such.

## Systems

| Name | What it is |
|---|---|
| Standard RAG (vector) | Top 5 by cosine similarity |
| Vector + re-ranker | Top 12 by cosine similarity, re-ranked by the same cross-encoder |
| GraphRAG | The full pipeline in offline mode |

The middle system shows how much of the gain comes from the graph rather than from re-ranking alone.

## Rules

1. Tune on `dev` (100 questions). Run `test` (300 different questions) when tuning is finished.
2. If settings change because of a `test` result, those questions are no longer unseen. Pick new offsets in `eval/data.py`.
3. Quote the metric, the number of questions and the 95% interval with every figure.
4. Say whether a gain is in percentage points or relative.
5. `eval/results.json` is written by the benchmark only. Never edit it by hand.

## Limits

- One dataset, English Wikipedia text, short paragraphs. Results on other documents will differ.
- About 3,000 paragraphs, far fewer than a production corpus.
- Ingestion and planning run offline, so the effect of Claude on them is not measured.
