---
name: benchmark
description: Measure retrieval accuracy of GraphRAG against standard RAG and report it honestly. Use when asked about accuracy, before and after retrieval changes, or to refresh the numbers in the README.
---
1. Read `context/evaluation.md`.
2. While tuning: `python -m eval.benchmark --split dev`. Add `--rebuild` if anything in `app/ingestion` changed.
3. For numbers that will be published: `python -m eval.benchmark --split test --save`, once, after tuning is finished.
4. `--answers N` also grades written answers. It makes 2 x N paid Claude calls, so ask the user first.
5. Copy figures from the output. If they changed, update the results table in `README.md` to match `eval/results.json`.

Always report the metric name, the number of questions, the 95% interval, and any question type
where GraphRAG does worse.
