# Batch Execution

DistillKit enforces a deterministic hierarchy:

```text
TOTAL QUESTIONS = NUMBER OF BATCHES × 10 × QUESTIONS PER SET
```

- Batches execute sequentially by default.
- Within each set, questions are generated first, deduplicated across all prior sets/batches, and persisted as `PENDING` records in SQLite.
- Answers are generated via separate inference calls bounded by `execution.max_concurrent_requests` (`asyncio.Semaphore`).
- Each completed or failed answer is immediately persisted to SQLite.
- Batch JSON/JSONL files are written atomically only after all sets in the batch finish.
