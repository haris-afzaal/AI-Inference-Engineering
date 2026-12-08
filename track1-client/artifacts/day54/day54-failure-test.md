# Day 54 Bounded Failure Test

- **Broken Assumptions:**
  1. Logging a forbidden high-cardinality/PII key (`raw_prompt`) via `extra`.
  2. Emitting a terminal state (`timed_out`) without a `reason`.
- **Observed Symptom:** `RequestLifecycleLogger.log_transition()` raised deterministic `ValueError` exceptions before writing to disk, keeping `logs/day54-request.jsonl` free of raw prompt text and incomplete terminal records.
- **Restore:** Normal bounded logging (`prompt_chars`, `reason`, `duration_ms`) verified via `tests/test_logging.py` (`4 passed`) and live correlation (`req-day54-live-01`, `req-day54-reject-02`).
