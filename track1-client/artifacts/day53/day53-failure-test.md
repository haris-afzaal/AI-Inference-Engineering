# Day 53 Bounded Failure Test

- **Broken Assumption:** `INFERENCE_DRAIN_TIMEOUT_SEC=0.05` while an accepted streaming request requires ~1.5s (`5 chunks x 0.3s`).
- **Observed Symptom:** On `SIGTERM`, `/readyz` flips to `503` (`draining`), drain waits 0.05s, hits `drain_deadline_exceeded`, cancels remaining active tasks, records `expired_in_flight: 1` in `logs/day53-drain.jsonl`, and exits cleanly (`exit_code=0`).
- **Restore:** Default `INFERENCE_DRAIN_TIMEOUT_SEC=5.0` restored in `service/app.py`; all `tests/test_lifecycle.py` tests pass.
