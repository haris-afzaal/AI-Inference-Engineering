# Day 57: Inference Service Metric Contract & Log Correlation Policy

## 1. Design Principles

- **Prometheus Metrics (GET /metrics):** Track aggregated service behavior using bounded, low-cardinality labels.
- **Structured JSONL Logs (logs/*.jsonl):** Track per-request execution traces keyed by request_id, terminal reason, error_code, duration_ms, and prompt_chars.

## 2. Label Safety Classification

| Label Candidate | Classification | Allowed Values / Bound | Cardinality Impact |
|---|---|---|---|
| model | BOUNDED (Safe) | Configured model ID | <= 4 |
| endpoint | BOUNDED (Safe) | /generate, /healthz, /readyz | 3 |
| outcome | BOUNDED (Safe) | completed, cancelled, timed_out, rejected, failed | 5 |
| stage | BOUNDED (Safe) | queued, in_flight | 2 |
| error_code | BOUNDED (Safe) | Defined finite error-code enum | 12 |
| device / memory_type | BOUNDED (Safe) | cuda:0 or cpu_fallback / allocated, reserved, total | <= 6 |
| request_id | UNSAFE (Forbidden) | Unique per request | Unbounded |
| prompt / output_text | UNSAFE (Forbidden) | Arbitrary user content | Unbounded + PII risk |
| error_message / client_ip | UNSAFE (Forbidden) | Dynamic stack/IP strings | Unbounded |

## 3. Worst-Case Time-Series Budget

- TTFT Histogram: 2 models * 5 outcomes * 14 series = 140 series.
- ITL Histogram: 2 models * 13 series = 26 series.
- Target total service footprint: < 250 active time series.

## 4. Operational Log Correlation (Task 4)

When a Prometheus alert or histogram quantile shows elevated TTFT or REQUEST_DEADLINE_EXCEEDED errors, operators pivot to JSONL logs.

### Find matching errors

```bash
grep '"error_code": "REQUEST_DEADLINE_EXCEEDED"' logs/day55-lifecycle-run.jsonl
```

### Trace one request lifecycle

```bash
grep '"request_id": "req-001"' logs/day55-lifecycle-run.jsonl
```

Expected lifecycle:

accepted -> queued -> started -> first_chunk -> terminal

### Verify forbidden fields are absent from metric labels

```bash
grep -nE 'request_id|prompt|client_ip|user_id|output_text|error_message' artifacts/day57-metric-catalog.csv
```

Note: This last command should find the forbidden-label documentation column too. It is not evidence that those labels are actually exported.
