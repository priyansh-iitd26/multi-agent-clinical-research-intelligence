# Multi-Agent System Architecture

## Architecture Model

* **Pattern:** Hub-and-spoke fan-out / fan-in
* **Coordination:** The supervisor acts as the sole coordinator; there are **no direct agent-to-agent handoffs**.
* **State Management:** All execution context, intermediate findings, and metadata flow exclusively through a shared `GraphState`.

---

## Routing Flow

```text
Client POST /api/v1/analyze
      │
      ▼
supervisor_route          (generates run_id, initializes empty shared state)
      │
      ├─────────────────────────┬─────────────────────────┐
      ▼                         ▼                         ▼
broken_promises_agent     missing_results_agent     pattern_finder_agent
(outcome switching)       (completed trials,        (cross-study patterns)
                           no results)
      │                         │                         │
      ├─────────────────────────┼─────────────────────────┤
      ▼                         ▼                         ▼
side_effect_agent         timeline_agent            track_record_agent
(safety gaps)             (silent delays past       (sponsor credibility /
                           completion)               non-compliance)
      │                         │                         │
      └─────────────────────────┼─────────────────────────┘
                                ▼
FAN-IN: supervisor_compile  (runs only after ALL six finish; reads all
      │                      signals, ranks by confidence, writes final brief)
      ▼
END ──▶ HITL review routing ──▶ Response
```

### Execution Stages

1. **Ingestion (`POST /api/v1/analyze`):** Client submits an analysis request.
2. **Initialization (`supervisor_route`):** Generates a unique `run_id` and initializes an empty shared `GraphState`.
3. **Parallel Fan-Out:** All six specialist agents execute concurrently against the initialized state:

| Specialist Agent | Domain Responsibility |
| :--- | :--- |
| `broken_promises_agent` | Detects outcome switching |
| `missing_results_agent` | Identifies completed trials with no posted results |
| `pattern_finder_agent` | Uncovers cross-study anomalies and patterns |
| `side_effect_agent` | Flags safety and adverse-event reporting gaps |
| `timeline_agent` | Tracks silent delays past primary/study completion dates |
| `track_record_agent` | Evaluates sponsor credibility and historical non-compliance |

4. **Synchronization & Synthesis (`supervisor_compile`):** Acts as a fan-in barrier, executing only after **all six** specialist agents have completed. It reads all collected signals, ranks them by confidence, and compiles the final intelligence brief.
5. **Completion (`END`):** Routes the compiled brief into Human-in-the-Loop (HITL) review before returning the final response to the client.

---

## Context & State Passing

Context flows deterministically without cross-agent coupling through the shared `GraphState`:

* **Read Access:** Each specialist receives the full `GraphState` upon invocation.
* **Parallel Write Operations:**
  * Appends discovered `SignalOutput` objects to the shared `signals` list.
  * Appends its identifier (`AGENT_NAME`) to the shared `agents_activated` list.
* **Conflict-Free Merging:** LangGraph merges concurrent writes across parallel branches using the `_merge_lists` reducer (list append), ensuring parallel agents never overwrite one another's outputs.
* **Final Aggregation:** Once all six branches resolve, `supervisor_compile` consumes the merged `signals` and `agents_activated` lists to produce the final ranked intelligence brief.