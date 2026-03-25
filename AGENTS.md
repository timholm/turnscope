# turnscope

## Overview

Turnscope is a Go library for scoring multi-turn LLM agent trajectories using the IGPO (Information-Gain Policy Optimization) framework. It ingests agent traces in OpenTelemetry, LangChain, or generic JSON formats, scores each turn by its marginal belief contribution toward the final answer, and identifies wasteful steps and optimal early-stopping points. It is designed for platform engineering and ML ops teams who want to reduce LLM API spend on agentic workflows and generate pruned fine-tuning datasets.

## Quick Start

```
make build
make test
```

## Key Files

| File | Description |
|------|-------------|
| `internal/trace/types.go` | All shared data types: Trace, Turn, TurnScore, TraceSummary, GlobalStats, Role |
| `internal/trace/store.go` | Thread-safe in-memory trace store (Add, Get, List, Delete, Len) |
| `internal/ingestion/parser.go` | AutoParser: detects format by JSON key inspection, dispatches to correct parser, handles JSONL |
| `internal/ingestion/otel.go` | OTelParser: OTLP JSON ingestion, span grouping by traceId, LLM attribute extraction |
| `internal/ingestion/langchain.go` | LangChainParser (messages[]) and GenericParser (turns[]/messages[] with role/input/output) |
| `internal/scoring/belief.go` | BeliefEngine: tokenization, stop-word removal, TF cosine similarity |
| `internal/scoring/infogain.go` | InfoGainScorer: accumulates context per turn, computes B(t)−B(t−1), normalizes marginal gains |
| `internal/scoring/marginal.go` | MarginalAnalyzer: early-stop detection (cumulative belief ≥ threshold), top-N by marginal gain |
| `internal/scoring/aggregator.go` | Aggregator: runs scorer then analyzer; ComputeGlobalStats across trace sets |
| `internal/pruning/optimizer.go` | Optimizer: removes wasteful turns, respects KeepUserTurns/KeepSystemTurns, enforces MinTurns |

## How to Extend

**New ingestion format:**
1. Add a struct implementing `ingestion.Parser` (single method: `Parse(io.Reader) ([]*trace.Trace, error)`) in `internal/ingestion/`
2. Add a format detection check in `AutoParser.ParseBytes` in `internal/ingestion/parser.go`

**New scoring metric:**
1. Add a field to `trace.TurnScore` in `internal/trace/types.go`
2. Populate it in `InfoGainScorer.ScoreTurns` in `internal/scoring/infogain.go`

**New pruning strategy:**
1. Add a config field to `pruning.Config` in `internal/pruning/optimizer.go`
2. Extend `Optimizer.shouldKeep` to apply the new rule

**Custom thresholds:**
```go
// Wasteful threshold and early-stop threshold
agg := scoring.NewAggregatorWithConfig(0.01, 0.90)

// Pruning config
cfg := pruning.DefaultConfig()
cfg.WastefulThreshold = 0.01
cfg.MinTurns = 2
opt := pruning.NewOptimizer(cfg)
```

## Testing

Run all tests:
```
make test
```

This runs `go test ./...` across all packages.

To add a new test:
- Place it in the same package as the code under test (e.g., `internal/scoring/infogain_test.go`)
- Use table-driven tests with a `[]struct{ name, input, want }` pattern
- Construct `trace.Trace` and `trace.Turn` literals directly; no file I/O needed for unit tests
- For ingestion tests, pass raw JSON strings via `strings.NewReader`
