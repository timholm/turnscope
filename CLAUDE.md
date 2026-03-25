# turnscope

## Build & Test
- Build: make build
- Test: make test
- Language: Go

## Instructions
- Read SPEC.md for full requirements
- Implement all functionality described in SPEC.md
- Write real tests that pass
- Run make test before finishing

## Architecture

The codebase is organized into four internal packages with no external dependencies:

- **`internal/trace`** — data types only (Trace, Turn, TurnScore, TraceSummary, GlobalStats, Role). The Store provides a thread-safe in-memory map keyed by trace ID.
- **`internal/ingestion`** — parsers for OTLP JSON, LangChain messages, generic turn arrays, and JSONL. AutoParser detects format by inspecting top-level JSON keys (`resourceSpans` → OTel, `messages` → LangChain, `turns` → generic).
- **`internal/scoring`** — implements the IGPO framework. BeliefEngine computes TF cosine similarity. InfoGainScorer computes B(t) − B(t−1) per turn. MarginalAnalyzer finds early-stop index and top-N turns. Aggregator orchestrates both.
- **`internal/pruning`** — Optimizer removes turns where `IsWasteful == true`, always keeping user/system turns (configurable), and enforcing a MinTurns floor by re-adding highest-gain removed turns.

Entry point for scoring: `scoring.NewAggregator().ScoreAll(traces)`. Entry point for ingestion: `ingestion.NewAutoParser().ParseFile(path)`.

## Patterns

**Error handling:** errors are wrapped with `fmt.Errorf("context: %w", err)` at package boundaries; internal helpers return zero values on parse failure rather than propagating errors.

**Naming conventions:** constructors follow `New<Type>()` and `New<Type>WithConfig(...)`. Config structs use exported fields with defaults returned by `Default<Type>Config()` or `New<Type>()`.

**Test patterns:** tests live alongside source files in the same package. Use table-driven tests with named cases. Scoring tests construct `trace.Trace` literals directly without file I/O.

**Immutability:** Optimizer.Prune never modifies the original trace; it returns a new `*PruneResult` with a copied `Pruned` trace.

## Common Tasks

- **Add a new ingestion format:** add a parser struct implementing `Parser` interface in `internal/ingestion/`, then add format detection logic to `AutoParser.ParseBytes` in `parser.go`
- **Adjust scoring thresholds:** pass custom values to `scoring.NewAggregatorWithConfig(wastefulThreshold, earlyStopThreshold)` or modify `MarginalAnalyzer` fields directly
- **Add a pruning strategy:** extend `Optimizer.shouldKeep` in `internal/pruning/optimizer.go` or add fields to `Config`
- **Fix a scoring bug:** look in `internal/scoring/infogain.go` (per-turn belief computation) and `belief.go` (cosine similarity)
- **Run tests:** make test
