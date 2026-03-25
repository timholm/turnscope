# turnscope

Score multi-turn LLM agent trajectories to identify wasteful steps, optimal early-stopping points, and high-value turns.

## What it does

Turnscope ingests OpenTelemetry-compatible agent traces and scores each turn using the IGPO (Information-Gain Policy Optimization) framework from [arxiv:2510.14967](https://arxiv.org/abs/2510.14967). For every turn it computes a marginal belief update — the increase in cosine similarity between the accumulated context and the final answer — and flags turns that fall below a configurable information-gain threshold as wasteful. The result is a scored trajectory dataset that pinpoints redundant steps and the earliest turn at which the agent could have stopped, enabling downstream fine-tuning of leaner agents.

## Install

```
go get github.com/timholm/turnscope
```

Or build from source:

```
git clone https://github.com/timholm/turnscope.git
cd turnscope
make build
```

## Usage

**Score a trace parsed from a JSON file:**

```go
package main

import (
    "fmt"
    "github.com/timholm/turnscope/internal/ingestion"
    "github.com/timholm/turnscope/internal/scoring"
)

func main() {
    traces, err := ingestion.NewAutoParser().ParseFile("trace.json")
    if err != nil {
        panic(err)
    }

    agg := scoring.NewAggregator()
    stats := agg.ScoreAll(traces)

    fmt.Printf("Traces: %d\n", stats.TraceCount)
    fmt.Printf("Avg waste: %.1f%%\n", stats.AvgWastePercent)
    fmt.Printf("Avg turns: %.1f\n", stats.AvgTurnsPerTrace)
}
```


**Prune wasteful turns from a scored trace:**

```go
import (
    "github.com/timholm/turnscope/internal/pruning"
    "github.com/timholm/turnscope/internal/scoring"
)

agg := scoring.NewAggregator()
agg.ScoreTrace(myTrace)

opt := pruning.NewOptimizer(pruning.DefaultConfig())
result := opt.Prune(myTrace)

fmt.Printf("Removed %d turns (%.0f%% savings)\n",
    len(result.RemovedAt), result.Savings*100)
```


## API

### ingestion

**`AutoParser`** — auto-detects format (OTLP JSON, LangChain messages, generic turns/messages array, JSONL) and delegates to the appropriate parser.

```go
p := ingestion.NewAutoParser()
traces, err := p.ParseFile("trace.json")       // from file
traces, err := p.ParseBytes(data)              // from []byte
```

**`OTelParser`** — parses OTLP JSON exports (`resourceSpans` key). Groups spans by `traceId`, extracts `llm.input`/`llm.output`/`gen_ai.prompt`/`gen_ai.completion` attributes.

```go
p := ingestion.NewOTelParser()
traces, err := p.Parse(r)   // r is io.Reader
```

**`LangChainParser`** — parses LangChain callback JSON (`messages` key with `role`/`content` fields).

```go
p := ingestion.NewLangChainParser()
traces, err := p.Parse(r)
```

**`GenericParser`** — parses a simple JSON format with a `turns` or `messages` array containing `role`, `input`, `output`/`content` fields.

```go
p := ingestion.NewGenericParser()
traces, err := p.Parse(r)
```

### scoring

**`Aggregator`** — runs the full IGPO pipeline (belief scoring + marginal analysis) over one or many traces.

```go
agg := scoring.NewAggregator()
agg.ScoreTrace(t)                      // single trace, mutates t.Turns[*].Score and t.Summary
stats := agg.ScoreAll(traces)          // all traces, returns GlobalStats

// Custom thresholds
agg := scoring.NewAggregatorWithConfig(wastefulThreshold, earlyStopThreshold float64)
```

**`InfoGainScorer`** — computes per-turn `BeliefScore`, `InfoGain`, `MarginalGain`, and `IsWasteful`.

```go
s := scoring.NewInfoGainScorer(0.02)   // threshold: min InfoGain to be non-wasteful
s.ScoreTurns(t)
```

**`BeliefEngine`** — TF cosine similarity between accumulated turn context and the reference answer.

```go
e := scoring.NewBeliefEngine()
score := e.BeliefScore(context, reference)  // returns float64 in [0, 1]
```

**`MarginalAnalyzer`** — identifies early-stop index, wasteful turns, top-N turns, and populates `t.Summary`.

```go
a := scoring.NewMarginalAnalyzer()
// a.EarlyStopThreshold = 0.85  (default)
// a.WastefulThreshold  = 0.02  (default)
// a.TopN               = 3     (default)
a.Analyze(t)
```

**`ComputeGlobalStats(traces []*trace.Trace) trace.GlobalStats`** — aggregates `WastePercent`, `EarlyStopIndex`, turns per trace, and info gain per turn across all traces.

### pruning

**`Optimizer`** — removes wasteful turns from a trace without modifying the original.

```go
cfg := pruning.DefaultConfig()
// cfg.WastefulThreshold       = 0.02
// cfg.MinTurns                = 1
// cfg.KeepUserTurns           = true
// cfg.KeepSystemTurns         = true
// cfg.MaxRedundancySimilarity = 0.92
opt := pruning.NewOptimizer(cfg)
result := opt.Prune(t)   // returns *PruneResult{Original, Pruned, RemovedAt, Savings}
```

### trace types

```go
trace.Trace       // full trajectory: ID, Source, Turns, FinalAnswer, Question, Summary
trace.Turn        // single step: Index, Role, Input, Output, TokensIn, TokensOut, Score
trace.TurnScore   // BeliefScore, InfoGain, MarginalGain, IsWasteful, IsEarlyStop, CumulativeBelief
trace.TraceSummary // TotalTurns, WastefulTurns, EarlyStopIndex, WastePercent, EstimatedSavings
trace.GlobalStats  // TraceCount, AvgWastePercent, AvgEarlyStopIndex, TotalWastefulTurns
```

## Architecture

```
internal/
  trace/
    types.go      — Trace, Turn, TurnScore, TraceSummary, GlobalStats, Role types
    store.go      — thread-safe in-memory Store (Add, Get, List, Delete, Len)
  ingestion/
    parser.go     — AutoParser: format detection and dispatch (OTLP, LangChain, generic, JSONL)
    otel.go       — OTelParser: OTLP JSON span ingestion grouped by traceId
    langchain.go  — LangChainParser (messages[]) and GenericParser (turns[]/messages[])
  scoring/
    belief.go     — BeliefEngine: TF cosine similarity for belief score computation
    infogain.go   — InfoGainScorer: per-turn B(t) - B(t-1) marginal belief updates
    marginal.go   — MarginalAnalyzer: early-stop detection, wasteful flagging, top-N turns
    aggregator.go — Aggregator: orchestrates scorer + analyzer; ComputeGlobalStats
  pruning/
    optimizer.go  — Optimizer: removes wasteful turns, enforces MinTurns, returns PruneResult
```

## References

### Research Papers

- [IGPO: Information-Gain Policy Optimization](https://arxiv.org/abs/2510.14967) — the belief-update scoring framework this project implements: each turn's value is B(t) − B(t−1), where B(t) is the cosine similarity between the accumulated trajectory context and the final reference answer

### Related Projects

- [langchain-ai/langchain](https://github.com/langchain-ai/langchain) — LangChain message/callback format supported as a native ingestion source
- [langgenius/dify](https://github.com/langgenius/dify) — Dify trace format studied for ingestion patterns
- [open-webui/open-webui](https://github.com/open-webui/open-webui) — open-webui conversation format studied for trace structure
- [nomic-ai/gpt4all](https://github.com/nomic-ai/gpt4all) — reference for local agent trace formats
- [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) — reference for low-level inference trace patterns
- [huggingface/transformers](https://github.com/huggingface/transformers) — reference for model output and token counting conventions
- [f/prompts.chat](https://github.com/f/prompts.chat) — reference for prompt/role conventions

### Market Analysis

Target buyers are platform engineering and ML ops teams at companies spending $10K+/month on LLM API calls for agentic workflows (e-commerce search, customer support, internal knowledge retrieval). Revenue model is open-core: the CLI analyzer is free and drives adoption, while the hosted daemon with continuous monitoring dashboards, alerting on trajectory regression, and automated fine-tune dataset generation is a SaaS at $500–2K/month per workspace. The moat is the information-gain scoring engine — a non-trivial implementation of IGPO's belief-update math adapted for production traces — combined with native integrations for LangChain, Dify, and OpenTelemetry that make it the path of least resistance for any team already running agents.

## License

MIT
