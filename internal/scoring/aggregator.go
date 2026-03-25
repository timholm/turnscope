package scoring

import (
	"github.com/timholm/turnscope/internal/trace"
)

// Aggregator runs the full IGPO scoring pipeline over a set of traces
// and computes global statistics.
type Aggregator struct {
	scorer   *InfoGainScorer
	analyzer *MarginalAnalyzer
}

// NewAggregator creates an Aggregator with default settings.
func NewAggregator() *Aggregator {
	return &Aggregator{
		scorer:   NewInfoGainScorer(0.02),
		analyzer: NewMarginalAnalyzer(),
	}
}

// NewAggregatorWithConfig creates an Aggregator with custom thresholds.
func NewAggregatorWithConfig(wastefulThreshold, earlyStopThreshold float64) *Aggregator {
	a := &Aggregator{
		scorer:   NewInfoGainScorer(wastefulThreshold),
		analyzer: NewMarginalAnalyzer(),
	}
	a.analyzer.WastefulThreshold = wastefulThreshold
	a.analyzer.EarlyStopThreshold = earlyStopThreshold
	return a
}

// ScoreTrace runs belief scoring and marginal analysis on a single trace.
func (a *Aggregator) ScoreTrace(t *trace.Trace) {
	a.scorer.ScoreTurns(t)
	a.analyzer.Analyze(t)
}

// ScoreAll scores all traces and returns global statistics.
func (a *Aggregator) ScoreAll(traces []*trace.Trace) trace.GlobalStats {
	for _, t := range traces {
		a.ScoreTrace(t)
	}
	return ComputeGlobalStats(traces)
}

// ComputeGlobalStats aggregates summary metrics across all scored traces.
func ComputeGlobalStats(traces []*trace.Trace) trace.GlobalStats {
	stats := trace.GlobalStats{
		TraceCount: len(traces),
	}
	if len(traces) == 0 {
		return stats
	}

	var totalWaste float64
	var totalEarlyStop float64
	var totalTurnsPerTrace float64
	var totalGainPerTurn float64
	gainCount := 0

	for _, t := range traces {
		if t.Summary == nil {
			continue
		}
		totalWaste += t.Summary.WastePercent
		if t.Summary.EarlyStopIndex >= 0 {
			totalEarlyStop += float64(t.Summary.EarlyStopIndex)
		}
		totalTurnsPerTrace += float64(t.Summary.TotalTurns)
		stats.TotalWastefulTurns += t.Summary.WastefulTurns
		stats.TotalTurns += t.Summary.TotalTurns

		for _, turn := range t.Turns {
			if turn.Score != nil && turn.Score.InfoGain > 0 {
				totalGainPerTurn += turn.Score.InfoGain
				gainCount++
			}
		}
	}

	n := float64(len(traces))
	stats.AvgWastePercent = totalWaste / n
	stats.AvgEarlyStopIndex = totalEarlyStop / n
	stats.AvgTurnsPerTrace = totalTurnsPerTrace / n
	if gainCount > 0 {
		stats.AvgInfoGainPerTurn = totalGainPerTurn / float64(gainCount)
	}
	return stats
}
