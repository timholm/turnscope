package scoring

import (
	"sort"

	"github.com/timholm/turnscope/internal/trace"
)

// MarginalAnalyzer identifies high-value, wasteful, and early-stop turns
// from a scored trajectory.
type MarginalAnalyzer struct {
	// EarlyStopThreshold is the cumulative belief at which we can stop early.
	EarlyStopThreshold float64
	// WastefulThreshold is the minimum InfoGain to be considered non-wasteful.
	WastefulThreshold float64
	// TopN is how many top turns to include in the summary.
	TopN int
}

// NewMarginalAnalyzer creates a MarginalAnalyzer with sensible defaults.
func NewMarginalAnalyzer() *MarginalAnalyzer {
	return &MarginalAnalyzer{
		EarlyStopThreshold: 0.85,
		WastefulThreshold:  0.02,
		TopN:               3,
	}
}

// Analyze populates trace.Summary with aggregate metrics and marks early-stop turns.
func (a *MarginalAnalyzer) Analyze(t *trace.Trace) {
	if len(t.Turns) == 0 {
		return
	}

	// Ensure all turns are scored.
	for _, turn := range t.Turns {
		if turn.Score == nil {
			turn.Score = &trace.TurnScore{}
		}
	}

	earlyStopIdx := -1
	wasteful := 0
	var totalGain float64

	for i, turn := range t.Turns {
		if turn.Score.InfoGain < a.WastefulThreshold {
			turn.Score.IsWasteful = true
			wasteful++
		}
		if turn.Score.InfoGain > 0 {
			totalGain += turn.Score.InfoGain
		}
		// Mark the first turn where cumulative belief exceeds threshold.
		if earlyStopIdx == -1 && turn.Score.CumulativeBelief >= a.EarlyStopThreshold {
			earlyStopIdx = i
			turn.Score.IsEarlyStop = true
		}
	}

	maxBelief := 0.0
	for _, turn := range t.Turns {
		if turn.Score.CumulativeBelief > maxBelief {
			maxBelief = turn.Score.CumulativeBelief
		}
	}

	// Compute estimated savings: fraction of turns after the early stop point.
	estimatedSavings := 0.0
	if earlyStopIdx >= 0 && len(t.Turns) > 1 {
		turnsAfterStop := len(t.Turns) - earlyStopIdx - 1
		estimatedSavings = float64(turnsAfterStop) / float64(len(t.Turns))
	}

	wastePercent := 0.0
	if len(t.Turns) > 0 {
		wastePercent = float64(wasteful) / float64(len(t.Turns)) * 100
	}

	// Find top-N turns by marginal gain.
	topTurns := topNByMarginalGain(t.Turns, a.TopN)

	t.Summary = &trace.TraceSummary{
		TotalTurns:       len(t.Turns),
		WastefulTurns:    wasteful,
		EffectiveTurns:   len(t.Turns) - wasteful,
		EarlyStopIndex:   earlyStopIdx,
		WastePercent:     wastePercent,
		TotalInfoGain:    totalGain,
		MaxBeliefScore:   maxBelief,
		EstimatedSavings: estimatedSavings,
		TopTurns:         topTurns,
	}
}

// topNByMarginalGain returns the indices of the top-N turns by MarginalGain.
func topNByMarginalGain(turns []*trace.Turn, n int) []int {
	type indexedGain struct {
		idx  int
		gain float64
	}
	gains := make([]indexedGain, len(turns))
	for i, t := range turns {
		g := 0.0
		if t.Score != nil {
			g = t.Score.MarginalGain
		}
		gains[i] = indexedGain{i, g}
	}
	sort.Slice(gains, func(i, j int) bool {
		return gains[i].gain > gains[j].gain
	})
	if n > len(gains) {
		n = len(gains)
	}
	result := make([]int, n)
	for i := 0; i < n; i++ {
		result[i] = gains[i].idx
	}
	return result
}
