package scoring

import (
	"github.com/timholm/turnscope/internal/trace"
)

// InfoGainScorer computes per-turn information gain scores for an agent trajectory.
// It implements the IGPO framework: each turn's value is its marginal belief update
// B(t) - B(t-1), where B(t) is the cosine similarity between the accumulated
// context up to turn t and the final reference answer.
type InfoGainScorer struct {
	belief    *BeliefEngine
	threshold float64 // InfoGain below this is considered wasteful
}

// NewInfoGainScorer creates a scorer with the given wasteful-turn threshold.
// threshold is the minimum InfoGain to consider a turn non-wasteful (default 0.02).
func NewInfoGainScorer(threshold float64) *InfoGainScorer {
	if threshold <= 0 {
		threshold = 0.02
	}
	return &InfoGainScorer{
		belief:    NewBeliefEngine(),
		threshold: threshold,
	}
}

// ScoreTurns scores all turns in a trace and sets their Score fields.
// FinalAnswer must be set on the trace for scoring to be meaningful.
// If FinalAnswer is empty, the last assistant turn's output is used.
func (s *InfoGainScorer) ScoreTurns(t *trace.Trace) {
	if len(t.Turns) == 0 {
		return
	}

	ref := t.FinalAnswer
	if ref == "" {
		// fall back to last assistant output
		for i := len(t.Turns) - 1; i >= 0; i-- {
			if t.Turns[i].Role == trace.RoleAssistant && t.Turns[i].Output != "" {
				ref = t.Turns[i].Output
				break
			}
		}
	}
	if ref == "" {
		return
	}

	// Compute belief scores for each prefix of the trajectory.
	beliefs := computeBeliefs(s.belief, t.Turns, ref)

	// Assign scores to each turn.
	for i, turn := range t.Turns {
		ig := beliefs[i]
		if i > 0 {
			ig = beliefs[i] - beliefs[i-1]
		} else {
			ig = beliefs[0]
		}
		turn.Score = &trace.TurnScore{
			BeliefScore:      beliefs[i],
			InfoGain:         ig,
			CumulativeBelief: beliefs[i],
			IsWasteful:       ig < s.threshold,
		}
	}

	// Normalize InfoGain to get marginal gain (share of total positive gain).
	normalizeMarginalGains(t.Turns)
}

// computeBeliefs returns belief[i] = cosine_sim(context_0..i, reference).
func computeBeliefs(be *BeliefEngine, turns []*trace.Turn, reference string) []float64 {
	beliefs := make([]float64, len(turns))
	var contextBuf string
	for i, turn := range turns {
		// Accumulate context: use input + output for each turn.
		text := turnText(turn)
		if contextBuf == "" {
			contextBuf = text
		} else {
			contextBuf = contextBuf + " " + text
		}
		beliefs[i] = be.BeliefScore(contextBuf, reference)
	}
	return beliefs
}

// turnText returns the relevant text from a turn for belief computation.
func turnText(t *trace.Turn) string {
	parts := make([]string, 0, 2)
	if t.Input != "" {
		parts = append(parts, t.Input)
	}
	if t.Output != "" {
		parts = append(parts, t.Output)
	}
	if len(parts) == 0 {
		return t.Name
	}
	return joinStrings(parts, " ")
}

// joinStrings joins a slice of strings with a separator.
func joinStrings(ss []string, sep string) string {
	if len(ss) == 0 {
		return ""
	}
	result := ss[0]
	for _, s := range ss[1:] {
		result += sep + s
	}
	return result
}

// normalizeMarginalGains sets MarginalGain as each turn's share of total positive InfoGain.
func normalizeMarginalGains(turns []*trace.Turn) {
	var totalPositive float64
	for _, t := range turns {
		if t.Score != nil && t.Score.InfoGain > 0 {
			totalPositive += t.Score.InfoGain
		}
	}
	for _, t := range turns {
		if t.Score == nil {
			continue
		}
		if totalPositive > 0 && t.Score.InfoGain > 0 {
			t.Score.MarginalGain = t.Score.InfoGain / totalPositive
		} else {
			t.Score.MarginalGain = 0
		}
	}
}
