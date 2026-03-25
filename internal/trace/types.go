package trace

import "time"

// Role represents the role of a participant in a conversation turn.
type Role string

const (
	RoleUser      Role = "user"
	RoleAssistant Role = "assistant"
	RoleTool      Role = "tool"
	RoleSystem    Role = "system"
)

// Turn represents a single step in an agent trajectory.
type Turn struct {
	Index     int
	SpanID    string
	TraceID   string
	Name      string
	Role      Role
	Input     string
	Output    string
	Timestamp time.Time
	Duration  time.Duration
	TokensIn  int
	TokensOut int
	Model     string
	ToolName  string
	Metadata  map[string]string
	Score     *TurnScore
}

// TurnScore holds the IGPO scoring results for a single turn.
type TurnScore struct {
	// BeliefScore measures accumulated belief toward the final answer (0-1).
	BeliefScore float64
	// InfoGain is the marginal belief update from this turn: B(t) - B(t-1).
	InfoGain float64
	// MarginalGain is the normalized share of total information provided by this turn.
	MarginalGain float64
	// IsWasteful is true when InfoGain is below the configured threshold.
	IsWasteful bool
	// IsEarlyStop marks this turn as the optimal stopping point.
	IsEarlyStop bool
	// CumulativeBelief tracks running belief from turn 0 to t.
	CumulativeBelief float64
}

// Trace is a complete multi-turn agent trajectory.
type Trace struct {
	ID          string
	Name        string
	Source      string // "otel", "langchain", "dify", "generic"
	Turns       []*Turn
	FinalAnswer string
	Question    string
	Metadata    map[string]string
	CreatedAt   time.Time
	// Populated after scoring
	Summary *TraceSummary
}

// TraceSummary holds aggregate statistics for a scored trace.
type TraceSummary struct {
	TotalTurns       int
	WastefulTurns    int
	EffectiveTurns   int
	EarlyStopIndex   int     // -1 if no early stop found
	WastePercent     float64 // 0-100
	TotalInfoGain    float64
	MaxBeliefScore   float64
	EstimatedSavings float64 // fraction of turns that could be pruned
	TopTurns         []int   // indices of highest-value turns
}

// AnalysisResult is the full output of analyzing a set of traces.
type AnalysisResult struct {
	Traces      []*Trace
	GlobalStats GlobalStats
}

// GlobalStats aggregates metrics across all analyzed traces.
type GlobalStats struct {
	TraceCount         int
	AvgWastePercent    float64
	AvgEarlyStopIndex  float64
	AvgTurnsPerTrace   float64
	AvgInfoGainPerTurn float64
	TotalWastefulTurns int
	TotalTurns         int
}
