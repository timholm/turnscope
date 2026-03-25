// Package pruning implements trajectory pruning algorithms for the IGPO framework.
// Pruning removes wasteful turns from agent trajectories to produce leaner
// fine-tuning datasets and identify cost-saving opportunities.
package pruning

import (
	"github.com/timholm/turnscope/internal/trace"
)

// Config holds parameters for the trajectory optimizer.
type Config struct {
	// WastefulThreshold: turns with InfoGain below this are candidates for removal.
	WastefulThreshold float64
	// MinTurns: minimum turns to keep even if all are wasteful.
	MinTurns int
	// KeepUserTurns: always keep user-role turns.
	KeepUserTurns bool
	// KeepSystemTurns: always keep system-role turns.
	KeepSystemTurns bool
	// MaxRedundancySimilarity: turns with cosine similarity above this to an earlier
	// turn are considered redundant.
	MaxRedundancySimilarity float64
}

// DefaultConfig returns a Config with sensible defaults.
func DefaultConfig() Config {
	return Config{
		WastefulThreshold:       0.02,
		MinTurns:                1,
		KeepUserTurns:           true,
		KeepSystemTurns:         true,
		MaxRedundancySimilarity: 0.92,
	}
}

// Optimizer prunes agent trajectories by removing wasteful turns.
type Optimizer struct {
	cfg Config
}

// NewOptimizer creates an Optimizer with the given config.
func NewOptimizer(cfg Config) *Optimizer {
	return &Optimizer{cfg: cfg}
}

// PruneResult holds the result of pruning a trace.
type PruneResult struct {
	Original  *trace.Trace
	Pruned    *trace.Trace
	RemovedAt []int   // original indices of removed turns
	Savings   float64 // fraction of turns removed
}

// Prune returns a new trace with wasteful turns removed.
// The original trace is not modified.
func (o *Optimizer) Prune(t *trace.Trace) *PruneResult {
	if len(t.Turns) == 0 {
		return &PruneResult{Original: t, Pruned: copyTrace(t)}
	}

	kept := make([]*trace.Turn, 0, len(t.Turns))
	removed := make([]int, 0)

	for i, turn := range t.Turns {
		if o.shouldKeep(turn) {
			kept = append(kept, turn)
		} else {
			removed = append(removed, i)
		}
	}

	// Enforce minimum turns.
	if len(kept) < o.cfg.MinTurns && len(t.Turns) >= o.cfg.MinTurns {
		// Add back highest-gain removed turns.
		kept = enforceMinTurns(t.Turns, kept, removed, o.cfg.MinTurns)
		// Recompute removed.
		keptIdx := make(map[int]bool)
		for _, k := range kept {
			keptIdx[k.Index] = true
		}
		removed = removed[:0]
		for i, turn := range t.Turns {
			if !keptIdx[turn.Index] {
				removed = append(removed, i)
			}
		}
	}

	// Re-index kept turns.
	prunedTurns := make([]*trace.Turn, len(kept))
	for i, turn := range kept {
		cp := *turn
		cp.Index = i
		prunedTurns[i] = &cp
	}

	pruned := copyTrace(t)
	pruned.Turns = prunedTurns

	savings := 0.0
	if len(t.Turns) > 0 {
		savings = float64(len(removed)) / float64(len(t.Turns))
	}

	return &PruneResult{
		Original:  t,
		Pruned:    pruned,
		RemovedAt: removed,
		Savings:   savings,
	}
}

// shouldKeep returns true if the turn should be retained after pruning.
func (o *Optimizer) shouldKeep(turn *trace.Turn) bool {
	if o.cfg.KeepUserTurns && turn.Role == trace.RoleUser {
		return true
	}
	if o.cfg.KeepSystemTurns && turn.Role == trace.RoleSystem {
		return true
	}
	if turn.Score == nil {
		return true // unscored turns are kept by default
	}
	return !turn.Score.IsWasteful
}

// enforceMinTurns ensures at least minTurns are kept by adding back the highest-gain turns.
func enforceMinTurns(all, kept []*trace.Turn, removedIdx []int, minTurns int) []*trace.Turn {
	if len(kept) >= minTurns {
		return kept
	}
	// Sort removed by info gain descending.
	type ig struct {
		idx  int
		gain float64
	}
	igs := make([]ig, 0, len(removedIdx))
	for _, i := range removedIdx {
		g := 0.0
		if all[i].Score != nil {
			g = all[i].Score.InfoGain
		}
		igs = append(igs, ig{i, g})
	}
	// Simple insertion sort for small slices.
	for i := 1; i < len(igs); i++ {
		for j := i; j > 0 && igs[j].gain > igs[j-1].gain; j-- {
			igs[j], igs[j-1] = igs[j-1], igs[j]
		}
	}
	for _, item := range igs {
		if len(kept) >= minTurns {
			break
		}
		kept = append(kept, all[item.idx])
	}
	// Re-sort kept by original index.
	for i := 1; i < len(kept); i++ {
		for j := i; j > 0 && kept[j].Index < kept[j-1].Index; j-- {
			kept[j], kept[j-1] = kept[j-1], kept[j]
		}
	}
	return kept
}

// copyTrace creates a shallow copy of a trace (turns not copied).
func copyTrace(t *trace.Trace) *trace.Trace {
	cp := *t
	cp.Metadata = make(map[string]string, len(t.Metadata))
	for k, v := range t.Metadata {
		cp.Metadata[k] = v
	}
	return &cp
}
