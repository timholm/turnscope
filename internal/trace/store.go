package trace

import (
	"fmt"
	"sync"
	"time"
)

// Store is an in-memory store for traces.
type Store struct {
	mu     sync.RWMutex
	traces map[string]*Trace
}

// NewStore creates a new empty trace store.
func NewStore() *Store {
	return &Store{
		traces: make(map[string]*Trace),
	}
}

// Add inserts or replaces a trace in the store.
func (s *Store) Add(t *Trace) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if t.ID == "" {
		t.ID = generateID()
	}
	if t.CreatedAt.IsZero() {
		t.CreatedAt = time.Now()
	}
	s.traces[t.ID] = t
}

// Get retrieves a trace by ID.
func (s *Store) Get(id string) (*Trace, bool) {
	s.mu.RLock()
	defer s.mu.RUnlock()
	t, ok := s.traces[id]
	return t, ok
}

// List returns all stored traces.
func (s *Store) List() []*Trace {
	s.mu.RLock()
	defer s.mu.RUnlock()
	result := make([]*Trace, 0, len(s.traces))
	for _, t := range s.traces {
		result = append(result, t)
	}
	return result
}

// Delete removes a trace by ID.
func (s *Store) Delete(id string) bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	_, ok := s.traces[id]
	if ok {
		delete(s.traces, id)
	}
	return ok
}

// Len returns the number of traces stored.
func (s *Store) Len() int {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return len(s.traces)
}

// generateID creates a simple monotonic ID for traces.
var (
	idMu      sync.Mutex
	idCounter int64
)

func generateID() string {
	idMu.Lock()
	defer idMu.Unlock()
	idCounter++
	return fmt.Sprintf("trace-%d-%d", time.Now().UnixNano(), idCounter)
}
