// Package ingestion handles parsing of agent trace files in various formats.
package ingestion

import (
	"encoding/json"
	"fmt"
	"io"
	"os"
	"strings"

	"github.com/timholm/turnscope/internal/trace"
)

// Parser is the interface for converting raw trace data into Trace objects.
type Parser interface {
	Parse(r io.Reader) ([]*trace.Trace, error)
}

// AutoParser detects the format and delegates to the appropriate parser.
type AutoParser struct{}

// NewAutoParser creates an AutoParser.
func NewAutoParser() *AutoParser {
	return &AutoParser{}
}

// ParseFile reads a file and parses it using the most appropriate parser.
func (a *AutoParser) ParseFile(path string) ([]*trace.Trace, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, fmt.Errorf("open %s: %w", path, err)
	}
	defer f.Close()

	data, err := io.ReadAll(f)
	if err != nil {
		return nil, fmt.Errorf("read %s: %w", path, err)
	}

	return a.ParseBytes(data)
}

// ParseBytes auto-detects and parses trace data from a byte slice.
func (a *AutoParser) ParseBytes(data []byte) ([]*trace.Trace, error) {
	// Try OTEL format first (has resourceSpans key).
	var raw map[string]json.RawMessage
	if err := json.Unmarshal(data, &raw); err == nil {
		if _, ok := raw["resourceSpans"]; ok {
			return NewOTelParser().Parse(strings.NewReader(string(data)))
		}
		// Try generic JSON array of turns.
		if _, ok := raw["turns"]; ok {
			return NewGenericParser().Parse(strings.NewReader(string(data)))
		}
		// Try LangChain format.
		if _, ok := raw["messages"]; ok {
			return NewLangChainParser().Parse(strings.NewReader(string(data)))
		}
	}

	// Try JSON Lines (multiple JSON objects, one per line).
	lines := strings.Split(strings.TrimSpace(string(data)), "\n")
	if len(lines) > 1 {
		var allTraces []*trace.Trace
		for _, line := range lines {
			line = strings.TrimSpace(line)
			if line == "" {
				continue
			}
			t, err := parseGenericLine(line)
			if err == nil && t != nil {
				allTraces = append(allTraces, t)
			}
		}
		if len(allTraces) > 0 {
			return allTraces, nil
		}
	}

	// Try single-line generic trace.
	t, err := parseGenericLine(string(data))
	if err != nil {
		return nil, fmt.Errorf("unrecognized trace format: %w", err)
	}
	return []*trace.Trace{t}, nil
}

// parseGenericLine attempts to parse a single JSON line as a trace.
func parseGenericLine(line string) (*trace.Trace, error) {
	var raw map[string]json.RawMessage
	if err := json.Unmarshal([]byte(line), &raw); err != nil {
		return nil, err
	}
	p := NewGenericParser()
	traces, err := p.Parse(strings.NewReader(line))
	if err != nil || len(traces) == 0 {
		return nil, fmt.Errorf("parse line: %w", err)
	}
	return traces[0], nil
}
