package ingestion

import (
	"encoding/json"
	"fmt"
	"io"
	"sort"
	"strconv"
	"time"

	"github.com/timholm/turnscope/internal/trace"
)

// OTelParser parses OpenTelemetry trace JSON exports.
// Supports both the standard OTLP JSON format and simplified span arrays.
type OTelParser struct{}

// NewOTelParser creates an OTelParser.
func NewOTelParser() *OTelParser {
	return &OTelParser{}
}

// otelExport is the top-level OTLP JSON structure.
type otelExport struct {
	ResourceSpans []otelResourceSpans `json:"resourceSpans"`
}

type otelResourceSpans struct {
	Resource   otelResource       `json:"resource"`
	ScopeSpans []otelScopeSpans   `json:"scopeSpans"`
}

type otelResource struct {
	Attributes []otelKeyValue `json:"attributes"`
}

type otelScopeSpans struct {
	Spans []otelSpan `json:"spans"`
}

type otelSpan struct {
	TraceID            string         `json:"traceId"`
	SpanID             string         `json:"spanId"`
	ParentSpanID       string         `json:"parentSpanId"`
	Name               string         `json:"name"`
	StartTimeUnixNano  string         `json:"startTimeUnixNano"`
	EndTimeUnixNano    string         `json:"endTimeUnixNano"`
	Attributes         []otelKeyValue `json:"attributes"`
	Status             otelStatus     `json:"status"`
}

type otelKeyValue struct {
	Key   string          `json:"key"`
	Value otelAnyValue    `json:"value"`
}

type otelAnyValue struct {
	StringValue *string `json:"stringValue,omitempty"`
	IntValue    *int64  `json:"intValue,omitempty"`
	BoolValue   *bool   `json:"boolValue,omitempty"`
}

type otelStatus struct {
	Code    string `json:"code"`
	Message string `json:"message"`
}

// Parse reads OTLP JSON and returns traces.
func (p *OTelParser) Parse(r io.Reader) ([]*trace.Trace, error) {
	data, err := io.ReadAll(r)
	if err != nil {
		return nil, fmt.Errorf("read otel data: %w", err)
	}

	var export otelExport
	if err := json.Unmarshal(data, &export); err != nil {
		return nil, fmt.Errorf("parse otel json: %w", err)
	}

	// Group spans by traceId to build one Trace per traceId.
	traceSpans := make(map[string][]otelSpan)
	for _, rs := range export.ResourceSpans {
		for _, ss := range rs.ScopeSpans {
			for _, span := range ss.Spans {
				traceSpans[span.TraceID] = append(traceSpans[span.TraceID], span)
			}
		}
	}

	var traces []*trace.Trace
	for traceID, spans := range traceSpans {
		t := buildTrace(traceID, spans)
		traces = append(traces, t)
	}
	return traces, nil
}

// buildTrace converts a list of OTel spans into a Trace.
func buildTrace(traceID string, spans []otelSpan) *trace.Trace {
	// Sort spans by start time for sequential ordering.
	sort.Slice(spans, func(i, j int) bool {
		si, _ := strconv.ParseInt(spans[i].StartTimeUnixNano, 10, 64)
		sj, _ := strconv.ParseInt(spans[j].StartTimeUnixNano, 10, 64)
		return si < sj
	})

	t := &trace.Trace{
		ID:       traceID,
		Source:   "otel",
		Metadata: make(map[string]string),
	}

	var turns []*trace.Turn
	for i, span := range spans {
		attrs := spanAttrs(span)
		input := firstNonEmpty(
			attrs["llm.input"],
			attrs["gen_ai.prompt"],
			attrs["input.value"],
			attrs["llm.prompts"],
		)
		output := firstNonEmpty(
			attrs["llm.output"],
			attrs["gen_ai.completion"],
			attrs["output.value"],
			attrs["llm.completions"],
		)

		// Skip spans that carry no LLM content.
		if input == "" && output == "" && span.Name == "" {
			continue
		}

		role := inferRole(span.Name, attrs)

		startNs, _ := strconv.ParseInt(span.StartTimeUnixNano, 10, 64)
		endNs, _ := strconv.ParseInt(span.EndTimeUnixNano, 10, 64)
		startTime := time.Unix(0, startNs)
		duration := time.Duration(endNs-startNs) * time.Nanosecond

		tokensIn := 0
		tokensOut := 0
		if v := attrs["llm.token_count.prompt"]; v != "" {
			tokensIn, _ = strconv.Atoi(v)
		}
		if v := attrs["llm.token_count.completion"]; v != "" {
			tokensOut, _ = strconv.Atoi(v)
		}

		turn := &trace.Turn{
			Index:     i,
			SpanID:    span.SpanID,
			TraceID:   traceID,
			Name:      span.Name,
			Role:      role,
			Input:     input,
			Output:    output,
			Timestamp: startTime,
			Duration:  duration,
			TokensIn:  tokensIn,
			TokensOut: tokensOut,
			Model:     attrs["llm.model_name"],
			Metadata:  attrs,
		}

		// Use the last assistant output as the final answer candidate.
		if role == trace.RoleAssistant && output != "" {
			t.FinalAnswer = output
		}
		turns = append(turns, turn)
	}

	// Re-index turns.
	for i, turn := range turns {
		turn.Index = i
	}
	t.Turns = turns

	if len(spans) > 0 {
		t.Name = spans[0].Name
	}
	return t
}

// spanAttrs converts a span's attribute list to a string map.
func spanAttrs(span otelSpan) map[string]string {
	m := make(map[string]string, len(span.Attributes))
	for _, kv := range span.Attributes {
		switch {
		case kv.Value.StringValue != nil:
			m[kv.Key] = *kv.Value.StringValue
		case kv.Value.IntValue != nil:
			m[kv.Key] = strconv.FormatInt(*kv.Value.IntValue, 10)
		case kv.Value.BoolValue != nil:
			if *kv.Value.BoolValue {
				m[kv.Key] = "true"
			} else {
				m[kv.Key] = "false"
			}
		}
	}
	return m
}

// inferRole guesses the turn role from span name and attributes.
func inferRole(name string, attrs map[string]string) trace.Role {
	lower := toLower(name)
	switch {
	case contains(lower, "tool") || contains(lower, "function") || attrs["tool.name"] != "":
		return trace.RoleTool
	case contains(lower, "user") || contains(lower, "human") || contains(lower, "query"):
		return trace.RoleUser
	case contains(lower, "system") || contains(lower, "prompt"):
		return trace.RoleSystem
	default:
		return trace.RoleAssistant
	}
}

func firstNonEmpty(ss ...string) string {
	for _, s := range ss {
		if s != "" {
			return s
		}
	}
	return ""
}

func toLower(s string) string {
	result := make([]byte, len(s))
	for i := 0; i < len(s); i++ {
		c := s[i]
		if c >= 'A' && c <= 'Z' {
			c += 32
		}
		result[i] = c
	}
	return string(result)
}

func contains(s, sub string) bool {
	return len(s) >= len(sub) && (s == sub || len(sub) == 0 ||
		findSubstring(s, sub))
}

func findSubstring(s, sub string) bool {
	if len(sub) > len(s) {
		return false
	}
	for i := 0; i <= len(s)-len(sub); i++ {
		if s[i:i+len(sub)] == sub {
			return true
		}
	}
	return false
}
