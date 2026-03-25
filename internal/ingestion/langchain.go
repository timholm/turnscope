package ingestion

import (
	"encoding/json"
	"fmt"
	"io"
	"time"

	"github.com/timholm/turnscope/internal/trace"
)

// LangChainParser parses LangChain message/chain log formats.
// Supports the common JSON format produced by LangChain callbacks.
type LangChainParser struct{}

// NewLangChainParser creates a LangChainParser.
func NewLangChainParser() *LangChainParser {
	return &LangChainParser{}
}

// lcTrace is the LangChain trace JSON structure.
type lcTrace struct {
	ID       string      `json:"id"`
	Name     string      `json:"name"`
	Question string      `json:"question,omitempty"`
	Answer   string      `json:"answer,omitempty"`
	Messages []lcMessage `json:"messages"`
}

type lcMessage struct {
	Role    string `json:"role"`
	Content string `json:"content"`
	Name    string `json:"name,omitempty"`
}

// Parse reads LangChain trace JSON and returns traces.
func (p *LangChainParser) Parse(r io.Reader) ([]*trace.Trace, error) {
	data, err := io.ReadAll(r)
	if err != nil {
		return nil, fmt.Errorf("read langchain data: %w", err)
	}

	// Try array of traces first.
	var many []lcTrace
	if err := json.Unmarshal(data, &many); err == nil {
		return convertLCTraces(many), nil
	}

	// Try single trace.
	var single lcTrace
	if err := json.Unmarshal(data, &single); err != nil {
		return nil, fmt.Errorf("parse langchain json: %w", err)
	}
	return convertLCTraces([]lcTrace{single}), nil
}

func convertLCTraces(lcs []lcTrace) []*trace.Trace {
	var traces []*trace.Trace
	for _, lc := range lcs {
		t := &trace.Trace{
			ID:          lc.ID,
			Name:        lc.Name,
			Source:      "langchain",
			Question:    lc.Question,
			FinalAnswer: lc.Answer,
			Metadata:    make(map[string]string),
			CreatedAt:   time.Now(),
		}

		var turns []*trace.Turn
		for i, msg := range lc.Messages {
			role := lcRole(msg.Role)
			turn := &trace.Turn{
				Index:  i,
				Name:   msg.Name,
				Role:   role,
				Output: msg.Content,
			}
			// For user messages, set as input.
			if role == trace.RoleUser {
				turn.Input = msg.Content
				turn.Output = ""
			}
			turns = append(turns, turn)
		}

		// If no explicit final answer, use the last assistant output.
		if t.FinalAnswer == "" {
			for i := len(turns) - 1; i >= 0; i-- {
				if turns[i].Role == trace.RoleAssistant && turns[i].Output != "" {
					t.FinalAnswer = turns[i].Output
					break
				}
			}
		}
		// If no question, use first user input.
		if t.Question == "" {
			for _, turn := range turns {
				if turn.Role == trace.RoleUser && turn.Input != "" {
					t.Question = turn.Input
					break
				}
			}
		}

		t.Turns = turns
		traces = append(traces, t)
	}
	return traces
}

func lcRole(s string) trace.Role {
	switch s {
	case "user", "human":
		return trace.RoleUser
	case "assistant", "ai":
		return trace.RoleAssistant
	case "tool", "function":
		return trace.RoleTool
	case "system":
		return trace.RoleSystem
	default:
		return trace.RoleAssistant
	}
}

// GenericParser parses a simple JSON trace format with a "turns" array.
type GenericParser struct{}

// NewGenericParser creates a GenericParser.
func NewGenericParser() *GenericParser {
	return &GenericParser{}
}

// genericTrace is a simple generic trace format.
type genericTrace struct {
	ID          string        `json:"id"`
	Name        string        `json:"name"`
	Question    string        `json:"question"`
	FinalAnswer string        `json:"final_answer"`
	Answer      string        `json:"answer"`
	Turns       []genericTurn `json:"turns"`
	Messages    []genericTurn `json:"messages"`
}

type genericTurn struct {
	Index   int    `json:"index"`
	Role    string `json:"role"`
	Input   string `json:"input"`
	Output  string `json:"output"`
	Content string `json:"content"`
	Name    string `json:"name"`
	Model   string `json:"model"`
}

// Parse reads generic JSON trace format.
func (p *GenericParser) Parse(r io.Reader) ([]*trace.Trace, error) {
	data, err := io.ReadAll(r)
	if err != nil {
		return nil, fmt.Errorf("read generic data: %w", err)
	}

	// Try array of traces first.
	var many []genericTrace
	if err := json.Unmarshal(data, &many); err == nil && len(many) > 0 {
		return convertGenericTraces(many), nil
	}

	// Try single trace.
	var single genericTrace
	if err := json.Unmarshal(data, &single); err != nil {
		return nil, fmt.Errorf("parse generic json: %w", err)
	}
	return convertGenericTraces([]genericTrace{single}), nil
}

func convertGenericTraces(gs []genericTrace) []*trace.Trace {
	var traces []*trace.Trace
	for _, g := range gs {
		t := &trace.Trace{
			ID:          g.ID,
			Name:        g.Name,
			Source:      "generic",
			Question:    g.Question,
			FinalAnswer: firstNonEmpty(g.FinalAnswer, g.Answer),
			Metadata:    make(map[string]string),
			CreatedAt:   time.Now(),
		}

		// Support both "turns" and "messages" keys.
		rawTurns := g.Turns
		if len(rawTurns) == 0 {
			rawTurns = g.Messages
		}

		turns := make([]*trace.Turn, 0, len(rawTurns))
		for i, gt := range rawTurns {
			content := firstNonEmpty(gt.Output, gt.Content)
			input := gt.Input
			if input == "" && gt.Role == "user" {
				input = content
				content = ""
			}
			turns = append(turns, &trace.Turn{
				Index:  i,
				Name:   gt.Name,
				Role:   lcRole(gt.Role),
				Input:  input,
				Output: content,
				Model:  gt.Model,
			})
		}

		if t.FinalAnswer == "" {
			for i := len(turns) - 1; i >= 0; i-- {
				if turns[i].Role == trace.RoleAssistant && turns[i].Output != "" {
					t.FinalAnswer = turns[i].Output
					break
				}
			}
		}

		t.Turns = turns
		traces = append(traces, t)
	}
	return traces
}
