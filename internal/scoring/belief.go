// Package scoring implements the IGPO (Information-Gain Policy Optimization)
// framework for scoring agent trajectory turns by their marginal contribution
// to the final answer. See: https://arxiv.org/abs/2510.14967
package scoring

import (
	"math"
	"strings"
	"unicode"
)

// BeliefEngine computes belief scores representing the probability that
// the accumulated context at each turn is sufficient to derive the final answer.
// Belief is approximated via TF-IDF cosine similarity between the cumulative
// turn context and the reference answer text.
type BeliefEngine struct {
	// MinTokenLength excludes very short tokens from similarity computation.
	MinTokenLength int
	// StopWords are excluded from TF-IDF computation.
	StopWords map[string]bool
}

// NewBeliefEngine returns a BeliefEngine with sensible defaults.
func NewBeliefEngine() *BeliefEngine {
	return &BeliefEngine{
		MinTokenLength: 2,
		StopWords:      defaultStopWords(),
	}
}

// BeliefScore computes the cosine similarity between the TF-IDF vectors
// of context (accumulated turn text) and reference (the final answer / target).
// Returns a value in [0, 1].
func (e *BeliefEngine) BeliefScore(context, reference string) float64 {
	if reference == "" || context == "" {
		return 0.0
	}
	ctxTokens := e.tokenize(context)
	refTokens := e.tokenize(reference)
	if len(ctxTokens) == 0 || len(refTokens) == 0 {
		return 0.0
	}

	ctxTF := termFreq(ctxTokens)
	refTF := termFreq(refTokens)

	// Build unified vocabulary
	vocab := make(map[string]bool)
	for t := range ctxTF {
		vocab[t] = true
	}
	for t := range refTF {
		vocab[t] = true
	}

	// Compute cosine similarity directly from TF (no IDF since we have 2 docs)
	var dot, normA, normB float64
	for term := range vocab {
		a := ctxTF[term]
		b := refTF[term]
		dot += a * b
		normA += a * a
		normB += b * b
	}
	if normA == 0 || normB == 0 {
		return 0.0
	}
	return dot / (math.Sqrt(normA) * math.Sqrt(normB))
}

// tokenize splits text into lowercase tokens, removing stop words and short tokens.
func (e *BeliefEngine) tokenize(text string) []string {
	text = strings.ToLower(text)
	var tokens []string
	var buf strings.Builder
	for _, r := range text {
		if unicode.IsLetter(r) || unicode.IsDigit(r) {
			buf.WriteRune(r)
		} else {
			if buf.Len() >= e.MinTokenLength {
				tok := buf.String()
				if !e.StopWords[tok] {
					tokens = append(tokens, tok)
				}
			}
			buf.Reset()
		}
	}
	if buf.Len() >= e.MinTokenLength {
		tok := buf.String()
		if !e.StopWords[tok] {
			tokens = append(tokens, tok)
		}
	}
	return tokens
}

// termFreq returns a normalized term frequency map.
func termFreq(tokens []string) map[string]float64 {
	counts := make(map[string]int)
	for _, t := range tokens {
		counts[t]++
	}
	tf := make(map[string]float64, len(counts))
	n := float64(len(tokens))
	for t, c := range counts {
		tf[t] = float64(c) / n
	}
	return tf
}

// defaultStopWords returns a common English stop word set.
func defaultStopWords() map[string]bool {
	words := []string{
		"the", "is", "at", "which", "on", "a", "an", "and", "or", "but",
		"in", "of", "to", "for", "with", "as", "by", "from", "this", "that",
		"it", "its", "be", "was", "are", "were", "been", "have", "has", "had",
		"do", "does", "did", "will", "would", "could", "should", "may", "might",
		"can", "not", "no", "so", "if", "then", "than", "when", "where", "how",
		"what", "who", "why", "also", "into", "about", "up", "out", "over",
		"after", "before", "any", "all", "each", "more", "some", "such",
		"between", "both", "through", "during", "these", "those", "i", "you",
		"he", "she", "we", "they", "me", "him", "her", "us", "them",
	}
	m := make(map[string]bool, len(words))
	for _, w := range words {
		m[w] = true
	}
	return m
}
