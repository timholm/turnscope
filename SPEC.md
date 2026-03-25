# turnscope

**Language:** Go
**Source:** https://arxiv.org/abs/2510.14967
**Estimated lines:** 5200

## Problem

Companies deploying multi-turn LLM agents (RAG, search, tool-use) waste 30-60% of API spend on redundant or low-value intermediate steps, with no way to identify which turns actually contribute to correct answers.

## Solution

Turnscope is a Go CLI and daemon that ingests OpenTelemetry-compatible agent traces, scores each turn using information-gain metrics derived from the IGPO framework, and produces actionable reports identifying wasteful steps, optimal early-stopping points, and high-value trajectory patterns. It computes turn-level information gain by measuring marginal belief updates toward the final answer, then uses these scores to generate pruned trajectory datasets suitable for fine-tuning more efficient agents.

## Expected Files

["main.go","cmd/root.go","cmd/serve.go","cmd/analyze.go","cmd/export.go","internal/ingestion/otel.go","internal/ingestion/langchain.go","internal/ingestion/dify.go","internal/ingestion/parser.go","internal/trace/types.go","internal/trace/store.go","internal/scoring/infogain.go","internal/scoring/belief.go","internal/scoring/marginal.go","internal/scoring/aggregator.go","internal/pruning/optimizer.go","internal/pruning/earlystop.go","internal/pruning/redundancy.go","internal/llmclient/client.go","internal/llmclient/openai.go","internal/llmclient/anthropic.go","internal/export/jsonl.go","internal/export/finetune.go","internal/export/report.go","internal/server/api.go","internal/server/handlers.go","internal/server/middleware.go","internal/config/config.go","pkg/sdk/sdk.go","pkg/sdk/middleware.go","go.mod","go.sum","Dockerfile","Makefile"]

## Research Papers

This product is based on the following research papers. READ these to understand the technique you are implementing:

- 2510.14967


## Reference Implementations

Existing repos that informed this design. STUDY these for prior art and patterns to improve on:

- langchain-ai/langchain
- langgenius/dify
- open-webui/open-webui
- https://github.com/nomic-ai/gpt4all
- https://github.com/ggml-org/llama.cpp
- https://github.com/huggingface/transformers
- https://github.com/f/prompts.chat
- https://github.com/langgenius/dify
- https://github.com/langchain-ai/langchain
- https://github.com/open-webui/open-webui


## Market Analysis

Target buyers are platform engineering and ML ops teams at companies spending $10K+/month on LLM API calls for agentic workflows (e-commerce search, customer support, internal knowledge retrieval). Revenue model is open-core: the CLI analyzer is free and drives adoption, while the hosted daemon with continuous monitoring dashboards, alerting on trajectory regression, and automated fine-tune dataset generation is a SaaS at $500-2K/month per workspace. The moat is the information-gain scoring engine—a non-trivial implementation of IGPO's belief-update math adapted for production traces—combined with native integrations for LangChain, Dify, and OpenTelemetry that make it the path of least resistance for any team already running agents.
