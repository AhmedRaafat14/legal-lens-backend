# Contract Analysis Flowise AgentFlow

This directory contains the Flowise AgentFlow V2 JSON configuration for the Contract Analysis Agent.

## Flow Overview

The `contract_analysis_flow.json` implements a deterministic contract analysis workflow for Saudi Arabian labor law compliance.

### Flow Architecture

```
┌─────────┐    ┌──────────────────┐    ┌─────────────────────┐    ┌────────────────────────┐
│  Start  │───▶│ Generate Search  │───▶│ Retrieve Legal      │───▶│ Check Retrieval        │
│         │    │ Query (LLM)      │    │ Context (Retriever) │    │ Relevance (LLM)        │
└─────────┘    └──────────────────┘    └─────────────────────┘    └───────────┬────────────┘
                                                                               │
                                                    ┌──────────────────────────┴──────────────────────────┐
                                                    │                    Condition                        │
                                                    │            (Check Sufficiency)                      │
                                                    └──────────────────────────┬──────────────────────────┘
                                                                               │
                                    ┌──────────────────────────────────────────┼──────────────────────────┐
                                    │ SUFFICIENT                               │ INSUFFICIENT             │
                                    ▼                                          ▼                          │
                        ┌───────────────────────┐              ┌───────────────────────────┐              │
                        │ Contract Analyzer     │◀─────────────│ Re-retrieve Legal         │──────────────┘
                        │ (Final LLM)           │              │ Context (Retriever)       │
                        └───────────────────────┘              └───────────────────────────┘
```

### Nodes Description

| Node | Type | Purpose |
|------|------|---------|
| **Start** | Start | Entry point with flow state initialization |
| **Generate Search Query** | LLM | Analyzes contract text, detects language (AR/EN), generates search query |
| **Retrieve Legal Context** | Retriever | Fetches Saudi labor law articles from document store |
| **Check Retrieval Relevance** | LLM | Validates if retrieved context is sufficient for analysis |
| **Check Sufficiency** | Condition | Branches based on SUFFICIENT/INSUFFICIENT |
| **Re-retrieve Legal Context** | Retriever | Re-retrieves with refined query if initial context was insufficient |
| **Contract Analyzer** | LLM | Final analysis producing structured JSON output |

## Expected JSON Output

The flow produces a structured JSON response matching the original LangGraph agent:

```json
{
  "document_summary": "Overall legal impression of the contract",
  "clauses": [
    {
      "id": 1,
      "uuid": "clause-001",
      "text": null,
      "title": "Clause Title",
      "analysis": "Detailed explanation of any legal risk or issue",
      "risk_score": 7,
      "risk_percent": 0.7,
      "risk_level": "orange",
      "risk_color": "#f39c12",
      "keywords": ["termination", "notice period"],
      "improvement": "Clear advice on how to improve the clause"
    }
  ]
}
```

## Key Features

- **Deterministic**: Never makes up responses; all analysis based on retrieved legal context
- **Bilingual**: Supports Arabic and English contract text
- **Retrieval Validation**: Checks if retrieved context is sufficient before analysis
- **Re-retrieval Loop**: Automatically refines search and re-retrieves if context is insufficient
- **Structured Output**: Always returns valid JSON matching the expected schema

## Setup Instructions

### 1. Import the Flow

1. Open Flowise UI
2. Go to **Agentflows** → **Import**
3. Upload `contract_analysis_flow.json`

### 2. Configure Document Store

Replace `REPLACE_WITH_YOUR_DOCUMENT_STORE_ID:Saudi Labor Law` in both Retriever nodes with your actual document store ID containing Saudi labor law documents.

### 3. Configure Model

The flow uses AWS Bedrock with Claude 3 Sonnet. Update the `llmModelConfig` in each LLM node if using a different model or region.

### 4. Test the Flow

Send a contract text to the flow and verify the JSON output matches the expected schema.

## Flow State Variables

| Variable | Purpose |
|----------|---------|
| `contractText` | Original contract text input |
| `searchQuery` | Generated/refined search query |
| `legalContext` | Retrieved legal context from document store |
| `retrievalSufficient` | SUFFICIENT or INSUFFICIENT flag |
| `retryCount` | Number of retrieval retries |
| `language` | Detected language (arabic/english) |

## Risk Level Mapping

| Level | Score Range | Color |
|-------|-------------|-------|
| Green (Safe) | 1-3 | `#2ecc71` |
| Orange (Potentially Problematic) | 4-6 | `#f39c12` |
| Red (High Risk) | 7-10 | `#e74c3c` |
