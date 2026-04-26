# OpenSearch Hybrid Search Setup Guide

This guide walks through setting up hybrid search (BM25 keyword + vector similarity) for the Legal Lens contract analysis flow, replacing the default pure vector search.

## Why Hybrid Search?

Pure vector search (cosine similarity) cannot match specific article numbers. When a contract references "Article 58, 59, 60", the embedding model encodes the semantic meaning but ignores the numbers -- returning unrelated articles instead.

Hybrid search combines:

- **BM25 keyword matching** -- finds chunks containing literal text like "Article 58"
- **Vector similarity** -- finds chunks semantically related to the query topic
- **Score normalization** -- merges and ranks both result sets

| Query | Vector Only | Hybrid (BM25 + Vector) |
|---|---|---|
| `"Article 58 59 60"` | Returns wrong articles (26, 31-39) | Returns Articles 58, 59, 60 |
| `"worker obligations duties"` | Returns relevant articles | Returns relevant articles |
| `"Article 58 worker obligations"` | Misses Article 58 | Returns Article 58 + related |

---

## Prerequisites

- OpenSearch 2.10+ (for normalization processor support)
- Existing `ksa_labor_law` index with documents already upserted
- AWS Bedrock access for Titan Embed v2 embeddings
- Flowise instance with Custom Tool support

---

## Step 1: Create the Search Pipeline in OpenSearch

Run this against your OpenSearch cluster via Dev Tools, curl, or Postman.

```bash
PUT /_search/pipeline/hybrid-search-pipeline
```

```json
{
  "description": "Hybrid search pipeline combining BM25 keyword + vector similarity",
  "phase_results_processors": [
    {
      "normalization-processor": {
        "normalization": {
          "technique": "min_max"
        },
        "combination": {
          "technique": "arithmetic_mean",
          "parameters": {
            "weights": [0.4, 0.6]
          }
        }
      }
    }
  ]
}
```

### Weight Tuning

| Config | Best For |
|---|---|
| `[0.6, 0.4]` (keyword-heavy) | Contracts referencing specific article numbers |
| `[0.4, 0.6]` (vector-heavy) | Semantic/conceptual queries |
| `[0.5, 0.5]` (balanced) | General purpose |

### Verify Pipeline

```bash
GET /_search/pipeline/hybrid-search-pipeline
```

---

## Step 2: Verify Your Index Field Names

Check what fields exist in your index:

```bash
GET /ksa_labor_law/_mapping
```

Identify these fields (defaults shown):

| Field | Default Name | Purpose |
|---|---|---|
| Text content | `text` | Used for BM25 keyword matching |
| Vector embedding | `embedding` | Used for knn similarity search |
| Metadata | `metadata` | Document metadata (source, page, etc.) |

> **Important**: Update the `TEXT_FIELD` and `VECTOR_FIELD` constants in Step 3 to match your actual field names.

---

## Step 3: Create a Custom Tool in Flowise

In Flowise UI: **Tools > Add New > Custom Tool**

### Tool Configuration

- **Name**: `hybrid_opensearch_search`
- **Description**: `Searches Saudi labor law documents using hybrid keyword + semantic search. Returns relevant legal articles combining exact keyword matching with semantic similarity.`

### Input Schema

```json
{
  "type": "object",
  "properties": {
    "query": {
      "type": "string",
      "description": "The search query text"
    }
  },
  "required": ["query"]
}
```

### JavaScript Function

```javascript
const fetch = require('node-fetch');

// ─── Configuration ───────────────────────────────────────────────
// Set these as Flowise environment variables, or hardcode for testing
const OPENSEARCH_URL = $vars.OPENSEARCH_URL;   // e.g. 'https://your-opensearch-endpoint:9200'
const OPENSEARCH_USER = $vars.OPENSEARCH_USER;  // e.g. 'admin'
const OPENSEARCH_PASS = $vars.OPENSEARCH_PASS;  // e.g. 'password'
const INDEX_NAME = 'ksa_labor_law';
const BEDROCK_REGION = 'eu-west-2';
const EMBED_MODEL = 'amazon.titan-embed-text-v2:0';

// IMPORTANT: Update these to match your index mapping (see Step 2)
const TEXT_FIELD = 'text';
const VECTOR_FIELD = 'embedding';

const TOP_K = 10;

// ─── Step 1: Generate embedding via AWS Bedrock ──────────────────
const { BedrockRuntimeClient, InvokeModelCommand } = require('@aws-sdk/client-bedrock-runtime');
const bedrockClient = new BedrockRuntimeClient({ region: BEDROCK_REGION });

const embedResponse = await bedrockClient.send(new InvokeModelCommand({
    modelId: EMBED_MODEL,
    contentType: 'application/json',
    accept: 'application/json',
    body: JSON.stringify({ inputText: $query })
}));

const embedResult = JSON.parse(new TextDecoder().decode(embedResponse.body));
const queryVector = embedResult.embedding;

// ─── Step 2: Run hybrid search (BM25 + knn) ─────────────────────
const searchBody = {
    size: TOP_K,
    query: {
        hybrid: {
            queries: [
                {
                    match: {
                        [TEXT_FIELD]: {
                            query: $query,
                            boost: 1.0
                        }
                    }
                },
                {
                    knn: {
                        [VECTOR_FIELD]: {
                            vector: queryVector,
                            k: TOP_K
                        }
                    }
                }
            ]
        }
    }
};

const authHeader = OPENSEARCH_USER
    ? 'Basic ' + Buffer.from(`${OPENSEARCH_USER}:${OPENSEARCH_PASS}`).toString('base64')
    : undefined;

const headers = { 'Content-Type': 'application/json' };
if (authHeader) headers['Authorization'] = authHeader;

const response = await fetch(
    `${OPENSEARCH_URL}/${INDEX_NAME}/_search?search_pipeline=hybrid-search-pipeline`,
    {
        method: 'POST',
        headers,
        body: JSON.stringify(searchBody)
    }
);

const result = await response.json();

if (result.error) {
    return JSON.stringify({ error: result.error }, null, 2);
}

// ─── Step 3: Format results ──────────────────────────────────────
const hits = result.hits?.hits || [];
const documents = hits.map(hit => ({
    pageContent: hit._source[TEXT_FIELD],
    metadata: hit._source.metadata || {},
    score: hit._score
}));

return JSON.stringify(documents, null, 2);
```

### Flowise Environment Variables

Add these to your Flowise `.env` file or environment configuration:

```env
OPENSEARCH_URL=https://your-opensearch-endpoint:9200
OPENSEARCH_USER=admin
OPENSEARCH_PASS=your-password
```

---

## Step 4: Update the Flow

Replace the **Retriever node** (`retrieverAgentflow_0`) with a **Tool node** that uses the hybrid search custom tool.

### Option A: Manual Update in Flowise UI

1. Open the `contract_analysis_flow.json` flow in Flowise
2. Delete the **Retrieve Legal Context** (Retriever) node
3. Add a **Tool** node in its place
4. Configure the Tool node:
   - **Tool**: Select `hybrid_opensearch_search`
   - **Input Arguments**: Map `query` to `{{ $flow.state.searchQuery }}`
   - **Update Flow State**: Set `legalContext` to `{{ output }}`
5. Reconnect edges:
   - `Generate Search Query` (LLM) -> `Tool` node
   - `Tool` node -> `Check Retrieval Relevance` (LLM)

### Option B: JSON Replacement

Replace the `retrieverAgentflow_0` node in the JSON with a `toolAgentflow_0` node:

```json
{
  "id": "toolAgentflow_0",
  "type": "agentFlow",
  "position": {
    "x": 507.236221609886,
    "y": 205.09092599882314
  },
  "data": {
    "id": "toolAgentflow_0",
    "label": "Hybrid Search Legal Context",
    "version": 1.1,
    "name": "toolAgentflow",
    "type": "Tool",
    "color": "#d4a373",
    "baseClasses": ["Tool"],
    "category": "Agent Flows",
    "description": "Hybrid keyword + vector search for Saudi labor law",
    "inputParams": [
      {
        "label": "Tool",
        "name": "toolAgentflowSelectedTool",
        "type": "asyncOptions",
        "loadMethod": "listTools",
        "loadConfig": true,
        "id": "toolAgentflow_0-input-toolAgentflowSelectedTool-asyncOptions",
        "display": true
      },
      {
        "label": "Tool Input Arguments",
        "name": "toolInputArgs",
        "type": "array",
        "acceptVariable": true,
        "refresh": true,
        "array": [
          {
            "label": "Input Argument Name",
            "name": "inputArgName",
            "type": "asyncOptions",
            "loadMethod": "listToolInputArgs",
            "refresh": true
          },
          {
            "label": "Input Argument Value",
            "name": "inputArgValue",
            "type": "string",
            "acceptVariable": true
          }
        ],
        "show": {
          "toolAgentflowSelectedTool": ".+"
        },
        "id": "toolAgentflow_0-input-toolInputArgs-array",
        "display": true
      },
      {
        "label": "Update Flow State",
        "name": "toolUpdateState",
        "description": "Update runtime state during the execution of the workflow",
        "type": "array",
        "optional": true,
        "acceptVariable": true,
        "array": [
          {
            "label": "Key",
            "name": "key",
            "type": "asyncOptions",
            "loadMethod": "listRuntimeStateKeys",
            "freeSolo": true
          },
          {
            "label": "Value",
            "name": "value",
            "type": "string",
            "acceptVariable": true,
            "acceptNodeOutputAsVariable": true
          }
        ],
        "id": "toolAgentflow_0-input-toolUpdateState-array",
        "display": true
      }
    ],
    "inputAnchors": [],
    "inputs": {
      "toolAgentflowSelectedTool": "customTool",
      "toolInputArgs": [
        {
          "inputArgName": "query",
          "inputArgValue": "<p><span class=\"variable\" data-type=\"mention\" data-id=\"$flow.state.searchQuery\" data-label=\"$flow.state.searchQuery\">{{ $flow.state.searchQuery }}</span></p>"
        }
      ],
      "toolUpdateState": [
        {
          "key": "legalContext",
          "value": "<p><span class=\"variable\" data-type=\"mention\" data-id=\"output\" data-label=\"output\">{{ output }}</span></p>"
        }
      ],
      "toolAgentflowSelectedToolConfig": {
        "selectedTool": "REPLACE_WITH_YOUR_CUSTOM_TOOL_ID",
        "returnDirect": "",
        "customToolName": "",
        "customToolDesc": "",
        "customToolSchema": "",
        "customToolFunc": "",
        "toolAgentflowSelectedTool": "customTool"
      }
    },
    "outputAnchors": [
      {
        "id": "toolAgentflow_0-output-toolAgentflow",
        "label": "Tool",
        "name": "toolAgentflow"
      }
    ],
    "outputs": {},
    "selected": false
  },
  "width": 300,
  "height": 68,
  "selected": false,
  "dragging": false
}
```

Also update the edges to reference `toolAgentflow_0` instead of `retrieverAgentflow_0`:

```json
{
  "source": "llmAgentflow_0",
  "sourceHandle": "llmAgentflow_0-output-llmAgentflow",
  "target": "toolAgentflow_0",
  "targetHandle": "toolAgentflow_0",
  "data": {
    "sourceColor": "#64B5F6",
    "targetColor": "#d4a373",
    "isHumanInput": false
  },
  "type": "agentFlow",
  "id": "llmAgentflow_0-llmAgentflow_0-output-llmAgentflow-toolAgentflow_0-toolAgentflow_0"
},
{
  "source": "toolAgentflow_0",
  "sourceHandle": "toolAgentflow_0-output-toolAgentflow",
  "target": "llmAgentflow_1",
  "targetHandle": "llmAgentflow_1",
  "data": {
    "sourceColor": "#d4a373",
    "targetColor": "#64B5F6",
    "isHumanInput": false
  },
  "type": "agentFlow",
  "id": "toolAgentflow_0-toolAgentflow_0-output-toolAgentflow-llmAgentflow_1-llmAgentflow_1"
}
```

> **Note**: Replace `REPLACE_WITH_YOUR_CUSTOM_TOOL_ID` with the actual ID of the custom tool after creating it in Flowise (visible in the tool's URL or API response).

---

## Step 5: Test the Setup

### Test the Pipeline Directly

```bash
POST /ksa_labor_law/_search?search_pipeline=hybrid-search-pipeline
```

```json
{
  "size": 5,
  "query": {
    "hybrid": {
      "queries": [
        {
          "match": {
            "text": "Article 58 worker shall follow employer instructions"
          }
        },
        {
          "knn": {
            "embedding": {
              "vector": [0.1, 0.2, 0.3],
              "k": 5
            }
          }
        }
      ]
    }
  }
}
```

> Replace the vector with an actual embedding from your model. This is just to verify the pipeline works.

### Test via the Flow

Send a contract clause that references specific article numbers:

```
Employment Conditions 1-1 Position Title Both parties agree that Employee shall work for
Employer and under their direction and supervision as (Software Engineer G7). Employee shall
do the assigned work as per their capabilities, scientific and technical abilities and
according to job requirements that not contravene the regulations of labor law specifically
Article no. 58, 59, 60.
```

Verify that the retrieved context now includes Articles 58, 59, and 60.

---

## Troubleshooting

### "hybrid query is not supported" Error

Your OpenSearch version is below 2.10. Upgrade OpenSearch or use the alternative approach below.

**Alternative without hybrid query**: Use a `script_score` query that combines BM25 and knn:

```json
{
  "query": {
    "script_score": {
      "query": {
        "match": { "text": "Article 58 worker obligations" }
      },
      "script": {
        "source": "_score * 0.4 + cosineSimilarity(params.query_vector, 'embedding') * 0.6 + 1.0",
        "params": {
          "query_vector": [0.1, 0.2, 0.3]
        }
      }
    }
  }
}
```

### Pipeline Returns Empty Results

- Verify the index has documents: `GET /ksa_labor_law/_count`
- Check field names match: `GET /ksa_labor_law/_mapping`
- Test BM25 alone: `GET /ksa_labor_law/_search` with a simple `match` query
- Test knn alone: `GET /ksa_labor_law/_search` with a simple `knn` query

### Custom Tool Fails in Flowise

- Check Flowise logs for JavaScript errors
- Verify `@aws-sdk/client-bedrock-runtime` is available in Flowise's Node.js environment
- Test the OpenSearch endpoint is reachable from the Flowise server
- Verify environment variables are set correctly

---

## Architecture After Setup

```
┌─────────┐    ┌──────────────────┐    ┌─────────────────────────┐    ┌────────────────────────┐
│  Start  │───>│ Generate Search  │───>│ Hybrid Search Tool      │───>│ Check Retrieval        │
│         │    │ Query (LLM)      │    │ (BM25 + Vector)         │    │ Relevance (LLM)        │
└─────────┘    └──────────────────┘    └─────────────────────────┘    └───────────┬────────────┘
                                                                                   │
                                                        ┌─────────────────────────┴─────────────────────────┐
                                                        │              Condition                             │
                                                        │         (Check Sufficiency)                        │
                                                        └─────────────────────────┬─────────────────────────┘
                                                                                   │
                                        ┌─────────────────────────────────────────┼─────────────────────────┐
                                        │ SUFFICIENT                              │ INSUFFICIENT            │
                                        v                                         v                         │
                            ┌───────────────────────┐              ┌──────────────────────────┐             │
                            │ Contract Analyzer     │              │ Loop Back to             │─────────────┘
                            │ (Final LLM)           │              │ Generate Search Query    │
                            └───────────────────────┘              └──────────────────────────┘
```

---

## References

- [OpenSearch Hybrid Search Documentation](https://docs.opensearch.org/latest/vector-search/ai-search/hybrid-search/index/)
- [Normalization Processor Documentation](https://docs.opensearch.org/latest/search-plugins/search-pipelines/normalization-processor/)
- [AWS Blog: Hybrid Search with Amazon OpenSearch Service](https://aws.amazon.com/blogs/big-data/hybrid-search-with-amazon-opensearch-service/)
- [OpenSearch Blog: Building Effective Hybrid Search](https://opensearch.org/blog/building-effective-hybrid-search-in-opensearch-techniques-and-best-practices/)
