# Flowise Contract Analysis API - BFF Integration Guide

This guide documents how to integrate the Contract Analysis Flowise flow with the Legal Lens BFF (Backend for Frontend).

---

## API Endpoint

```
POST http://localhost:3002/api/v1/prediction/a1d7e9f1-3aa1-4b8e-a1b7-576b805821a0
```

### Headers

```
Authorization: Bearer FEYjCeo9ir5AiRleywRlp9lRJIUnrQd6SEDzGoLe_IQ
Content-Type: application/json
```

---

## Request Format

```json
{
  "question": "<contract_text_to_analyze>"
}
```

### Example Request

```json
{
  "question": "Employment Conditions 1-1 Position Title Both parties agree that Employee shall work for Employer and under their direction and supervision as (Software Engineer G7). Employee shall do the assigned work as per their capabilities, scientific and technical abilities and according to job requirements that not contravene the regulations of labor law specifically Article no. 58, 59, 60."
}
```

---

## Response Formats

### Success Response (HTTP 200)

When the flow successfully analyzes the contract:

```json
{
  "text": "",
  "question": "<original_contract_text>",
  "chatId": "abc123-def456-...",
  "chatMessageId": "msg-789...",
  "isStreamValid": false,
  "sessionId": "session-xyz...",
  "memoryType": "agentMemory",
  "json": {
    "document_summary": "This employment contract clause defines the position of Software Engineer G7 and outlines basic job responsibilities...",
    "clauses": [
      {
        "id": 1,
        "uuid": "clause-001",
        "text": "Employment Conditions 1-1 Position Title...",
        "title": "Position Title and Job Requirements",
        "analysis": "This clause establishes the employment relationship...",
        "risk_score": 3,
        "risk_percent": 0.3,
        "risk_level": "green",
        "risk_color": "#2ecc71",
        "keywords": ["position title", "supervision", "job requirements", "labor law"],
        "improvement": "To improve this clause, consider..."
      }
    ]
  }
}
```

### Retrieval Failure Response (HTTP 200)

When the flow exhausts retry attempts (max 3 loops) and cannot retrieve sufficient legal context:

```json
{
  "text": "{\"error\": true, \"error_code\": \"RETRIEVAL_FAILED\", \"error_message\": \"Unable to retrieve sufficient legal context after multiple attempts. The document store may not contain the referenced articles or the search query could not find relevant content.\", \"retry_suggested\": true, \"document_summary\": null, \"clauses\": []}",
  "question": "<original_contract_text>",
  "chatId": "abc123-def456-...",
  "chatMessageId": "msg-789...",
  "isStreamValid": false,
  "sessionId": "session-xyz..."
}
```

> **Note**: The `text` field contains a JSON string (not parsed). Parse it to detect the error.

### API Error Response (HTTP 4xx/5xx)

```json
{
  "error": "Error message from Flowise"
}
```

---

## Response Field Reference

### Success Response Fields

| Field | Type | Description |
|-------|------|-------------|
| `json.document_summary` | `string` | Overall legal assessment of the contract |
| `json.clauses` | `array` | Array of analyzed contract clauses |
| `json.clauses[].id` | `number` | Sequential clause ID (1, 2, 3...) |
| `json.clauses[].uuid` | `string` | Unique identifier (e.g., "clause-001") |
| `json.clauses[].text` | `string\|null` | Original clause text or null |
| `json.clauses[].title` | `string` | Clause title |
| `json.clauses[].analysis` | `string` | Detailed legal analysis |
| `json.clauses[].risk_score` | `number` | Risk score 1-10 (1=safe, 10=risky) |
| `json.clauses[].risk_percent` | `number` | Normalized risk 0.0-1.0 |
| `json.clauses[].risk_level` | `string` | "green", "orange", or "red" |
| `json.clauses[].risk_color` | `string` | Hex color code |
| `json.clauses[].keywords` | `string[]` | 2-4 relevant keywords |
| `json.clauses[].improvement` | `string` | Suggested improvements |

### Error Response Fields

| Field | Type | Description |
|-------|------|-------------|
| `error` | `boolean` | Always `true` for errors |
| `error_code` | `string` | Error code (e.g., "RETRIEVAL_FAILED") |
| `error_message` | `string` | Human-readable error message |
| `retry_suggested` | `boolean` | Whether BFF should retry |
| `document_summary` | `null` | Always null on error |
| `clauses` | `[]` | Always empty array on error |

---

## Error Handling Strategy

| Error Code | Cause | BFF Action |
|------------|-------|------------|
| `RETRIEVAL_FAILED` | Document store missing articles | Retry once, then return error to user |
| HTTP 500 | Flowise server error | Retry with exponential backoff |
| HTTP 503 | Service unavailable | Retry after delay |
| Timeout | Analysis took too long | Retry once with longer timeout |
| Network Error | Connection failed | Check connectivity, retry |

---

## Environment Variables

For production, configure these in the BFF:

```env
# Flowise API Configuration
FLOWISE_API_URL=http://localhost:3002/api/v1/prediction/a1d7e9f1-3aa1-4b8e-a1b7-576b805821a0
FLOWISE_API_KEY=FEYjCeo9ir5AiRleywRlp9lRJIUnrQd6SEDzGoLe_IQ
FLOWISE_TIMEOUT_MS=120000
FLOWISE_MAX_RETRIES=1
```

---

## Testing

### cURL Example

```bash
curl -X POST http://localhost:3002/api/v1/prediction/a1d7e9f1-3aa1-4b8e-a1b7-576b805821a0 \
  -H "Authorization: Bearer FEYjCeo9ir5AiRleywRlp9lRJIUnrQd6SEDzGoLe_IQ" \
  -H "Content-Type: application/json" \
  -d '{
    "question": "The employee agrees to work for a probation period of 90 days with a monthly salary of 5000 SAR."
  }'
```
