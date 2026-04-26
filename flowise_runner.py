import requests
import json
import re

API_URL = "http://localhost:3002/api/v1/prediction/a1d7e9f1-3aa1-4b8e-a1b7-576b805821a0"
headers = {"Authorization": "Bearer FEYjCeo9ir5AiRleywRlp9lRJIUnrQd6SEDzGoLe_IQ"}

def query(payload):
    response = requests.post(API_URL, headers=headers, json=payload)
    # print(response.content)
    return response.json()
    
output = query({
    "question": "Employment Conditions 1-1 Position Title Both parties agree that Employee shall work for Employer and under their direction and supervision as (Software Engineer G7). Employee shall do the assigned work as per their capabilities, scientific and technical abilities and according to job requirements that not contravene the regulations of labor law specifically Article no. 58,59, 60.",
})

# print(output)
# print("\n\n")

raw_text = output.get("text", "")

# Find the JSON object starting at the first "{" through the final "}"
match = re.search(r"\{.*\}\s*$", raw_text, flags=re.DOTALL)

extracted = {}
if match:
    json_str = match.group(0)
    try:
        result_json = json.loads(json_str)
        extracted = {
            "document_summary": result_json.get("document_summary", ""),
            "clauses": result_json.get("clauses", []),
        }
    except json.JSONDecodeError:
        # Leave extracted as {} if the embedded JSON is malformed
        pass

print(json.dumps(extracted, indent=2, ensure_ascii=False))