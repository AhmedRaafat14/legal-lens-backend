# 🧠 Going Off-Profile: How to Build a Python Agent Without YAML

YAML is great—until it isn’t.

If you’ve ever felt boxed in by declarative configs or wanted to wire up something more dynamic than a prompt + tools combo, this guide is for you. In our framework, you’re not stuck with YAML-only agent definitions. You can build an agent node entirely in Python, with full access to custom logic, conditionals, and external services.

This is your blueprint for building a **fully custom Python agent**, while still playing nice with the broader system.

---

## 🧭 When to Go Code-First

Here’s when skipping YAML makes sense:

* You need advanced control flow (e.g., multiple LLM calls, database access, retries).
* You want to debug or test your agent in isolation—like a regular Python class.
* You’re building a reusable module that might not always fit inside a static graph.

**TL;DR:** If it walks like an engineer task and smells like one, write it in Python.

---

## 🧱 Step-by-Step: Writing a Python Agent Node

### 1. Create Your Node Class

Let’s start by defining your custom node:

📄 `app/llm/nodes/summarizing_news_agent_node.py`

```python
from app.llm.nodes.base_node import BaseNode
from app.llm.graph.state import ConversationState
from app.llm.bedrock_client import BedrockClient

class SummarizingNewsAgentNode(BaseNode):
    is_async = True  # Required if you implement aprocess()

    def __init__(self, node_profile: str = "", shared_context: dict = None, **kwargs):
        self.node_profile = node_profile
        self.shared_context = shared_context or {}

    async def aprocess(self, state: ConversationState) -> dict:
        # Do something useful here, like summarize a news article
        ...

    def process(self, state: ConversationState) -> dict:
        raise NotImplementedError("This node only supports async execution.")
```

✅ Notes:

* You must inherit from `BaseNode`.
* Implement either `process()` or `aprocess()` (sync or async).
* Follow the constructor signature—it’s used by the graph loader.

---

### 2. Wire It Into the Graph

Even though the agent is written in code, it still plugs into your graph like any other node:

📄 `app/agents/multi_agent_graph.yaml`

```yaml
graphs:
  news_summary_graph:
    description: "Custom agent that summarizes news content."
    nodes:
      - name: summarizing_news_agent
        type: summarizing_news_agent
    edges:
      - source: summarizing_news_agent
        condition: always
```

🧠 Convention:

* `type:` maps to the class name in `snake_case`.
  * `SummarizingNewsAgentNode` → `summarizing_news_agent`

---

## ⚡️ (Optional) Need Prompts or Tools? Bring YAML Back

You can still use our **YAML profile loader** to bring in structured prompts or tool definitions—even if the rest of the logic lives in Python. It’s the best of both worlds.

### 1. Add a YAML Profile

📄 `app/agents/profiles/summarizing_news_agent.yaml`

```yaml
prompts:
  system: |
    You are a summarizing assistant. Take article content and return a one-paragraph summary.
  human: "{input}"

model:
  - model_id: anthropic.claude-3-sonnet-20240229-v1:0
    model_version: bedrock-2023-05-31
    temperature: 0.0
    max_tokens: 1024
    top_p: 0.9
    message_type: anthropic

tools:
  - name: url_fetch_tool
    module: app.tools.url_fetch_tool
    class: UrlFetchTool
```

### 2. Load the Profile in Code

```python
from app.agents.base_profile_loader import BaseProfileLoader

self.profile_loader = BaseProfileLoader("app/agents/profiles/summarizing_news_agent.yaml")
profile_data = self.profile_loader.load()

prompts = profile_data.get("prompts", {})
tools = profile_data.get("tools", [])
```

> Check any of the existing nodes how they do this for reference.

You now have access to:

* `prompts["system"]` and `prompts["human"]` → use in your prompt construction.
* `tools` → dynamically import and call tools using our existing logic.

This hybrid model is super handy for long prompts, tool reuse, or separating logic from config.

---

## ✅ Best Practices

Some real-world tips from working with custom nodes:

* Stick to `__init__(node_profile, shared_context, **kwargs)` for compatibility with loaders.
* Add logging using `get_logger(__name__)`—trust me, it’ll save you time later.
* Prefer async if you’re hitting LLMs or external APIs (and mark `is_async = True`!).

---

## 🧩 Wrap-Up: Why This Matters

Custom Python agents give you full control. You can:

* Extend logic far beyond what YAML was designed for
* Use conditionals, loops, retries—anything Python supports
* Still participate in a LangGraph flow, just like other agents

This approach is ideal for power users, research experiments, or production use cases where you want to break out of the box without breaking the system.
