"""
SummarizingNewsAgentNode: A LangChain-compatible node for generating summaries of news articles.

This module contains the SummarizingNewsAgentNode class, which is a concrete implementation of the BaseNode class that generates summaries of news articles.

The SummarizingNewsAgentNode class uses the Newspaper library to fetch and extract the content of news articles and then uses the LangChain SummarizerAgent to generate a summary of the content.

The node takes the following inputs:

- `url`: The URL of the news article to summarize.

The node returns the following output:

- `summary`: A string containing the summary of the news article.

The node is designed to be used as part of a LangGraph workflow, and can be used to generate summaries of news articles in response to user input.
"""

import re
from typing import Dict, Any
from newspaper import Article

from app.llm.nodes.base_node import BaseNode
from app.llm.graph.state import ConversationState
from app.llm.bedrock_client import BedrockClient
from app.core.logger import get_logger

logger = get_logger(__name__)


class SummarizingNewsAgentNode(BaseNode):

    is_async = True

    def __init__(self, node_profile: str = "", shared_context: dict = None, **kwargs):
        self.node_profile = node_profile
        self.shared_context = shared_context or {}

    def _extract_url(self, text: str) -> str:
        """
        Extract a URL from the input text using a regular expression.

        Args:
            text (str): The input text to extract the URL from.

        Returns:
            str: The extracted URL if found, otherwise an empty string.
        """
        match = re.search(r"https?://\S+", text)
        return match.group(0) if match else ""

    def _summarize_prompt(self, text: str) -> str:
        """
        Generate a prompt for summarizing an article based on the provided text.

        Args:
            text (str): The text of the article to summarize.

        Returns:
            str: The generated prompt for summarizing the article.
        """
        return f"""You are a helpful summary assistant. That provide structured summary for provided URL in markdown and pretty text output.
        
                Summarize the following article into a concise, informative paragraph:

                {text}
                """

    def _fetch_and_parse_article(self, url: str) -> str:
        """
        Fetch and parse an article from the provided URL.

        Args:
            url (str): The URL of the article to fetch and parse.

        Returns:
            str: The parsed article content as a string.
        """
        try:
            logger.info(f"Fetching and parsing article from URL: {url}")
            article = Article(url)
            article.download()
            article.parse()
            return article.text or "Failed to extract article content."
        except Exception as e:
            logger.warning(f"Failed to parse article: {str(e)}")
            return f"Failed to parse article: {str(e)}"

    async def aprocess(self, state: ConversationState) -> Dict[str, Any]:
        """
        Asynchronously process the input state and generate a summary of the article.

        Args:
            state (ConversationState): The input state containing user input and conversation history.

        Returns:
            Dict[str, Any]: The output state containing the generated summary and updated conversation history.
        """
        input_text = state.user_input.strip()
        logger.info(f"[SummarizingNewsAgentNode] Received input: {input_text}")

        url = self._extract_url(input_text)
        article_text = self._fetch_and_parse_article(url)
        prompt = self._summarize_prompt(article_text)
        metadata = {"source": url, "mode": "url"}

        try:
            client = BedrockClient(model_id="anthropic.claude-3-sonnet-20240229-v1:0")
            model = client.get_model()
            summary_obj = await model.ainvoke(prompt)
            summary = (
                summary_obj.content
                if hasattr(summary_obj, "content")
                else str(summary_obj)
            )
        except Exception as e:
            logger.error(f"[SummarizingNewsAgentNode] Error invoking LLM: {str(e)}")
            summary = f"Failed to summarize content: {str(e)}"

        logger.info("[SummarizingNewsAgentNode] Summary complete.")

        return {
            "messages": state.messages
            + [
                {
                    "content": summary,
                    "sender": self.node_profile,
                    "metadata": metadata,
                }
            ],
            "final_output": summary,
        }

    def process(self, state: ConversationState) -> Dict[str, Any]:
        """
        Synchronously process the input state and generate a summary of the article.

        Args:
            state (ConversationState): The input state containing user input and conversation history.

        Returns:
            Dict[str, Any]: The output state containing the generated summary and updated conversation history.
        """
        raise NotImplementedError("This node only supports async execution.")
