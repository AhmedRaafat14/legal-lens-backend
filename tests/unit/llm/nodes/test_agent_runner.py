"""
Unit tests for the AgentRunner class.

This module contains tests for the AgentRunner class, which is responsible
for running LangChain agents and extracting tool outputs.
"""

import pytest
from unittest.mock import MagicMock
from app.llm.nodes.agent_node import AgentRunner
from langchain_core.agents import AgentAction

pytest_plugins = ["pytest_asyncio"]


class TestAgentRunner:
    """Test suite for the AgentRunner class."""

    def setup_method(self):
        """Setup method to initialize the test environment."""
        self.mock_executor = MagicMock()
        self.runner = AgentRunner(agent_executor=self.mock_executor)

    def test_extract_text_output_string(self):
        """Test extracting text output from a string."""
        assert self.runner._extract_text_output("plain text") == "plain text"

    def test_extract_text_output_list(self):
        """Test extracting text output from a list of messages."""
        output = [
            {"type": "text", "text": "Hello "},
            {"type": "text", "text": "World!"},
            {"type": "other", "text": "Ignored"},
        ]
        assert self.runner._extract_text_output(output) == "Hello World!"

    def test_parse_json_observation_valid(self):
        """Test parsing a valid JSON observation."""
        observation = '{"key": "value"}'
        assert self.runner._parse_json_observation(observation) == {"key": "value"}

    def test_parse_json_observation_invalid_json(self):
        """Test parsing an invalid JSON observation."""
        observation = '{"key": "value"'
        assert self.runner._parse_json_observation(observation) == observation

    def test_parse_json_observation_non_string(self):
        """Test parsing a non-string observation."""
        observation = {"already": "parsed"}
        assert self.runner._parse_json_observation(observation) == observation

    def test_parse_json_observation_not_json_shape(self):
        """Test parsing a non-JSON observation."""
        observation = "Not JSON"
        assert self.runner._parse_json_observation(observation) == observation

    def test_extract_tool_outputs(self):
        """Test extracting tool outputs from intermediate steps."""
        action = AgentAction(tool="my_tool", tool_input={"arg": 1}, log="log")
        steps = [(action, '{"result": 42}')]
        outputs = self.runner._extract_tool_outputs(steps)
        assert outputs == {"my_tool": {"input": {"arg": 1}, "output": {"result": 42}}}

    def test_run_success(self):
        """Test running the agent successfully."""
        mock_response = {
            "output": [{"type": "text", "text": "Final answer"}],
            "intermediate_steps": [
                (
                    AgentAction(tool="tool_x", tool_input={"id": 7}, log="log"),
                    '{"val": 8}',
                )
            ],
        }
        self.mock_executor.invoke.return_value = mock_response

        output, tools = self.runner.run("Hi")
        assert output == "Final answer"
        assert tools["tool_x"]["output"] == {"val": 8}

    def test_run_with_tools_context(self):
        """Test running the agent with tools context."""
        context = {"tools": {"shared": "value"}}
        runner = AgentRunner(agent_executor=self.mock_executor, shared_context=context)

        mock_response = {"output": "text response", "intermediate_steps": []}
        self.mock_executor.invoke.return_value = mock_response

        output, tools = runner.run("Hi", chat_history=["prev"])
        self.mock_executor.invoke.assert_called_once()
        args, kwargs = self.mock_executor.invoke.call_args
        assert "tools_context" in args[0]
        assert output == "text response"
        assert tools == {}

    def test_run_exception_handling(self):
        """Test exception handling in run method."""
        self.mock_executor.invoke.side_effect = RuntimeError("boom")
        with pytest.raises(RuntimeError):
            self.runner.run("Oops")

    @pytest.mark.asyncio
    async def test_arun_success(self):
        """Test running the agent successfully with async method."""

        async def mock_ainvoke(agent_input, config):
            return {
                "output": [{"type": "text", "text": "Async result"}],
                "intermediate_steps": [
                    (
                        AgentAction(tool="t1", tool_input={"x": 1}, log="log"),
                        '{"x": 100}',
                    )
                ],
            }

        self.mock_executor.ainvoke = mock_ainvoke
        result, tools = await self.runner.arun("run this")
        assert result == "Async result"
        assert tools["t1"]["output"] == {"x": 100}

    @pytest.mark.asyncio
    async def test_arun_exception_handling(self):
        """Test exception handling in arun method."""

        async def broken_ainvoke(*args, **kwargs):
            raise ValueError("async error")

        self.mock_executor.ainvoke = broken_ainvoke
        with pytest.raises(ValueError):
            await self.runner.arun("fail")
