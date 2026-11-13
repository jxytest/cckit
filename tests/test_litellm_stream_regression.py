"""The upstream stream adapter must retain cckit's former stream fixes."""

import pytest
from litellm import ModelResponseStream
from litellm.llms.anthropic.experimental_pass_through.adapters.streaming_iterator import (
    AnthropicStreamWrapper,
)


@pytest.mark.asyncio
async def test_thinking_text_and_batched_tool_arguments_survive_stream():
    async def chunks():
        for delta in (
            {"reasoning_content": "think"},
            {"content": "answer"},
            {
                "tool_calls": [
                    {
                        "index": 0,
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "search", "arguments": '{"q":"x"}'},
                    }
                ]
            },
        ):
            yield ModelResponseStream(choices=[{"index": 0, "delta": delta}])
        yield ModelResponseStream(
            choices=[{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]
        )

    events = [event async for event in AnthropicStreamWrapper(chunks(), model="test")]
    blocks = {
        event["index"]: event["content_block"]["type"]
        for event in events
        if event["type"] == "content_block_start"
    }
    deltas = [event for event in events if event["type"] == "content_block_delta"]
    assert any(
        e["delta"].get("thinking") == "think" and blocks[e["index"]] == "thinking" for e in deltas
    )
    assert any(e["delta"].get("text") == "answer" and blocks[e["index"]] == "text" for e in deltas)
    assert any(
        e["delta"].get("partial_json") == '{"q":"x"}' and blocks[e["index"]] == "tool_use"
        for e in deltas
    )
