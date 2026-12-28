"""The only file that talks to Groq."""
import os
from typing import TypeVar

from groq import Groq
from pydantic import BaseModel

DEFAULT_MODEL = "openai/gpt-oss-120b"
T = TypeVar("T", bound=BaseModel)


def strict_schema(model: type[BaseModel]) -> dict:
    """Pydantic schema -> the form Groq's strict mode needs: all fields required, no extras."""
    def fix(node):
        if isinstance(node, dict):
            # "title"/"default" are annotations here, except where they are field names inside "properties".
            node = {k: ({n: fix(p) for n, p in v.items()} if k == "properties" else fix(v))
                    for k, v in node.items() if k not in ("title", "default")}
            if node.get("type") == "object":
                node["required"] = list(node.get("properties", {}))
                node["additionalProperties"] = False
            return node
        return [fix(n) for n in node] if isinstance(node, list) else node
    return fix(model.model_json_schema())


class GroqLLM:
    def __init__(self, api_key: str, model: str | None = None, client: Groq | None = None):
        self.model = model or os.getenv("GROQ_MODEL") or DEFAULT_MODEL
        self.client = client or Groq(api_key=api_key, timeout=40, max_retries=2)
        self.options = {"temperature": 0, "max_completion_tokens": 3000}
        if "gpt-oss" in self.model:
            self.options["reasoning_effort"] = "low"

    def structured(self, messages: list[dict], shape: type[T]) -> T:
        response = self.client.chat.completions.create(
            model=self.model, messages=messages, **self.options,
            response_format={"type": "json_schema", "json_schema": {
                "name": shape.__name__, "strict": True, "schema": strict_schema(shape)}},
        )
        return shape.model_validate_json(response.choices[0].message.content or "")

    def with_tools(self, messages: list[dict], tools: list[dict]) -> dict:
        """One agent turn, returned as a plain message that can go back into the history."""
        reply = self.client.chat.completions.create(
            model=self.model, messages=messages, tools=tools, tool_choice="auto", **self.options,
        ).choices[0].message
        message = {"role": "assistant", "content": reply.content or ""}
        if reply.tool_calls:
            message["tool_calls"] = [
                {"id": c.id, "type": "function",
                 "function": {"name": c.function.name, "arguments": c.function.arguments}}
                for c in reply.tool_calls
            ]
        return message
