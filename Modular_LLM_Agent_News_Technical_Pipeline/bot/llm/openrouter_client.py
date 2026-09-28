import os, json
from openai import OpenAI

class OpenRouterClient:
    def __init__(self, api_key: str | None = None, base_url: str = "https://openrouter.ai/api/v1"):
        self.api_key = api_key or os.getenv("OPENROUTER_API_KEY")
        if not self.api_key:
            raise RuntimeError("OPENROUTER_API_KEY not set")
        self.client = OpenAI(base_url=base_url, api_key=self.api_key)

    def chat(self, messages: list[dict], model: str, tools: list | None = None,
             tool_choice: dict | None = None, temperature: float = 0):
        return self.client.chat.completions.create(
            model=model, messages=messages, tools=tools, tool_choice=tool_choice, temperature=temperature
        )

    @staticmethod
    def extract_tool_args(resp, function_name: str):
        """
        Returns dict of tool arguments from chat.completions tool call.
        """
        try:
            tc = resp.choices[0].message.tool_calls
        except Exception:
            tc = None
        if not tc:
            return None
        for t in tc:
            if getattr(t.function, "name", None) == function_name:
                try:
                    return json.loads(t.function.arguments)
                except Exception:
                    return None
        return None
