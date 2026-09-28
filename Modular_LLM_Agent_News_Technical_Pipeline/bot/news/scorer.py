import json, pandas as pd
from typing import List
from ..llm.openrouter_client import OpenRouterClient
from ..llm.prompts import NEWS_SYSTEM, NEWS_USER
from ..llm.tool_schemas import SUBMIT_SCORES_TOOL

class NewsScorer:
    def __init__(self, llm: OpenRouterClient, model: str):
        self.llm = llm
        self.model = model

    def score(self, compact_items: List[dict], batch_size: int = 25) -> List[dict]:
        all_scores=[]
        for i in range(0, len(compact_items), batch_size):
            batch = compact_items[i:i+batch_size]
            msgs = [
                {"role":"system","content":NEWS_SYSTEM},
                {"role":"user","content":NEWS_USER},
                {"role":"user","content":json.dumps(batch, ensure_ascii=False)}
            ]
            resp = self.llm.chat(messages=msgs, model=self.model, tools=SUBMIT_SCORES_TOOL,
                                 tool_choice={"type":"function","function":{"name":"submit_scores"}}, temperature=0)
            args = self.llm.extract_tool_args(resp, "submit_scores")
            if not args or "scores" not in args: continue
            all_scores.extend(args["scores"])
        return all_scores
