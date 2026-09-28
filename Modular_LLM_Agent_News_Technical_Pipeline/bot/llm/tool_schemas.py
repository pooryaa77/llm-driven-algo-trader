SUBMIT_SCORES_TOOL = [{
    "type": "function",
    "function": {
        "name": "submit_scores",
        "description": "Return a 0..1 score per URL for XAUUSD sentiment.",
        "parameters": {
            "type": "object",
            "properties": {
                "scores": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "url": {"type": "string", "format": "uri"},
                            "score": {"type": "number", "minimum": 0, "maximum": 1},
                            "label": {"type": "string", "enum": ["sell", "neutral", "buy", "irrelevant"]},
                            "reason": {"type": "string", "maxLength": 220}
                        },
                        "required": ["url", "score", "label", "reason"],
                        "additionalProperties": False
                    }
                }
            },
            "required": ["scores"],
            "additionalProperties": False
        }
    }
}]

SUBMIT_TRADE_PLAN_TOOL = [{
    "type": "function",
    "function": {
        "name": "submit_trade_plan",
        "description": "Return a concrete trade plan for XAUUSD with position, reliability_pct, entry, sl, and tp.",
        "parameters": {
            "type": "object",
            "properties": {
                "position": {"type":"string","enum":["long","short","neutral"]},
                "horizon":  {"type":"string"},
                "reliability_pct":{"type":"integer","minimum":0,"maximum":100},
                "entry":    {"type":"number"},
                "sl":       {"type":"number"},
                "tp": {"oneOf":[{"type":"number"},{"type":"array","minItems":1,"maxItems":3,"items":{"type":"number"}}]},
                "rationale":{"type":"string","maxLength":600}
            },
            "required":["position","horizon","reliability_pct","entry","sl","tp","rationale"]
        }
    }
}]
