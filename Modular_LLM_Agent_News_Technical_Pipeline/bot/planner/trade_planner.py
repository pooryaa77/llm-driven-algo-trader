import json, time
from ..llm.openrouter_client import OpenRouterClient
from ..llm.prompts import system_with_ind, USER_WITH_IND, CHECK_WITH_IND, system_no_ind, USER_NO_IND, CHECK_NO_IND
from ..llm.tool_schemas import SUBMIT_TRADE_PLAN_TOOL
from ..utils.price import snap, rr
from ..utils.time_utils import now_iso

class TradePlanner:
    def __init__(self, llm: OpenRouterClient, model: str, interval: str, tick_size: float,
                 send_indicators: bool = False, self_review: bool = True, n_candidates: int = 3):
        self.llm=llm; self.model=model; self.interval=interval; self.tick=tick_size
        self.send_indicators=send_indicators; self.self_review=self_review; self.n_candidates=n_candidates

    def _validate_and_fix(self, plan: dict, last_close: float, atr: float, levels: dict):
        plan["entry"]=snap(plan["entry"], self.tick); plan["sl"]=snap(plan["sl"], self.tick)
        plan["tp"]=[snap(t, self.tick) for t in (plan.get("tp") or [])]
        entry, sl = plan["entry"], plan["sl"]
        long_side = (plan["position"]=="long"); short_side=(plan["position"]=="short")
        # Ensure SL side
        if long_side and not (sl<entry): plan["sl"]=snap(entry-1.2*atr, self.tick)
        if short_side and not (sl>entry): plan["sl"]=snap(entry+1.2*atr, self.tick)
        entry, sl = plan["entry"], plan["sl"]
        dist=abs(entry-sl)
        if not (0.8*atr <= dist <= 1.8*atr):
            dist=min(max(dist,0.8*atr),1.8*atr)
            plan["sl"]=snap(entry - dist if long_side else entry + dist, self.tick)
        # TP1 R:R >= 1.5
        if plan["tp"]:
            tp1=plan["tp"][0]; risk=abs(entry-plan["sl"]); reward=abs(tp1-entry)
            if risk<=0 or (reward/risk)<1.5:
                plan["tp"][0]=snap(entry + (1.6*risk if long_side else -1.6*risk), self.tick)
            plan["tp"]=sorted(set(plan["tp"]), reverse=long_side)
        # Keep entry near last_close
        if abs(plan["entry"]-last_close) > 0.5*atr:
            plan["entry"]=snap(last_close, self.tick)
            long_side=(plan["position"]=="long")
            plan["sl"]=snap(plan["entry"] - (1.2*atr if long_side else -1.2*atr), self.tick)
            risk=abs(plan["entry"]-plan["sl"])
            if plan["tp"]:
                plan["tp"][0]=snap(plan["entry"] + (1.6*risk if long_side else -1.6*risk), self.tick)
        return plan

    def _approve(self, plan: dict, check_msg: str) -> bool:
        msgs=[{"role":"system","content":"You are a strict reviewer of trading plans."},
              {"role":"user","content":check_msg},
              {"role":"user","content":"PLAN:\n"+json.dumps(plan, ensure_ascii=False)}]
        resp=self.llm.chat(messages=msgs, model=self.model, tools=None, tool_choice=None, temperature=0)
        text=(resp.choices[0].message.content or "").upper()
        return "APPROVE" in (text or "")

    def _messages(self, news_compact: list[dict], chart_payload: dict):
        if self.send_indicators:
            sys=system_with_ind(self.interval, self.tick); user=USER_WITH_IND; check=CHECK_WITH_IND
        else:
            sys=system_no_ind(self.interval, self.tick); user=USER_NO_IND; check=CHECK_NO_IND
        msgs=[{"role":"system","content":sys},
              {"role":"user","content":user},
              {"role":"user","content":"NEWS:\n"+json.dumps(news_compact, ensure_ascii=False)},
              {"role":"user","content":"CHART:\n"+json.dumps(chart_payload, ensure_ascii=False)}]
        return msgs, check

    def _call_once(self, msgs):
        resp=self.llm.chat(messages=msgs, model=self.model, tools=SUBMIT_TRADE_PLAN_TOOL,
                           tool_choice={"type":"function","function":{"name":"submit_trade_plan"}}, temperature=0)
        args=self.llm.extract_tool_args(resp, "submit_trade_plan")
        if not args: raise RuntimeError("Model did not return submit_trade_plan tool call.")
        return args

    def make_plan(self, chart_json: dict, compact_news: list[dict]) -> dict:
        if self.send_indicators:
            chart_payload={"symbol":chart_json["symbol"],"base":chart_json["base"],"interval":chart_json["interval"],"asof":chart_json["asof"],
                           "last":chart_json["last"],"regime":chart_json["regime"],"levels":chart_json["levels"],
                           "candles":chart_json["candles"],"tick_size":chart_json["last"]["tick_size"]}
            check_msg=CHECK_WITH_IND
        else:
            chart_payload={"symbol":chart_json["symbol"],"base":chart_json["base"],"interval":chart_json["interval"],"asof":chart_json["asof"],
                           "last":{"close":chart_json["last"]["close"],"tick_size":chart_json["last"]["tick_size"]},
                           "candles":chart_json["candles"],"tick_size":chart_json["last"]["tick_size"]}
            check_msg=CHECK_NO_IND

        msgs, check = self._messages(compact_news, chart_payload)
        last_close=float(chart_json["last"]["close"]); atr=float(chart_json["last"]["atr14"]); levels=chart_json.get("levels",{})

        cands=[]
        for _ in range(self.n_candidates):
            raw=self._call_once(msgs)
            def _r2(x):
                try: return round(float(x),2)
                except: return x
            tps=[_r2(raw["tp"])] if isinstance(raw.get("tp"), (int,float,str)) else [_r2(t) for t in (raw.get("tp") or [])]
            plan={"position":raw.get("position","neutral"),"horizon":raw.get("horizon", self.interval),
                  "reliability_pct": int(raw.get("reliability_pct",40)),
                  "entry":_r2(raw.get("entry", last_close)),"sl":_r2(raw.get("sl", last_close-1.2*atr)),
                  "tp":tps[:3],"rationale": (raw.get("rationale") or "")[:600]}
            plan=self._validate_and_fix(plan, last_close, atr, levels)
            if self.self_review and not self._approve(plan, check):
                plan["position"]="neutral"; plan["reliability_pct"]=min(plan.get("reliability_pct",40),35)
                plan["rationale"]=(plan.get("rationale","")+" | Reviewer flagged; neutralized.").strip()
            cands.append(plan)

        # Pick best by simple score (rr vs anchor distance)
        def score(pl):
            entry, sl = float(pl["entry"]), float(pl["sl"])
            tp1 = float(pl["tp"][0]) if pl["tp"] else entry
            rr1 = rr(entry, sl, tp1)
            anchor_penalty = min(3.0, abs(entry - last_close) / max(1e-6, 0.5*atr))
            rr_bonus = min(2.0, rr1/2.0)
            rel = pl.get("reliability_pct",0)/100.0
            return rr_bonus + 0.5*rel - 0.3*anchor_penalty
        best=max(cands, key=score)
        best["entry"]=snap(best["entry"], self.tick); best["sl"]=snap(best["sl"], self.tick)
        best["tp"]=[snap(t, self.tick) for t in best["tp"]]
        best["generated_at"]=now_iso()
        best["symbol"]="XAUUSD"
        best["last_close"]=round(last_close,2)
        best["context"]={"trend":chart_json["regime"]["trend"],"rsi14":round(float(chart_json["last"]["rsi14"]),2),
                         "atr14":round(float(chart_json["last"]["atr14"]),2),"levels":chart_json.get("levels",{})}
        return best
