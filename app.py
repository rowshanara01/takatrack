"""API: uvicorn app:app --reload  (আগে একবার `python takatrack.py demo` চালিয়ে মডেল বানাও)
POST /api/analyze  {"sms": ["Payment Tk 350.00 to Foodpanda ...", ...]}"""
import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from sms_parser import parse_all
from takatrack import analyze, MODEL_PATH

app = FastAPI(title="TakaTrack AI")
_model = None


class In(BaseModel):
    sms: list[str] = Field(min_length=10, max_length=20000)
    budgets: dict[str, float] | None = None


@app.post("/api/analyze")
def run(body: In):
    global _model
    if _model is None:
        try: _model = joblib.load(MODEL_PATH)
        except FileNotFoundError: raise HTTPException(503, "মডেল নেই। আগে: python takatrack.py demo")
    df = parse_all(body.sms)
    if len(df) < 10: raise HTTPException(422, "১০টির কম মেসেজ পার্স করা গেছে, ফরম্যাট দেখো")
    _, res, _ = analyze(df, _model, body.budgets)
    return res
