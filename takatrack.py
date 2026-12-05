"""
TakaTrack AI - ব্যক্তিগত খরচ বিশ্লেষক (সব কাজ তোমার কম্পিউটারেই হয়, কিছু আপলোড হয় না)

   python takatrack.py demo                              # বানানো ডেটায় পুরো সিস্টেম + মান যাচাই
   python takatrack.py train --labels labeled.csv        # নিজের মার্চেন্ট লেবেল দিয়ে ক্যাটাগরি মডেল ট্রেন
   python takatrack.py analyze --sms my_sms.txt          # নিজের SMS (প্রতি লাইনে একটা মেসেজ)

৫টা ML কাজ:
 1 Information extraction : SMS থেকে পরিমাণ/তারিখ/প্রাপক বের করা  (sms_parser.py)
 2 Text classification    : মার্চেন্টের নাম -> ক্যাটাগরি (char n-gram TF-IDF + Logistic Regression)
 3 Anomaly detection      : সন্দেহজনক লেনদেন (Isolation Forest)
 4 Pattern mining         : নিয়মিত কাটা সাবস্ক্রিপশন/বিল
 5 Forecasting            : পরের মাসের খরচ (৩টা পদ্ধতি backtest করে সেরাটা বাছাই)
"""
import argparse, json, math
from pathlib import Path
import numpy as np, pandas as pd, joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline

from sms_parser import parse_all

MODEL_PATH = "takatrack_model.joblib"
TYPE_CAT = {"income": "Income", "transfer": "Transfer", "cashout": "Cash", "recharge": "Mobile", "bill": "Bills"}
DEFAULT_BUDGET = {"Food": 12000, "Groceries": 9000, "Transport": 4500, "Shopping": 6000,
                  "Entertainment": 3000, "Health": 4000, "Education": 3000}


# ---------- ২) ক্যাটাগরি মডেল ----------
def make_cat_model():
    # char n-gram: "pharmacy", "Pharma", "PHARMACY BD" সবই কাছাকাছি, বানান-ভুল/নতুন রূপেও কাজ করে
    return make_pipeline(TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), lowercase=True, sublinear_tf=True),
                         LogisticRegression(C=20, max_iter=3000))


def categorize(df, model, min_conf=0.30):
    df = df.copy()
    df["category"] = df["type"].map(TYPE_CAT)
    pay = df["type"] == "payment"
    if pay.any():
        proba = model.predict_proba(df.loc[pay, "counterparty"])
        pred = model.classes_[proba.argmax(1)]
        conf = proba.max(1)
        df.loc[pay, "category"] = np.where(conf >= min_conf, pred, "Other")   # অনিশ্চিত হলে "Other", ভুল লেবেল নয়
        df.loc[pay, "confidence"] = conf
    return df


# ---------- ৩) অসঙ্গতি শনাক্ত ----------
def detect_anomalies(df, k=None):
    s = df[df["type"] != "income"].sort_values("datetime").copy()
    s["hour"] = s.datetime.dt.hour + s.datetime.dt.minute / 60
    med = s.groupby(["type", "category"])["amount"].transform("median")
    gap = s.groupby("counterparty")["datetime"].diff().dt.total_seconds().fillna(30 * 86400).clip(upper=30 * 86400)
    s["ratio"], s["gap_s"] = s.amount / med, gap
    X = np.c_[np.log1p(s.amount), np.log((s.amount + 1) / (med + 1)), np.sin(2 * np.pi * s.hour / 24),
              np.cos(2 * np.pi * s.hour / 24), (s.hour < 5).astype(float), np.log1p(gap)]
    iso = IsolationForest(n_estimators=300, random_state=0).fit(X)
    s["score"] = -iso.score_samples(X)
    k = k or max(5, math.ceil(0.02 * len(s)))
    s["flagged"] = False
    s.loc[s.nlargest(k, "score").index, "flagged"] = True

    def why(r):
        out = []
        if r.ratio >= 4: out.append(f"সাধারণের চেয়ে {r.ratio:.0f} গুণ বেশি")
        if r.hour < 5: out.append("মধ্যরাতে")
        if r.gap_s < 600: out.append("একই জায়গায় কয়েক মিনিটের মধ্যে আবার (দুইবার কাটা?)")
        return ", ".join(out) or "অস্বাভাবিক সংমিশ্রণ"
    s["reason"] = [why(r) if r.flagged else "" for r in s.itertuples()]
    return s


# ---------- ৪) নিয়মিত খরচ ----------
def find_recurring(df):
    s = df[df["type"].isin(["payment", "bill"])].copy()
    s["key"] = s.counterparty.str.lower().str.replace(r"[^a-z0-9 ]", "", regex=True).str.strip()
    out = []
    for key, g in s.groupby("key"):
        if len(g) < 3: continue
        g = g.sort_values("datetime")
        gaps = g.datetime.diff().dt.days.dropna()
        cv = g.amount.std() / g.amount.mean()
        if 24 <= gaps.median() <= 36 and gaps.std() < 6 and cv < 0.2:
            out.append({"name": g.counterparty.iloc[0], "monthly": round(float(g.amount.mean()), 0),
                        "times": int(len(g)), "yearly": round(float(g.amount.mean()) * 12, 0)})
    return sorted(out, key=lambda r: -r["monthly"])


# ---------- ৫) পূর্বাভাস ----------
def _last(h): return h[-1]
def _mean3(h): return float(np.mean(h[-3:]))
def _trend(h):
    if len(h) < 3: return float(np.mean(h))
    a, b = np.polyfit(np.arange(len(h)), h, 1)
    return max(0.0, float(a * len(h) + b))


METHODS = {"last month": _last, "avg last 3": _mean3, "linear trend": _trend}


def forecast(spend):
    piv = spend.pivot_table(index="month", columns="category", values="amount", aggfunc="sum", fill_value=0)
    n = len(piv)
    errs = {m: [] for m in METHODS}
    for cat in piv.columns:                         # rolling backtest: শেষ ২ মাস আগে থেকে অনুমান করে মেলাই
        h = piv[cat].values
        for t in (n - 2, n - 1):
            if t >= 3:
                for m, fn in METHODS.items(): errs[m].append(abs(fn(h[:t]) - h[t]))
    mae = {m: float(np.mean(e)) for m, e in errs.items() if e}
    best = min(mae, key=mae.get) if mae else "avg last 3"
    pred = {c: round(METHODS[best](piv[c].values), 0) for c in piv.columns}
    return piv, pred, best, mae


# ---------- মূল বিশ্লেষণ ----------
def analyze(df, model, budgets=None):
    df = categorize(df, model)
    df["month"] = df.datetime.dt.to_period("M")
    an = detect_anomalies(df)
    df = df.join(an[["score", "flagged", "reason"]])
    df["flagged"] = df["flagged"].fillna(False).astype(bool)
    rec = find_recurring(df)

    spend = df[(df.type != "income")]
    last_day = df.datetime.max()
    if last_day.day < (last_day + pd.offsets.MonthEnd(0)).day - 3:      # শেষ মাস অসম্পূর্ণ হলে বাদ
        spend = spend[spend.month != spend.month.max()]
    clean = spend[~spend.flagged]                     # সন্দেহজনকগুলো বাদ দিয়ে পূর্বাভাস (নইলে অনুমান বিগড়ে যায়)
    piv, pred, best, mae = forecast(clean)

    budgets = budgets or DEFAULT_BUDGET
    alerts = [(c, pred[c], b) for c, b in budgets.items() if c in pred and pred[c] > b]
    income = float(df[df.type == "income"].amount.sum()); out = float(df[df.type != "income"].amount.sum())
    months = max(1, df.month.nunique())
    out_clean = float(df[(df.type != "income") & (~df.flagged)].amount.sum())
    return df, {
        "transactions": int(len(df)), "months": int(months),
        "avg_income_per_month": round(income / months), "avg_spend_per_month": round(out / months), "avg_spend_excl_flagged": round(out_clean / months),
        "savings_rate_pct": round(100 * (income - out) / income, 1) if income else None,
        "spend_by_category": {k: round(float(v)) for k, v in spend.groupby("category").amount.sum().sort_values(ascending=False).items()},
        "anomalies": [{"date": r.datetime.strftime("%d %b %Y %H:%M"), "to": r.counterparty, "amount": r.amount, "reason": r.reason}
                      for r in df[df.flagged].sort_values("score", ascending=False).itertuples()],
        "recurring": rec, "forecast_next_month": pred, "forecast_total": round(sum(pred.values())),
        "forecast_method": best, "backtest_mae": {k: round(v) for k, v in mae.items()},
        "budget_alerts": [{"category": c, "forecast": f, "budget": b} for c, f, b in alerts],
    }, piv


def print_report(r):
    print("\n" + "=" * 64 + "\n  TAKATRACK AI - খরচের রিপোর্ট\n" + "=" * 64)
    print(f"লেনদেন: {r['transactions']}টি ({r['months']} মাস) | মাসিক গড় আয় ৳{r['avg_income_per_month']:,} | গড় খরচ ৳{r['avg_spend_per_month']:,}")
    print(f"সঞ্চয়ের হার: {r['savings_rate_pct']}%  (সন্দেহজনক বাদে গড় খরচ ৳{r['avg_spend_excl_flagged']:,})")
    print("\n[খরচের ভাগ]")
    for c, v in r["spend_by_category"].items(): print(f"  {c:14s} ৳{v:>9,}")
    print("\n[সন্দেহজনক লেনদেন] (মডেল সন্দেহ করেছে, তুমি যাচাই করো)")
    for a in r["anomalies"]: print(f"  {a['date']}  ৳{a['amount']:>9,.0f}  {a['to'][:22]:22s} -> {a['reason']}")
    print("\n[নিয়মিত কাটা খরচ]")
    for s in r["recurring"]: print(f"  {s['name']:20s} মাসে ৳{s['monthly']:,.0f}  (বছরে ৳{s['yearly']:,.0f})")
    print(f"\n[আগামী মাসের পূর্বাভাস] পদ্ধতি: {r['forecast_method']}  | মোট ≈ ৳{r['forecast_total']:,}")
    print("  backtest ভুল (কম = ভালো):", r["backtest_mae"])
    for a in r["budget_alerts"]: print(f"  ⚠ {a['category']}: পূর্বাভাস ৳{a['forecast']:,.0f} > বাজেট ৳{a['budget']:,}")


def make_png(df, piv, r, path="takatrack_report.png"):
    fig, ax = plt.subplots(2, 2, figsize=(14, 9))
    piv.plot(kind="bar", stacked=True, ax=ax[0, 0], colormap="tab20", width=.8); ax[0, 0].set_title("Monthly spend by category")
    ax[0, 0].set_xlabel(""); ax[0, 0].legend(fontsize=6, ncol=2); ax[0, 0].tick_params(axis="x", rotation=0)
    s = df[df.type != "income"]; f = s[s.flagged]
    ax[0, 1].scatter(s.datetime.dt.hour + s.datetime.dt.minute / 60, s.amount, s=10, alpha=.4, label="normal")
    ax[0, 1].scatter(f.datetime.dt.hour + f.datetime.dt.minute / 60, f.amount, s=70, c="red", label="flagged")
    ax[0, 1].set_yscale("log"); ax[0, 1].set_xlabel("hour of day"); ax[0, 1].set_ylabel("amount (Tk, log)")
    ax[0, 1].set_title("Anomaly detection"); ax[0, 1].legend()
    cats = list(r["forecast_next_month"]); last = [piv[c].iloc[-1] if c in piv else 0 for c in cats]; x = np.arange(len(cats))
    ax[1, 0].bar(x - .2, last, .4, label="last month"); ax[1, 0].bar(x + .2, [r["forecast_next_month"][c] for c in cats], .4, label="forecast")
    ax[1, 0].set_xticks(x); ax[1, 0].set_xticklabels(cats, rotation=35, fontsize=8); ax[1, 0].legend(); ax[1, 0].set_title("Forecast vs last month")
    ax[1, 1].bar(list(r["backtest_mae"]), list(r["backtest_mae"].values()), color="tab:green")
    ax[1, 1].set_title("Forecast backtest error (lower = better)")
    plt.tight_layout(); plt.savefig(path, dpi=110); print("\nচার্ট সেভ:", path)


# ---------- CLI ----------
def load_sms(path):
    return parse_all(Path(path).read_text(encoding="utf-8").splitlines())


def demo():
    from generate_data import generate
    sms_path, truth_path = generate("data")
    df = load_sms(sms_path)
    truth = pd.read_csv(truth_path).set_index("trxid")
    df = df.join(truth, on="trxid")
    pay = df[df.type == "payment"]
    print(f"পার্স হয়েছে: {len(df)}টি মেসেজ (বাংলা সহ)")

    # ---- ক্যাটাগরি মডেলের সৎ মূল্যায়ন ----
    seen = cross_val_score(make_cat_model(), pay.counterparty, pay["category"],
                           cv=StratifiedKFold(5, shuffle=True, random_state=0)).mean()
    unseen = cross_val_score(make_cat_model(), pay.counterparty, pay["category"], groups=pay["merchant"],
                             cv=GroupKFold(5)).mean()
    print(f"ক্যাটাগরি accuracy: পরিচিত দোকান {seen:.0%} | সম্পূর্ণ নতুন দোকান {unseen:.0%}")
    model = make_cat_model().fit(pay.counterparty, pay["category"])
    joblib.dump(model, MODEL_PATH)

    raw = df[["trxid", "datetime", "type", "amount", "fee", "balance", "counterparty"]]
    df2, res, piv = analyze(raw, model)
    print_report(res)

    # ---- অসঙ্গতি ধরার মান: আমরা জানি কোনগুলো লুকিয়েছিলাম ----
    # SMS-এ সেকেন্ড থাকে না, তাই "একই মিনিটে একই জিনিস দুইবার" জোড়ার দুটো আলাদা করা অসম্ভব।
    # তাই trxid নয়, (সময়, প্রাপক, পরিমাণ) মিলিয়ে ধরি: জোড়ার যেকোনো একটা flag হলেই duplicate ধরা পড়েছে।
    key = lambda d: d.datetime.astype(str) + "|" + d.counterparty + "|" + d.amount.astype(str)
    flagged = set(key(df2[df2.flagged])); truth_keys = set(key(df[df.is_anomaly == 1]))
    hit = len(flagged & truth_keys)
    print(f"\n[মান যাচাই] লুকানো {len(truth_keys)}টি সন্দেহজনকের মধ্যে {hit}টি ধরা পড়েছে "
          f"(flag করা {len(flagged)}টির precision = {hit/len(flagged):.0%}, recall = {hit/len(truth_keys):.0%})")
    make_png(df2, piv, res)
    Path("takatrack_report.json").write_text(json.dumps(res, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def main():
    p = argparse.ArgumentParser(); sub = p.add_subparsers(dest="cmd")
    sub.add_parser("demo")
    t = sub.add_parser("train"); t.add_argument("--labels", required=True, help="CSV: counterparty,category")
    a = sub.add_parser("analyze"); a.add_argument("--sms", required=True); a.add_argument("--budgets", help="JSON ফাইল")
    args = p.parse_args()
    if args.cmd == "train":
        d = pd.read_csv(args.labels); joblib.dump(make_cat_model().fit(d.counterparty, d.category), MODEL_PATH); print("মডেল সেভ:", MODEL_PATH)
    elif args.cmd == "analyze":
        model = joblib.load(MODEL_PATH)
        budgets = json.loads(Path(args.budgets).read_text()) if args.budgets else None
        df, res, piv = analyze(load_sms(args.sms), model, budgets); print_report(res); make_png(df, piv, res)
    else:
        demo()


if __name__ == "__main__":
    main()
