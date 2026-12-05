"""৬ মাসের বানানো (synthetic) bKash/Nagad-ধরনের SMS তৈরি করে। আসল মেসেজ ব্যবহারের আগে
এই ডেটা দিয়ে পুরো সিস্টেম পরীক্ষা করা যায়, আর গোপনীয়তাও নিরাপদ থাকে।
ভেতরে ৬টা ইচ্ছাকৃত 'সন্দেহজনক' লেনদেন লুকানো আছে, মডেল সেগুলো ধরতে পারে কি না মাপার জন্য।"""
import csv, random, string
from datetime import datetime, timedelta
from pathlib import Path
import numpy as np

BN = "০১২৩৪৫৬৭৮৯"
def bn(s): return "".join(BN[int(c)] if c.isdigit() else c for c in str(s))

MERCHANTS = {
    "Food": ["Foodpanda", "Pathao Food", "KFC Dhanmondi", "Pizza Hut", "Star Kabab", "Karim Tea Stall",
             "Bhuna Ghor Restaurant", "Cafe Bistro", "Burger King", "Sultan's Dine"],
    "Groceries": ["Chaldal", "Shwapno Superstore", "Agora", "Meena Bazar", "Sultana Store", "Rahim Grocery", "Khulshi Bazar"],
    "Transport": ["Pathao Ride", "Uber BD", "Obhai", "Shohoz Bus Ticket", "Dhaka Metro Rail", "Parking Fee DNCC"],
    "Shopping": ["Daraz", "Aarong", "Ajkerdeal", "Rokomari", "Bata Shoes", "Yellow Clothing", "Star Tech Computers"],
    "Entertainment": ["Bioscope Cinema", "Star Cineplex", "Hoichoi", "Steam Games", "Gaming Zone Cafe"],
    "Health": ["Lazz Pharma", "Rahman Pharmacy", "Square Hospital", "Nobin Medicine Corner", "Popular Diagnostic", "Labaid Pharmacy"],
    "Education": ["10 Minute School", "Udemy Course", "BCS Coaching Center", "Ostad Academy", "Bookworm Library"],
}
MEDIAN = {"Food": 380, "Groceries": 1300, "Transport": 170, "Shopping": 2300, "Entertainment": 450, "Health": 750, "Education": 1600}
WEIGHT = {"Food": 30, "Groceries": 14, "Transport": 22, "Shopping": 8, "Entertainment": 6, "Health": 6, "Education": 4}
SUBS = [("Netflix", 800, "Entertainment", 5), ("Spotify", 299, "Entertainment", 9), ("FitZone Gym", 1500, "Health", 3)]
BILLS = [("DESCO Electricity", 1800, 0.15, 12), ("Titas Gas", 950, 0.1, 15), ("Link3 Internet", 1200, 0.0, 7)]
OPS = ["Grameenphone", "Robi", "Banglalink"]


def trx(): return "".join(random.choices(string.ascii_uppercase + string.digits, k=10))
def phone(): return "01" + random.choice("3456789") + "".join(random.choices(string.digits, k=8))
def variant(name):
    r = random.random()
    return name.upper() if r < .15 else (name + " BD" if r < .25 else (name + "*DHAKA" if r < .32 else name))


def generate(outdir="data", seed=7):
    random.seed(seed); np.random.seed(seed)
    out = Path(outdir); out.mkdir(exist_ok=True)
    start, end = datetime(2026, 6, 1), datetime(2026, 11, 30)
    tx = []                                    # (datetime, type, amount, fee, counterparty, category, merchant, is_anomaly)

    def add(d, typ, amt, fee, cp, cat, merchant="", anom=False):
        tx.append(dict(dt=d, type=typ, amount=round(float(amt), 2), fee=fee, cp=cp, cat=cat, merchant=merchant, anom=anom))

    def rand_time(day):
        w = np.array([1,1,1,1,1,1,2,4,6,6,6,8,9,6,5,5,6,7,8,8,7,5,3,2], dtype=float)
        h = int(np.random.choice(range(24), p=w / w.sum()))
        return day.replace(hour=h, minute=random.randint(0, 59))

    day = start
    while day <= end:
        for _ in range(np.random.poisson(1.6)):
            cat = random.choices(list(WEIGHT), weights=list(WEIGHT.values()))[0]
            m = random.choice(MERCHANTS[cat])
            amt = max(30, np.random.lognormal(np.log(MEDIAN[cat]), 0.45))
            add(rand_time(day), "payment", round(amt / 5) * 5, 0.0, variant(m), cat, m)
        if random.random() < 0.10: add(rand_time(day), "transfer", random.choice([200, 500, 1000, 2000, 3000]), 5.0, phone(), "Transfer")
        if random.random() < 0.06: add(rand_time(day), "cashout", random.choice([500, 1000, 2000, 3000]), 0, phone(), "Cash")
        if random.random() < 0.08: add(rand_time(day), "recharge", random.choice([100, 150, 200, 300, 500]), 0, f"{phone()} ({random.choice(OPS)})", "Mobile")
        if random.random() < 0.04: add(rand_time(day), "income", random.choice([500, 1000, 2500, 4000]), 0, phone(), "Income")
        if day.day == 1: add(day.replace(hour=10, minute=random.randint(0, 59)), "income", 55000, 0, phone(), "Income")
        for name, amt, cat, d in SUBS:
            if day.day == d: add(day.replace(hour=random.randint(8, 12), minute=random.randint(0, 59)), "payment", amt, 0.0, name, cat, name)
        for name, amt, var, d in BILLS:
            if day.day == d: add(day.replace(hour=random.randint(9, 20), minute=random.randint(0, 59)), "bill", round(amt * (1 + random.uniform(-var, var))), 0.0, name, "Bills", name)
        day += timedelta(days=1)

    # ---- লুকানো সন্দেহজনক লেনদেন (ground truth) ----
    add(datetime(2026, 8, 14, 3, 12), "payment", 28000, 0.0, "Daraz", "Shopping", "Daraz", True)
    add(datetime(2026, 10, 3, 2, 40), "payment", 45000, 0.0, "Star Tech Computers", "Shopping", "Star Tech Computers", True)
    add(datetime(2026, 7, 21, 23, 50), "cashout", 30000, 555, phone(), "Cash", "", True)
    add(datetime(2026, 11, 9, 23, 55), "cashout", 25000, 462, phone(), "Cash", "", True)
    for d, cp, a, cat in [(datetime(2026, 9, 12, 14, 5, 0), "Pathao Ride", 480, "Transport"), (datetime(2026, 11, 18, 20, 30, 0), "Foodpanda", 1250, "Food")]:
        add(d, "payment", a, 0.0, cp, cat, cp)
        add(d + timedelta(seconds=45), "payment", a, 0.0, cp, cat, cp, True)    # একই জিনিস ৪৫ সেকেন্ডে দুইবার কাটা

    tx.sort(key=lambda t: t["dt"])
    bal, sms_lines, truth = 150000.0, [], []
    for t in tx:
        d = t["dt"].strftime("%d/%m/%Y %H:%M"); tid = trx(); a = t["amount"]
        bal = bal + a if t["type"] == "income" else bal - a - t["fee"]
        A, B, F = f"{a:,.2f}", f"{bal:,.2f}", f"{t['fee']:,.2f}"; cp = t["cp"]
        bangla = t["type"] in ("payment", "bill") and random.random() < 0.2
        if bangla:
            verb = "পেমেন্ট করেছেন" if t["type"] == "payment" else "বিল পরিশোধ করেছেন"
            s = f"আপনি {cp}-এ ৳{bn(A)} {verb}। ব্যালেন্স ৳{bn(B)}। TrxID {tid} সময় {bn(d)}"
        elif t["type"] == "payment": s = f"Payment Tk {A} to {cp} successful. Fee Tk {F}. Balance Tk {B}. TrxID {tid} at {d}"
        elif t["type"] == "bill": s = f"Bill Payment Tk {A} to {cp} successful. Fee Tk {F}. Balance Tk {B}. TrxID {tid} at {d}"
        elif t["type"] == "transfer": s = f"Send Money Tk {A} to {cp} successful. Fee Tk {F}. Balance Tk {B}. TrxID {tid} at {d}"
        elif t["type"] == "cashout": s = f"Cash Out Tk {A} to {cp} successful. Fee Tk {F}. Balance Tk {B}. TrxID {tid} at {d}"
        elif t["type"] == "recharge": s = f"Mobile Recharge Tk {A} to {cp} successful. Fee Tk {F}. Balance Tk {B}. TrxID {tid} at {d}"
        else: s = f"You have received Tk {A} from {cp}. Fee Tk {F}. Balance Tk {B}. TrxID {tid} at {d}"
        sms_lines.append(s)
        truth.append([tid, t["cat"], t["merchant"], int(t["anom"])])

    (out / "sms.txt").write_text("\n".join(sms_lines), encoding="utf-8")
    with open(out / "truth.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["trxid", "category", "merchant", "is_anomaly"]); w.writerows(truth)
    return out / "sms.txt", out / "truth.csv"


if __name__ == "__main__":
    print(generate())
