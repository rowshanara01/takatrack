"""কাঁচা SMS টেক্সট -> গঠনযুক্ত ডেটা (NLP-র information extraction অংশ)।
ইংরেজি ও বাংলা দুই ধরনের মেসেজই পড়ে; বাংলা সংখ্যা (১২৩) ইংরেজিতে রূপান্তর করে।"""
import re
from datetime import datetime
import pandas as pd

_BN = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
_NUM = r"([\d,]+(?:\.\d+)?)"
_CUR = r"(?:\btk\b|\bbdt\b|৳)\.?\s*"


def _f(x): return float(x.replace(",", ""))


def parse_sms(sms: str):
    t = sms.translate(_BN).strip()
    low = t.lower()
    if "received" in low or "পেয়েছেন" in t: typ = "income"
    elif "cash out" in low or "ক্যাশ আউট" in t: typ = "cashout"
    elif "send money" in low or "সেন্ড মানি" in t: typ = "transfer"
    elif "recharge" in low or "রিচার্জ" in t: typ = "recharge"
    elif "bill" in low or "বিল" in t: typ = "bill"
    elif "payment" in low or "পেমেন্ট" in t: typ = "payment"
    else: return None

    m_amt = re.search(_CUR + _NUM, low)
    m_dt = re.search(r"(\d{2})/(\d{2})/(\d{4})\s+(\d{2}):(\d{2})", t)
    if not (m_amt and m_dt): return None
    d, mo, y, h, mi = map(int, m_dt.groups())

    cp = None
    for pat in (r"আপনি\s+(.+?)-এ", r"\bto\s+(.+?)\s+(?:successful|\()", r"\bfrom\s+(\S+)"):
        m = re.search(pat, t, re.I)
        if m: cp = m.group(1).strip(); break
    m_bal = re.search(r"(?:balance|ব্যালেন্স)\s*(?:tk|৳)?\s*" + _NUM, t, re.I)
    m_fee = re.search(r"fee\s*(?:tk|৳)?\s*" + _NUM, t, re.I)
    m_id = re.search(r"trxid\s*([A-Za-z0-9]+)", t, re.I)
    return {"trxid": m_id.group(1).upper() if m_id else None, "datetime": datetime(y, mo, d, h, mi), "type": typ,
            "amount": _f(m_amt.group(1)), "fee": _f(m_fee.group(1)) if m_fee else 0.0,
            "balance": _f(m_bal.group(1)) if m_bal else None, "counterparty": cp or "unknown"}


def parse_all(lines):
    rows = [r for r in (parse_sms(l) for l in lines if l.strip()) if r]
    if not rows:                      # একটাও মেসেজ পার্স না হলে ফাঁকা টেবিল (ক্র্যাশ নয়)
        return pd.DataFrame(columns=["trxid", "datetime", "type", "amount", "fee", "balance", "counterparty"])
    return pd.DataFrame(rows).sort_values("datetime").reset_index(drop=True)
