"""AI triage of price reconciliation breaks.
The model sees raw evidence only (no rule-based label, no thresholds) and proposes its own
category, likely cause and priority. Its category is then compared with the rule-based status."""
import json
import random

import anthropic
import pandas as pd

MODEL = "claude-sonnet-5-5"
INPUT = "recon_classified.csv"
OUTPUT = "triage_results.csv"
BATCH = 15
N_MATCH_SAMPLE = 60

client = anthropic.Anthropic(default_headers={"Accept-Encoding": "identity"})

LABELS = ["Match", "Minor break", "Major break", "Date shift (likely)", "Missing in A", "Missing in B"]

SYSTEM = f"""You are a pricing data analyst triaging a daily price reconciliation between two sources.
Source A is Yahoo Finance close. Source B is FRED. Instruments: equity indices, VIX, US 10Y yield (percent), FX pairs.
For each row choose ONE category from: {LABELS}.
- Match: the two sources agree for practical purposes.
- Minor break: small difference, probably explainable by timing or rounding.
- Major break: large difference that needs investigation.
- Date shift (likely): source A's price equals source B's previous or next published price, so the dates look offset.
- Missing in A / Missing in B: one source has no price for that date.
Use your judgment on how large a difference is for each asset type. Note that FRED FX rates are noon New York rates and FRED yields are quoted to 2 decimals.
Also give a likely_cause (max 15 words), a priority (High, Medium or Low) and a next_action (max 12 words).
Return ONLY a JSON array with one object per input row, with keys: id, category, likely_cause, priority, next_action."""


def llm(user_text):
    r = client.messages.create(
        model=MODEL, max_tokens=4000, system=SYSTEM,
        messages=[{"role": "user", "content": user_text}],
    )
    return "".join(b.text for b in r.content if getattr(b, "type", None) == "text")


def build_rows(df):
    avail_a = df[df.price_a.notna()].groupby("date").instrument.nunique()
    avail_b = df[df.price_b.notna()].groupby("date").instrument.nunique()
    n_inst = df.instrument.nunique()
    rows = []
    for i, r in df.iterrows():
        def f(x):
            return None if pd.isna(x) else round(float(x), 4)
        rows.append({
            "id": int(i), "date": r["date"], "weekday": pd.Timestamp(r["date"]).day_name(),
            "instrument": r["instrument"], "price_a_yahoo": f(r["price_a"]), "price_b_fred": f(r["price_b"]),
            "diff_pct": f(r["diff_pct"]), "fred_previous_value": f(r["prev_b"]), "fred_next_value": f(r["next_b"]),
            "instruments_with_yahoo_price_that_day": int(avail_a.get(r["date"], 0)),
            "instruments_with_fred_price_that_day": int(avail_b.get(r["date"], 0)),
            "total_instruments": n_inst,
        })
    return rows


def parse(text, ids):
    start, end = text.find("["), text.rfind("]")
    data = json.loads(text[start:end + 1])
    out = {}
    for d in data:
        if int(d["id"]) in ids and d.get("category") in LABELS:
            out[int(d["id"])] = d
    return out


def triage_batch(rows):
    ids = {r["id"] for r in rows}
    prompt = "Rows:\n" + json.dumps(rows)
    got, last_error = {}, None
    for attempt in range(2):
        try:
            text = llm(prompt)
            got = parse(text, ids)
            if len(got) == len(ids):
                return got, None
            last_error = f"model returned {len(got)} valid rows of {len(ids)}. Start of reply: {text[:300]!r}"
        except Exception as e:
            last_error = f"{type(e).__name__}: {e}"
    return got, last_error


def main():
    df = pd.read_csv(INPUT)
    breaks = df[df.status != "Match"]
    matches = df[df.status == "Match"]
    sample = matches.sample(N_MATCH_SAMPLE, random_state=42)
    work = pd.concat([breaks, sample]).sort_index()
    rows = build_rows(df.loc[work.index])
    results = {}
    random.Random(1).shuffle(rows)  # mix breaks and matches so batches are not obviously all breaks
    for k in range(0, len(rows), BATCH):
        got, err = triage_batch(rows[k:k + BATCH])
        results.update(got)
        print(f"{min(k + BATCH, len(rows))}/{len(rows)} rows done ({len(results)} triaged)")
        if err:
            print("  PROBLEM:", err)
            if not results:
                print("The first batch failed completely, so stopping. Send me the PROBLEM line above.")
                return
    out = work.copy()
    out["rule_status"] = out["status"]
    out["ai_category"] = [results.get(i, {}).get("category") for i in out.index]
    out["ai_likely_cause"] = [results.get(i, {}).get("likely_cause") for i in out.index]
    out["ai_priority"] = [results.get(i, {}).get("priority") for i in out.index]
    out["ai_next_action"] = [results.get(i, {}).get("next_action") for i in out.index]
    out = out[["date", "instrument", "price_a", "price_b", "diff_pct", "rule_status",
               "ai_category", "ai_priority", "ai_likely_cause", "ai_next_action"]]
    out.to_csv(OUTPUT, index=False)
    report(out)


def report(out):
    done = out[out.ai_category.notna()]
    print(f"\nRows triaged: {len(done)} of {len(out)}")
    agree = (done.ai_category == done.rule_status).mean()
    print(f"Exact agreement with rule-based status: {100 * agree:.1f}%")
    both_break = ((done.ai_category != "Match") == (done.rule_status != "Match")).mean()
    print(f"Agreement on break vs no break: {100 * both_break:.1f}%")
    print("\nRows = rule-based status, columns = AI category")
    print(pd.crosstab(done.rule_status, done.ai_category).to_string())
    print(f"\nDetails saved to {OUTPUT}")


if __name__ == "__main__":
    main()
