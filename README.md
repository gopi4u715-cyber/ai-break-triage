# AI Triage of Price Reconciliation Breaks

An LLM triages the breaks from my [price reconciliation control](https://github.com/gopi4u715-cyber/price-reconciliation-control): it reads the raw evidence for each row, picks a category, gives a likely cause, a priority and a next action. I then compared its calls with my rule-based classification to see where they agree, where they don't, and why.

## Why I built it

A reconciliation produces hundreds of breaks and most are noise. Analysts need to know which few matter and what to check first. An LLM can write a plain-English explanation for each break, but I wanted to measure whether its judgment can be trusted before relying on it.

## Method

1. Took 457 rows from the reconciliation output: all 397 breaks plus a random sample of 60 clean matches (to see whether the AI invents problems).
2. For each row, sent the model the raw evidence only: date, weekday, instrument, both prices, percentage difference, FRED's previous and next published values, and how many instruments had a price that day. **No rule-based label and no tolerance thresholds were sent.**
3. The prompt defines the six categories in words and gives two context hints (FRED FX rates are noon New York rates; FRED yields are quoted to 2 decimals). Model: `claude-sonnet-5-5`, 15 rows per call.
4. The model returns a category, a likely cause (max 15 words), a priority (High / Medium / Low) and a next action. Replies are parsed as JSON and checked against the allowed categories.
5. Compared the AI category with the rule-based status.

## Results

Exact agreement with the rule-based status: **42.0%** (192 of 457). The AI flagged all 397 rule-based breaks as some kind of break, but also flagged 19 of the 60 clean matches.

Rows = rule-based status, columns = AI category:

| Rule-based status | Date shift | Major break | Match | Minor break | Missing in A | Missing in B |
|---|---|---|---|---|---|---|
| Date shift (40) | 18 | 22 | 0 | 0 | 0 | 0 |
| Major break (5) | 0 | 5 | 0 | 0 | 0 | 0 |
| Match (60 sampled) | 3 | 0 | 41 | 16 | 0 | 0 |
| Minor break (270) | 103 | 121 | 0 | 46 | 0 | 0 |
| Missing in A (21) | 0 | 0 | 0 | 0 | 21 | 0 |
| Missing in B (61) | 0 | 0 | 0 | 0 | 0 | 61 |

Priority assigned by the AI:

| Rule-based status | High | Medium | Low |
|---|---|---|---|
| Major break | 5 | 0 | 0 |
| Date shift | 23 | 17 | 0 |
| Minor break | 45 | 179 | 46 |
| Match (sampled) | 0 | 2 | 58 |
| Missing in A | 0 | 9 | 12 |
| Missing in B | 0 | 0 | 61 |

## What I found

- **Strong on the clear cases.** All 5 major breaks were called Major with High priority. All 82 missing-price rows were identified correctly. 58 of 60 clean matches got Low priority.
- **The disagreement is mostly about thresholds.** The AI was not told my tolerances, so it applied its own sense of "large". Of my 270 minor breaks (mostly FX gaps of 0.5% to 1%), it called 121 Major and 103 Date shift. Neither view is ground truth; they are different policies.
- **Some AI calls look wrong.** On 22 of my 40 date-shift rows the AI said Yahoo "matches neither neighbouring FRED value", yet in the two rows I checked by hand Yahoo was within about 0.1% to 0.2% of the previous FRED value. Separately, on the 103 minor breaks the AI called date shifts, Yahoo's price was closer to a neighbouring FRED value than to the same-day one (checked ad hoc by joining to `recon_classified.csv`; not part of the scripts). That is weak evidence: FX moves enough day to day that this can happen by chance.
- **Takeaway.** The AI is useful for explaining and prioritising breaks, but it should not replace explicit tolerances. A sensible design is: rules decide the category, the AI adds a plain-English cause and a priority.

## Limitations

- There is no ground truth. I compared the AI with my own rules, which are themselves heuristics, so "agreement" does not mean "correct".
- One run only. LLM output varies between runs, so exact numbers will differ slightly if you rerun it.
- The 60 matches are a random sample (seed 42) and the 397 breaks are all of them, so the break vs no-break agreement figure is inflated by the mix. I report the false-flag rate on matches (19 of 60) instead.
- I looked at a handful of disagreements by hand, not all of them.
- I have not yet tested a version where the prompt includes my tolerances. That is the obvious next experiment.
- Public data only (Yahoo Finance and FRED).

## Run it

```
pip install pandas anthropic
export ANTHROPIC_API_KEY=your-key     # never commit your key
python triage.py
```

You need `recon_classified.csv` in the same folder, produced by `classify.py` in the [price reconciliation repo](https://github.com/gopi4u715-cyber/price-reconciliation-control). The script writes `triage_results.csv` and prints the agreement table. It makes about 31 API calls and uses a small amount of API credit. The `Accept-Encoding: identity` header works around a decompression error I hit on my machine; you may not need it.

## Files

- `triage.py` builds the evidence, calls the model, parses and validates replies, prints the comparison
- `triage_results.csv` output of my run: the rule-based status next to the AI's category, priority, cause and next action for each row

## Tools

Python, pandas, Anthropic API (Claude)
