"""
Naive Bayes worksheet for Tyler Bass field goals.

Reads bass_kicks.csv (the file bass_kicks_gui.py saves) and works through the
fill-in-the-blanks formula step by step, printing every count and fraction.

Examples (run from the folder that has bass_kicks.csv):
    python naive_bayes_kicks.py                       # one real make + one real miss
    python naive_bayes_kicks.py --distance 52 --wind 15 --temp 30
    python naive_bayes_kicks.py --list                # numbered list of every kick
    python naive_bayes_kicks.py --row 12              # explain kick #12 from the list
    python naive_bayes_kicks.py --smoothing --equal-priors
    python naive_bayes_kicks.py --evaluate            # test the model on every kick
    python naive_bayes_kicks.py --evaluate --threshold 0.25   # flag kicks above 25% miss chance
    python naive_bayes_kicks.py --weights             # how much each feature group counts
    python naive_bayes_kicks.py --sweep               # try cutoffs 5%-50% in one table

Whole league instead of just Bass (saved separately in league_kicks.csv):
    python naive_bayes_kicks.py --league --evaluate
    python naive_bayes_kicks.py --league --weights
    python naive_bayes_kicks.py --league --test-kicker T.Bass --evaluate
        (counts from every other kicker, then tested on Bass's kicks)

Only needs pandas (no pyarrow).
"""

import argparse
import os
import sys

import pandas as pd

BASS_FILE = "bass_kicks.csv"
LEAGUE_FILE = "league_kicks.csv"
URL = "https://github.com/nflverse/nflverse-data/releases/download/pbp/play_by_play_{}.csv.gz"
SEASONS = [2020, 2021, 2022, 2023, 2024]                 # Bass (he missed 2025)
LEAGUE_SEASONS = [2020, 2021, 2022, 2023, 2024, 2025]    # every kicker

# Group boundaries: (lowest value included, value where the next group starts, label)
DIST_GROUPS = [(0, 40, "under 40 yd"), (40, 50, "40-49 yd"), (50, 1000, "50+ yd")]
WIND_GROUPS = [(0, 10, "under 10 mph"), (10, 1000, "10+ mph")]
TEMP_GROUPS = [(-1000, 40, "under 40 F"), (40, 1000, "40 F or warmer")]

FEATURES = [  # (data column, group column, groups, name used in printouts)
    ("kick_distance", "dist_group", DIST_GROUPS, "distance"),
    ("wind", "wind_group", WIND_GROUPS, "wind"),
    ("temp", "temp_group", TEMP_GROUPS, "temp"),
]
RESULTS = ["made", "missed"]


# ------------------------------------------------------------------ data
def group_of(value, groups):
    for low, high, label in groups:
        if low <= value < high:
            return label
    raise ValueError(f"{value} doesn't fit any group")


def download(file, seasons, kicker=None):
    cols = ["season", "week", "game_date", "posteam", "defteam", "kick_distance",
            "field_goal_result", "wind", "temp", "roof", "kicker_player_name",
            "kicker_player_id", "play_type"]
    frames = []
    for y in seasons:
        print(f"Downloading {y}...")
        try:
            df = pd.read_csv(URL.format(y), usecols=cols, low_memory=False)
        except Exception as e:
            print(f"  Skipped {y}: {e}")
            continue
        keep = df.play_type == "field_goal"
        if kicker:
            keep &= df.kicker_player_name == kicker
        frames.append(df[keep])
    if not frames:
        sys.exit("Nothing could be downloaded.")
    data = pd.concat(frames, ignore_index=True)
    data.to_csv(file, index=False)
    print(f"Saved {len(data)} field goal attempts to {file}\n")
    return data


def load(drop_blocked, league=False):
    if league:
        file, seasons, kicker = LEAGUE_FILE, LEAGUE_SEASONS, None
    else:
        file, seasons, kicker = BASS_FILE, SEASONS, "T.Bass"
    data = pd.read_csv(file) if os.path.exists(file) else download(file, seasons, kicker)
    total_before = len(data)

    # Outdoor/open roof only, and wind + temp must be recorded
    data = data[data.roof.isin(["outdoors", "open"])]
    data = data.dropna(subset=["kick_distance", "wind", "temp"])

    if drop_blocked:
        data = data[data.field_goal_result != "blocked"]
    else:
        data = data.replace({"field_goal_result": {"blocked": "missed"}})
    data = data[data.field_goal_result.isin(RESULTS)]  # ignore anything unexpected

    data = data.copy()
    for col, gcol, groups, _ in FEATURES:
        data[gcol] = data[col].apply(lambda v, g=groups: group_of(v, g))
    data = data.reset_index(drop=True)

    print(f"Using {len(data)} of {total_before} kicks "
          f"(outdoor/open roof with wind and temp recorded; blocked kicks "
          f"{'dropped' if drop_blocked else 'counted as misses'}).\n")
    return data


# ---------------------------------------------------------------- the math
def fraction(top, bottom, smoothing, n_groups):
    if smoothing:
        return (top + 1) / (bottom + n_groups), f"({top} + 1) / ({bottom} + {n_groups})"
    return (top / bottom if bottom else 0.0), f"{top} / {bottom}"


def compute(data, kick, smoothing=False, equal_priors=False, threshold=0.5):
    """Return everything the worksheet needs for one kick."""
    total = len(data)
    out = {"total": total, "results": {}}
    for r in RESULTS:
        in_class = data[data.field_goal_result == r]
        n = len(in_class)
        prior = 0.5 if equal_priors else (n / total if total else 0.0)
        prior_txt = "0.5 (equal priors)" if equal_priors else f"{n} / {total}"
        parts = []
        score = prior
        for col, gcol, groups, name in FEATURES:
            count = int((in_class[gcol] == kick[gcol]).sum())
            value, txt = fraction(count, n, smoothing, len(groups))
            parts.append((name, kick[gcol], count, n, value, txt))
            score *= value
        out["results"][r] = {"n": n, "prior": prior, "prior_txt": prior_txt,
                             "parts": parts, "score": score}
    total_score = sum(v["score"] for v in out["results"].values())
    for r in RESULTS:
        s = out["results"][r]["score"]
        out["results"][r]["prob"] = s / total_score if total_score else float("nan")
    # Predict "missed" when P(missed) is above the cutoff (0.5 = pick the more likely result)
    out["prediction"] = "missed" if out["results"]["missed"]["prob"] > threshold else "made"
    return out


# ---------------------------------------------------------------- printing
def explain(data, kick, smoothing, equal_priors, actual=None, title="Kick", threshold=0.5):
    line = "=" * 64
    print(line)
    print(title)
    print(f"  Distance {kick['kick_distance']:.0f} yd -> {kick['dist_group']}")
    print(f"  Wind     {kick['wind']:.0f} mph -> {kick['wind_group']}")
    print(f"  Temp     {kick['temp']:.0f} F -> {kick['temp_group']}")
    if actual:
        print(f"  Actual result: {actual}")
    print(line)

    res = compute(data, kick, smoothing, equal_priors, threshold)
    print("\nStep 1: How common is each result? (prior)")
    for r in RESULTS:
        v = res["results"][r]
        print(f"  P({r}) = {v['prior_txt']} = {v['prior']:.4f}")

    print("\nStep 2: How typical is this kick for each result?")
    for r in RESULTS:
        print(f"  Among {r} kicks:")
        for name, group, count, n, value, txt in res["results"][r]["parts"]:
            print(f"    P({name} = {group} | {r}) = {txt} = {value:.4f}")

    print("\nStep 3: Multiply to get a score")
    for r in RESULTS:
        v = res["results"][r]
        factors = " x ".join([f"{v['prior']:.4f}"] + [f"{p[4]:.4f}" for p in v["parts"]])
        print(f"  {r.capitalize()} score = {factors} = {v['score']:.6f}")

    m, x = res["results"]["made"]["score"], res["results"]["missed"]["score"]
    print("\nStep 4: Turn scores into probabilities")
    for r in RESULTS:
        v = res["results"][r]
        print(f"  P({r} | this kick) = {v['score']:.6f} / ({m:.6f} + {x:.6f}) = "
              f"{v['prob']:.4f}  ({v['prob']:.1%})")

    p_miss = res["results"]["missed"]["prob"]
    print(f"\nStep 5: Rule: predict MISSED if P(missed) is above {threshold:.0%}. "
          f"Here P(missed) = {p_miss:.1%}")
    print(f"  Prediction = {res['prediction'].upper()}", end="")
    if actual:
        print(f"   (actual: {actual} -> {'correct' if actual == res['prediction'] else 'wrong'})")
    else:
        print()
    print()


def loo_probs(data, smoothing, equal_priors):
    """P(missed) for every kick, leaving that kick out of the counts (fair test).
    Counts once, then subtracts each kick's own contribution, so it stays fast
    even for thousands of kicks."""
    n = data.field_goal_result.value_counts().to_dict()
    counts = {}
    for _, gcol, _, _ in FEATURES:
        for (r, g), c in data.groupby(["field_goal_result", gcol]).size().items():
            counts[(r, gcol, g)] = c
    total = len(data) - 1
    probs = []
    for row in data.itertuples(index=False):
        actual = row.field_goal_result
        scores = {}
        for r in RESULTS:
            mine = 1 if r == actual else 0
            nr = n.get(r, 0) - mine
            score = 0.5 if equal_priors else (nr / total if total else 0.0)
            for _, gcol, groups, _ in FEATURES:
                c = counts.get((r, gcol, getattr(row, gcol)), 0) - mine
                score *= fraction(c, nr, smoothing, len(groups))[0]
            scores[r] = score
        tot = sum(scores.values())
        probs.append(scores["missed"] / tot if tot else float("nan"))
    return probs


def kicker_probs(data, name, smoothing, equal_priors):
    """Count from every OTHER kicker, then score each of this kicker's kicks."""
    train = data[data.kicker_player_name != name]
    test = data[data.kicker_player_name == name]
    if test.empty:
        sys.exit(f"No kicks found for {name}. Use the short name, like T.Bass.")
    probs = [compute(train, row, smoothing, equal_priors)["results"]["missed"]["prob"]
             for _, row in test.iterrows()]
    return probs, test


def tally(actual, predicted):
    actual, predicted = pd.Series(list(actual)), pd.Series(list(predicted))
    misses = int((actual == "missed").sum())
    caught = int(((actual == "missed") & (predicted == "missed")).sum())
    flagged = int((predicted == "missed").sum())
    correct = int((actual == predicted).sum())
    return {"n": len(actual), "misses": misses, "caught": caught, "flagged": flagged,
            "false_alarms": flagged - caught, "correct": correct}


def evaluate(data, probs, threshold=0.5, note="each kick scored with itself left out of the counts"):
    preds = ["missed" if p > threshold else "made" for p in probs]
    table = pd.crosstab(pd.Series(list(data.field_goal_result), name="actual"),
                        pd.Series(preds, name="predicted"))
    table = table.reindex(index=RESULTS, columns=RESULTS, fill_value=0)
    t = tally(data.field_goal_result, preds)

    print(f"Rule: predict MISSED if P(missed) is above {threshold:.0%}")
    print(f"Confusion matrix ({note}):")
    print(table, "\n")
    print(f"Overall accuracy:        {t['correct']} / {t['n']} = {t['correct'] / t['n']:.1%}")
    if t["misses"]:
        print(f"Misses caught (recall):  {t['caught']} / {t['misses']} = {t['caught'] / t['misses']:.1%}")
    if t["flagged"]:
        print(f"Predicted misses that really missed (precision): "
              f"{t['caught']} / {t['flagged']} = {t['caught'] / t['flagged']:.1%}")
    else:
        print("Predicted misses that really missed: the model never predicted a miss.")
    print(f"'Always say made' would score: {(t['n'] - t['misses']) / t['n']:.1%} accuracy, "
          f"0% of misses caught.")


def weights(data, smoothing):
    """How hard each group pushes toward 'missed' (ratio above 1) or 'made' (below 1)."""
    import math
    made = data[data.field_goal_result == "made"]
    missed = data[data.field_goal_result == "missed"]
    n_made, n_missed = len(made), len(missed)
    print(f"Prior odds of a miss: {n_missed} / {n_made} = {n_missed / n_made:.3f}")
    print(f"(The pushes multiplied together must beat {n_made / n_missed:.2f} "
          f"for a miss to become more likely than a make.)\n")
    rows = []
    for col, gcol, groups, name in FEATURES:
        for _, _, label in groups:
            cm = int((made[gcol] == label).sum())
            cx = int((missed[gcol] == label).sum())
            pm, _ = fraction(cm, n_made, smoothing, len(groups))
            px, _ = fraction(cx, n_missed, smoothing, len(groups))
            ratio = px / pm if pm else float("inf")
            if ratio > 1.05:
                effect = f"toward MISSED x{ratio:.2f}"
            elif ratio < 0.95:
                effect = f"toward MADE x{1 / ratio:.2f}" if ratio > 0 else "rules out a miss (0 count)"
            else:
                effect = "about neutral"
            rows.append({"feature": name, "group": label,
                         "made kicks": f"{cm}/{n_made}", "P(group|made)": f"{pm:.3f}",
                         "missed kicks": f"{cx}/{n_missed}", "P(group|missed)": f"{px:.3f}",
                         "push (missed/made)": f"{ratio:.2f}",
                         "log10 push": f"{math.log10(ratio):+.2f}" if 0 < ratio < float("inf") else "-",
                         "effect": effect})
    print(pd.DataFrame(rows).to_string(index=False))
    print("\nRiskiest possible kick: multiply the largest push from each feature by the prior odds.")


def sweep(data, probs, thresholds, note="each kick scored with itself left out of the counts"):
    """Try many cutoffs (real priors) and show the trade-off in one table."""
    rows = []
    for th in thresholds:
        preds = ["missed" if p > th else "made" for p in probs]
        t = tally(data.field_goal_result, preds)
        rows.append({
            "cutoff": f"{th:.0%}",
            "flagged": t["flagged"],
            "misses caught": f"{t['caught']}/{t['misses']}",
            "recall": f"{t['caught'] / t['misses']:.1%}" if t["misses"] else "-",
            "false alarms": t["false_alarms"],
            "precision": f"{t['caught'] / t['flagged']:.1%}" if t["flagged"] else "-",
            "accuracy": f"{t['correct'] / t['n']:.1%}",
        })
    print("Rule: predict MISSED if P(missed) (real priors) is above the cutoff.")
    print(f"({note})\n")
    print(pd.DataFrame(rows).to_string(index=False))
    if probs:
        print(f"\nHighest P(missed) the model gave any kick: {max(probs):.1%}")
    print(f"Base miss rate: {t['misses']} / {t['n']} = {t['misses'] / t['n']:.1%}")


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--distance", type=float, help="distance in yards for a made-up kick")
    ap.add_argument("--wind", type=float, help="wind in mph for a made-up kick")
    ap.add_argument("--temp", type=float, help="temperature in F for a made-up kick")
    ap.add_argument("--row", type=int, help="explain this kick number (see --list)")
    ap.add_argument("--list", action="store_true", help="print all kicks with numbers")
    ap.add_argument("--smoothing", action="store_true", help="add 1 to every count")
    ap.add_argument("--equal-priors", action="store_true",
                    help="also show the answer with 50/50 priors")
    ap.add_argument("--drop-blocked", action="store_true",
                    help="leave blocked kicks out (default: count them as misses)")
    ap.add_argument("--evaluate", action="store_true", help="test the model on every kick")
    ap.add_argument("--threshold", type=float, default=0.5,
                    help="predict MISSED when P(missed) is above this (default 0.5)")
    ap.add_argument("--league", action="store_true",
                    help="use every kicker (league_kicks.csv) instead of only Bass")
    ap.add_argument("--test-kicker", metavar="NAME",
                    help="with --league: count from all other kickers, test on this one (e.g. T.Bass)")
    ap.add_argument("--weights", action="store_true",
                    help="show how hard each distance/wind/temp group pushes the decision")
    ap.add_argument("--sweep", action="store_true",
                    help="test many cutoffs and print the trade-off table")
    args = ap.parse_args()

    data = load(args.drop_blocked, args.league)
    if args.test_kicker and not args.league:
        sys.exit("--test-kicker needs --league (it counts from the other kickers).")
    if data.empty:
        sys.exit("No kicks left after filtering.")

    if args.list:
        cols = ["season", "week", "kick_distance", "wind", "temp", "field_goal_result"]
        print(data[cols].to_string())
        return

    if not 0 < args.threshold < 1:
        sys.exit("--threshold must be between 0 and 1, like 0.25.")

    if args.weights:
        weights(data, args.smoothing)
        return

    def get_probs(equal_priors):
        if args.test_kicker:
            probs, test = kicker_probs(data, args.test_kicker, args.smoothing, equal_priors)
            return probs, test, f"counts from all other kickers, tested on {args.test_kicker}"
        return loo_probs(data, args.smoothing, equal_priors), data, \
            "each kick scored with itself left out of the counts"

    if args.sweep:
        probs, test, note = get_probs(False)
        sweep(test, probs, [x / 100 for x in range(5, 55, 5)], note)
        return

    if args.evaluate:
        probs, test, note = get_probs(False)
        evaluate(test, probs, args.threshold, note)
        if args.equal_priors:
            print("\nSame test with 50/50 priors:")
            probs, test, note = get_probs(True)
            evaluate(test, probs, args.threshold, note)
        return

    custom = [args.distance, args.wind, args.temp]
    if any(v is not None for v in custom):
        if any(v is None for v in custom):
            sys.exit("Give all three: --distance, --wind and --temp.")
        kick = {"kick_distance": args.distance, "wind": args.wind, "temp": args.temp}
        for col, gcol, groups, _ in FEATURES:
            kick[gcol] = group_of(kick[col], groups)
        kicks = [(kick, None, "Made-up kick")]
    elif args.row is not None:
        if not 0 <= args.row < len(data):
            sys.exit(f"--row must be between 0 and {len(data) - 1}.")
        k = data.loc[args.row]
        kicks = [(k, k.field_goal_result, f"Kick #{args.row} ({k.season} week {k.week})")]
    else:
        # Default: the longest real make and the longest real miss
        kicks = []
        for r in RESULTS:
            subset = data[data.field_goal_result == r]
            if subset.empty:
                continue
            i = subset.kick_distance.idxmax()
            k = data.loc[i]
            kicks.append((k, r, f"Example real {r} kick: #{i} ({k.season} week {k.week})"))

    for kick, actual, title in kicks:
        explain(data, kick, args.smoothing, False, actual, title, args.threshold)
        if args.equal_priors:
            res = compute(data, kick, args.smoothing, equal_priors=True, threshold=args.threshold)
            print(f"  With 50/50 priors instead: P(missed) = {res['results']['missed']['prob']:.1%}, "
                  f"prediction = {res['prediction'].upper()}\n")

    print("Note: the counts include the example kicks themselves. "
          "Use --evaluate for a fair test where each kick is left out.")


if __name__ == "__main__":
    main()