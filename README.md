# Predicting Tyler Bass's Field Goals with Naive Bayes

**Project question:** How can data from Tyler Bass's past seasons help us figure out whether he will make or miss a future field goal, based on identified, measured variables?

This program uses Bass's past field goal attempts to estimate the chance that a kick will be **made** or **missed** from three measured variables: **distance**, **wind** and **temperature**. It uses a **naive Bayes** classifier: Bayes' rule, plus the simplifying assumption that the three variables don't affect each other.

All commands are run from the folder that contains the scripts.

---

## Files

| File | What it does |
|---|---|
| `naive_bayes_kicks.py` | The classifier. Shows the math step by step, tests the model and prints the results. |
| `bass_kicks_gui.py` | A viewer window listing every Bass attempt in a sortable, filterable table. |
| `bass_kicks.csv` | Bass's field goal attempts, 2020–2024. Downloaded automatically on the first run. |
| `league_kicks.csv` | Every kicker's attempts, 2020–2025. Downloaded the first time `--league` is used. |

---

## The data

- **Source:** the nflverse play-by-play files (<https://github.com/nflverse/nflverse-data>).
- **Seasons:** 2020–2024. Bass missed the 2025 season with an injury.
- **Kicks used:** only field goal attempts in **outdoor or open-roof** games with **wind and temperature recorded**. Dome and closed-roof games have no weather data.
- **Blocked kicks** count as misses unless `--drop-blocked` is used.

| | All attempts | Used by the model |
|---|---|---|
| Made | 149 | 111 |
| Missed or blocked | 29 | 26 |
| Total | 178 | 137 |

---

## How the model works

### 1. Each variable is sorted into groups

| Variable | Groups |
|---|---|
| Distance | under 40 yd / 40–49 yd / 50+ yd |
| Wind | under 10 mph / 10+ mph |
| Temperature | under 40°F / 40°F or warmer |

The model uses the **group**, not the exact number. A 57-yard kick and a 51-yard kick are both "50+."

### 2. The prior: how common each result is

$$
P(\text{made}) = \frac{111}{137} = 0.810 \qquad P(\text{missed}) = \frac{26}{137} = 0.190
$$

### 3. The likelihoods: how typical each condition is for each result

Out of the kicks with one result, the share that fell in a given group. For example:

$$
P(\text{40–49 yd} \mid \text{missed}) = \frac{12}{26} = 0.462 \qquad
P(\text{40–49 yd} \mid \text{made}) = \frac{25}{111} = 0.225
$$

### 4. Multiply to get a score for each result, then turn the scores into probabilities

$$
\text{Score}(\text{result}) = P(\text{result}) \times P(\text{distance group} \mid \text{result}) \times P(\text{wind group} \mid \text{result}) \times P(\text{temp group} \mid \text{result})
$$

$$
P(\text{missed} \mid \text{kick}) = \frac{\text{Score}(\text{missed})}{\text{Score}(\text{made}) + \text{Score}(\text{missed})}
$$

Multiplying the three variables' percentages treats them as unrelated to each other. That is the **"naive"** assumption.

The same thing as one formula (this is Bayes' rule):

$$
P(C \mid x_1, x_2, x_3) = \frac{P(C)\,P(x_1 \mid C)\,P(x_2 \mid C)\,P(x_3 \mid C)}{\sum_{c \,\in\, \{\text{made},\,\text{missed}\}} P(c)\,P(x_1 \mid c)\,P(x_2 \mid c)\,P(x_3 \mid c)}
$$

### 5. Decide

Predict **missed** if P(missed) is above the **cutoff**. The default cutoff is 50%, which means "pick whichever result is more likely."

### The same math in odds form

Dividing the missed version by the made version gives:

$$
\frac{P(\text{missed} \mid \text{kick})}{P(\text{made} \mid \text{kick})}
= \frac{P(\text{missed})}{P(\text{made})} \times \text{push}_{\text{distance}} \times \text{push}_{\text{wind}} \times \text{push}_{\text{temp}},
\qquad
\text{push} = \frac{P(\text{group} \mid \text{missed})}{P(\text{group} \mid \text{made})}
$$

- **Odds** compare misses to makes, not misses to all kicks. Bass's starting odds are 26 ÷ 111 = 0.234, about 0.23 misses for every make.
- **A push above 1** moves the kick toward "missed." **Below 1** moves it toward "made."
- **At the default cutoff,** a miss is predicted only when the final odds are above 1.
- **To turn odds into a probability:**
  $$
  P(\text{missed}) = \frac{\text{odds}}{1 + \text{odds}}
  $$

**Example: a 57-yard kick in 18 mph wind at 36°F (groups: 50+ yd, 10+ mph, under 40°F)**

$$
0.234 \times 1.99 \times 1.39 \times 1.03 \approx 0.67
\quad\Rightarrow\quad
P(\text{missed}) = \frac{0.67}{1.67} \approx 40\%
$$

That's about 2 misses for every 3 makes. A miss is more than twice as likely as for his average kick (19%), but a make is still more likely, so the default rule predicts **made**.

### The same math as a weighted sum (the linear algebra connection)

Taking logs turns the multiplication into addition:

$$
\text{score} = \log_{10}(\text{prior odds}) + w_{\text{distance}} + w_{\text{wind}} + w_{\text{temp}}, \qquad w = \log_{10}(\text{push})
$$

Predict **missed** if the score is above 0. Writing each kick as a vector of 0s and 1s (one entry per group, 1 = "this kick is in this group"), the score is a **dot product** of that vector with a weight vector, plus a constant. Changing the prior changes only the constant.

### Smoothing (optional)

If a group has a count of 0, its whole score becomes 0. Add-one smoothing prevents that:

$$
P(\text{group} \mid \text{result}) = \frac{\text{count in group} + 1}{\text{kicks with that result} + \text{number of groups for that variable}}
$$

---

## Commands

Options can be combined.

### Explaining individual kicks

| Command | What it does | What it shows |
|---|---|---|
| `python naive_bayes_kicks.py` | Works through Steps 1–5 for Bass's longest make and longest miss | The full formula with real counts filled in |
| `python naive_bayes_kicks.py --distance 52 --wind 15 --temp 30` | The same, for a made-up kick (all three values required) | How the conditions change the chance of a miss |
| `python naive_bayes_kicks.py --list` | Prints every kick used, numbered, with its values and result | The data the model is built from |
| `python naive_bayes_kicks.py --row 12` | Works through Steps 1–5 for kick #12 from `--list` | The math for any real kick |

These kicks are included in their own counts, which is fine for showing the steps. Use `--evaluate` for a fair test.

### Testing the model

#### `python naive_bayes_kicks.py --evaluate`

- **What it does:** predicts every kick and compares with what actually happened. Prints a confusion matrix, accuracy, recall and precision.
- **The math:** **leave-one-out testing.** Each kick is predicted using counts from all the *other* kicks, so the model never sees the kick it's predicting.
- **Bass result:** predicted "made" for every kick, giving 81.0% accuracy and 0 of 26 misses caught. That is the same as always guessing "made." The pushes would need to multiply to more than 1 ÷ 0.234 = 4.27 to tip a kick toward "missed," and the riskiest kick only reached about 2.94.

#### `python naive_bayes_kicks.py --evaluate --equal-priors`

- **What it does:** runs the test twice: with the real priors (81/19), then with **50/50 priors**.
- **The math:** Step 1 uses P(made) = P(missed) = 0.5, so only the three variables decide the prediction.
- **Bass result:** with 50/50 priors, the model caught **19 of 26 misses** (73%), with **40 false alarms**. Accuracy was 65.7%.
- **Note:** 50/50 is an assumption, not a fact about Bass. It overstates his chance of missing.

#### `python naive_bayes_kicks.py --evaluate --threshold 0.25`

- **What it does:** keeps the real priors, but predicts "missed" whenever P(missed) is above the cutoff you give (here 25%).
- **The math:** only Step 5 changes. If a miss costs k times as much as a false alarm, the best cutoff is:
  $$
  \text{cutoff} = \frac{1}{1 + k}
  $$
  For example, k = 3 gives a cutoff of 25%.

#### `python naive_bayes_kicks.py --sweep`

- **What it does:** tests cutoffs from 5% to 50% and prints them all in one table, plus the highest P(missed) given to any kick.
- **Bass highlights:**

  | Cutoff | Misses caught | False alarms | Accuracy | Meaning |
  |---|---|---|---|---|
  | 50% | 0 of 26 | 0 | 81.0% | default rule; the prior wins every time |
  | 30% | 10 of 26 | 9 | 81.8% | best balance; beats "always made" while catching misses |
  | 15–20% | 19 of 26 | 40 | 65.7% | identical to the 50/50-priors test |

- **Why 15–20% matches 50/50 priors:** both rules flag any kick riskier than Bass's average (19%). Changing the prior and changing the cutoff are two ways of doing the same thing.
- **Why the table jumps:** there are only 3 × 2 × 2 = 12 kinds of kick, and every kick of the same kind gets the same probability.

#### `python naive_bayes_kicks.py --weights`

- **What it does:** for every group, prints the counts, both likelihoods, the push (missed ÷ made) and its log.
- **The math:** the odds form and the weighted-sum form above.
- **Bass result:**

  | Variable | Strongest push | Verdict |
  |---|---|---|
  | Distance | under 40 yd: ×2.38 toward made; 40–49 yd: ×2.05 toward missed | strongest variable |
  | Wind | 10+ mph: ×1.39 toward missed | moderate |
  | Temperature | about ×1.0 either way | almost no effect |

### Using the whole league

| Command | What it does | Why |
|---|---|---|
| `python naive_bayes_kicks.py --league ...` | Adds every kicker's outdoor attempts from 2020–2025. Works with any command above. | Far more data, so the percentages are more reliable. |
| `python naive_bayes_kicks.py --league --test-kicker T.Bass --evaluate` | Builds the counts from every *other* kicker, then tests on Bass. Also works with `--sweep`. | Shows what happens when the model's prior comes from a different group than the one it's used on. |

### Other options

| Option | What it changes |
|---|---|
| `--smoothing` | Adds 1 to every count, so an empty group can't make a score 0 |
| `--drop-blocked` | Leaves blocked kicks out instead of counting them as misses |
| `--equal-priors` | Also shows the result with 50/50 priors |
| `--threshold X` | Predicts "missed" above X instead of 0.5 |

### The viewer

`python bass_kicks_gui.py` opens a table of every Bass attempt. Sort by clicking a column header. Filter by season, result, distance range and outdoor-only. The summary line shows makes, attempts, percentage and longest make for whatever is filtered. It's for exploring the data; it doesn't run the classifier.

---

## Reading the results

|  | Predicted made | Predicted missed |
|---|---|---|
| **Actually made** | correct | false alarm |
| **Actually missed** | missed warning | correct catch |

| Measure | Formula | Plain English |
|---|---|---|
| Accuracy | correct ÷ all kicks | Share of all predictions that were right |
| Recall | misses caught ÷ actual misses | Share of real misses the model saw coming |
| Precision | misses caught ÷ kicks flagged | When the model says "miss," how often it's right |
| Base rate | actual misses ÷ all kicks | Bass misses 19% of these kicks |

Misses are rare, so always guessing "made" already scores 81% while catching zero misses. Compare every result against that.

---

## Assumptions and limitations

- **Independent variables:** the model treats distance, wind and temperature as unrelated within makes and within misses. In reality they may be linked; for example, coaches may avoid long kicks in strong wind.
- **Grouping:** where the group lines fall affects the results.
- **Weather is per game:** one wind and one temperature value per game, not at the moment of the kick. Wind has no direction, so headwinds and tailwinds look the same.
- **Small sample:** only 26 misses, so one or two kicks can noticeably change the results.
- **Coach selection:** coaches choose which kicks to attempt, so the attempts aren't a random sample.
- **Outdoor only:** 41 of Bass's 178 attempts have no weather data and aren't used.
- **Choosing the cutoff:** picking the best-looking cutoff after seeing the results flatters the model.
