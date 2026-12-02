# Decisions from Uncertain Evidence: Predicting Missed Field Goals

A naive Bayes classifier that predicts whether an NFL field goal attempt will be **made** or **missed** from three conditions: **distance**, **wind** and **temperature**. The main case study is Buffalo Bills kicker **Tyler Bass**. There is also an option to use every kicker in the league.

The project asks: **how do prior probabilities and modeling assumptions affect classification?**

---

## Contents

1. [Quick start](#1-quick-start)
2. [Setup, step by step](#2-setup-step-by-step)
3. [What's in the project](#3-whats-in-the-project)
4. [The data](#4-the-data)
5. [The math, explained with an example](#5-the-math-explained-with-an-example)
6. [Every command: what it does, the math it shows, and why](#6-every-command-what-it-does-the-math-it-shows-and-why)
7. [How to read the results](#7-how-to-read-the-results)
8. [Assumptions and limitations](#8-assumptions-and-limitations)
9. [Troubleshooting](#9-troubleshooting)

---

## 1. Quick start

From the project folder, in a Windows PowerShell terminal:

```
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
cd src
python naive_bayes_kicks.py
```

The first run downloads the data automatically. If anything goes wrong, follow the full setup below.

---

## 2. Setup, step by step

These steps assume **Windows** and **PyCharm**, which is how the project was built. Mac and Linux differences are noted where they matter.

### Step 1: Install Python

You need Python **3.10 or newer**. Python **3.12** is the safest choice; very new versions sometimes don't have every package available yet.

- Download it from <https://www.python.org/downloads/>.
- During installation, check **"Add python.exe to PATH."**
- To check that it worked, open a terminal and run:
  ```
  python --version
  ```

### Step 2: Get the project files

Put the files in a project folder like this:

```
PythonProject/
├── requirements.txt
├── README.md
└── src/
    ├── naive_bayes_kicks.py
    └── bass_kicks_gui.py
```

### Step 3: Create a virtual environment

A virtual environment is a private copy of Python for this project, so its packages don't mix with anything else on your computer.

Open the project in PyCharm, then open the **Terminal** tab at the bottom. Make sure you're in the project folder (the one with `requirements.txt`), then run:

```
python -m venv .venv
```

This creates a `.venv` folder.

### Step 4: Activate it

- **Windows (PowerShell):**
  ```
  .venv\Scripts\Activate.ps1
  ```
- **Mac or Linux:**
  ```
  source .venv/bin/activate
  ```

When it works, `(.venv)` appears at the start of the terminal line. You need to activate it each time you open a new terminal. PyCharm's terminal usually does this for you once the project interpreter is set to `.venv`.

> **If PowerShell says "running scripts is disabled on this system,"** run this once, then try again:
> ```
> Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
> ```

### Step 5: Install the packages

```
pip install -r requirements.txt
```

`requirements.txt` lists the only two packages this project needs:

| Package | Used for |
|---|---|
| **pandas** | Loading and counting the data. Both scripts need it. |
| **pyside6** | Drawing the viewer window. Only `bass_kicks_gui.py` needs it. |

pip installs anything those two depend on automatically.

> **PyCharm shortcut:** PyCharm usually shows an **"Install requirements"** banner when you open `requirements.txt`. Clicking it does the same as this step.

### Step 6: Run it

```
cd src
python naive_bayes_kicks.py
```

The **first run** downloads five seasons of play-by-play data, which takes a minute or two. It saves `bass_kicks.csv` in the same folder, and later runs load that file instantly.

> **Important:** run the scripts from the folder that contains them (`src`). The CSV files are saved in, and read from, whatever folder the terminal is in.

### Alternative: setting up with uv

If your project was created with **uv** (PyCharm sometimes does this), the environment has no `pip` inside, so `pip` commands fail with "not recognized." Use uv instead:

```
uv venv
uv pip install -r requirements.txt
cd src
uv run python naive_bayes_kicks.py
```

`uv run` uses the project's `.venv` automatically, so there's nothing to activate. Anywhere this README says `python ...`, you can write `uv run python ...` instead.

> **If `uv` is "not recognized":** use its full path (replace `<you>` with your Windows username):
> ```
> & "C:\Users\<you>\AppData\Roaming\Python\Scripts\uv.exe" --version
> ```
> To fix it permanently, add `C:\Users\<you>\AppData\Roaming\Python\Scripts` to your PATH. Search the Start menu for "Edit environment variables for your account," select **Path**, click **Edit**, then **New**, then restart PyCharm.

> **Don't regenerate `requirements.txt` with `uv export`.** It produces a very long file full of security hashes and every hidden dependency, plus a `-e .` line that can make installs fail on other computers. The short two-line file is all this project needs.

---

## 3. What's in the project

| File | What it is |
|---|---|
| `requirements.txt` | The two packages the project needs (pandas and pyside6). |
| `naive_bayes_kicks.py` | The classifier. Works through the naive Bayes formula step by step, tests the model, and prints the results. |
| `bass_kicks_gui.py` | A viewer window that shows every Tyler Bass field goal attempt in a sortable, filterable table. |
| `bass_kicks.csv` | Bass's field goal attempts, 2020–2024. Created automatically. |
| `league_kicks.csv` | Every kicker's field goal attempts, 2020–2025. Created automatically the first time you use `--league`. |

---

## 4. The data

The data comes from the free **nflverse** play-by-play files:
<https://github.com/nflverse/nflverse-data/releases/tag/pbp>

The scripts download the **CSV** versions of these files on purpose. The other format (Parquet) needs the `pyarrow` package, which Windows Application Control blocked on the computer this project was built on. CSV needs nothing extra.

### Columns used

| Column | Meaning |
|---|---|
| `kick_distance` | Length of the attempt, in yards |
| `field_goal_result` | `made`, `missed` or `blocked` |
| `wind` | Wind speed in mph, one value per game |
| `temp` | Temperature in °F, one value per game |
| `roof` | `outdoors`, `open`, `closed` or `dome` |
| `kicker_player_name` | Short name, such as `T.Bass` |
| `season`, `week` | When the kick happened |

### Seasons

- **Bass:** 2020–2024. He missed the entire 2025 season with an injury. 2026 can be added to `SEASONS` at the top of the script once that season's file is published.
- **League:** 2020–2025.

### Filtering

Before any math, the script keeps only:

- **Field goal attempts.** Not extra points, kickoffs or punts.
- **Outdoor or open-roof games.** Domes and closed roofs have no wind or temperature recorded.
- **Kicks with wind and temperature recorded.**

**Blocked kicks count as misses** by default. Use `--drop-blocked` to leave them out instead.

For Bass, this leaves **137 of his 178 attempts** (111 made, 26 missed).

---

## 5. The math, explained with an example

### The idea

For each kick, the model asks: *given this kick's distance, wind and temperature, which is more likely, a make or a miss?*

It answers by combining two things:

1. **How common each result is overall.** This is the **prior**. Bass makes about 81% of these kicks.
2. **How typical this kick's conditions are for each result.** This is the **likelihood**. For example, what share of his misses came from 40–49 yards?

### Step 0: Sort each feature into groups

Each feature is sorted into groups, so all the math is counting and dividing:

| Feature | Groups |
|---|---|
| Distance | under 40 yd / 40–49 yd / 50+ yd |
| Wind | under 10 mph / 10+ mph |
| Temperature | under 40°F / 40°F or warmer |

### Step 1: The prior (how common each result is)

$$
P(\text{made}) = \frac{\text{number of made kicks}}{\text{total kicks}} \qquad
P(\text{missed}) = \frac{\text{number of missed kicks}}{\text{total kicks}}
$$

**Bass:**

$$
P(\text{made}) = \frac{111}{137} = 0.810 \qquad P(\text{missed}) = \frac{26}{137} = 0.190
$$

### Step 2: The likelihoods (how typical each condition is for each result)

For each feature, look only at kicks with one result, and find the share that fell in this kick's group:

$$
P(\text{group} \mid \text{missed}) = \frac{\text{missed kicks in this group}}{\text{number of missed kicks}}
$$

**Bass, for a 40–49 yard kick:**

$$
P(\text{40–49 yd} \mid \text{missed}) = \frac{12}{26} = 0.462 \qquad
P(\text{40–49 yd} \mid \text{made}) = \frac{25}{111} = 0.225
$$

### Step 3: Multiply to get a score for each result

$$
\text{Score}(\text{result}) = P(\text{result}) \times P(\text{distance group} \mid \text{result}) \times P(\text{wind group} \mid \text{result}) \times P(\text{temp group} \mid \text{result})
$$

Multiplying the features together treats them as if they had nothing to do with each other. That's the **"naive"** assumption in naive Bayes.

### Step 4: Turn the scores into probabilities

$$
P(\text{missed} \mid \text{this kick}) = \frac{\text{Score}(\text{missed})}{\text{Score}(\text{made}) + \text{Score}(\text{missed})}
$$

### Step 5: Decide

Predict **missed** if P(missed) is above the **cutoff**. The default cutoff is 50%, which means "pick whichever result is more likely."

### The full formula

With C standing for the result and x₁, x₂, x₃ for the kick's distance, wind and temperature groups:

$$
P(C \mid x_1, x_2, x_3) = \frac{P(C)\,P(x_1 \mid C)\,P(x_2 \mid C)\,P(x_3 \mid C)}{\sum_{c \,\in\, \{\text{made},\,\text{missed}\}} P(c)\,P(x_1 \mid c)\,P(x_2 \mid c)\,P(x_3 \mid c)}
$$

This is **Bayes' rule**. The top is the score for the result you're asking about. The bottom adds up the scores for both results, so the two final probabilities add to 100%.

### The same formula as "pushes" (odds form)

Dividing the missed version by the made version gives an equivalent form that is easier to reason about:

$$
\underbrace{\frac{P(\text{missed} \mid \text{kick})}{P(\text{made} \mid \text{kick})}}_{\text{final odds}}
= \underbrace{\frac{P(\text{missed})}{P(\text{made})}}_{\text{prior odds}}
\times \text{push}_{\text{distance}} \times \text{push}_{\text{wind}} \times \text{push}_{\text{temp}}
$$

where each push is

$$
\text{push} = \frac{P(\text{group} \mid \text{missed})}{P(\text{group} \mid \text{made})}
$$

- **A push above 1** moves the kick toward "missed."
- **A push below 1** moves it toward "made."

The model predicts a miss (at the 50% cutoff) only when the final odds are above 1.

### The same formula as a weighted sum (the linear algebra connection)

Taking logs turns the multiplication into addition:

$$
\text{score} = \underbrace{\log_{10}(\text{prior odds})}_{\text{starting point}} + w_{\text{distance}} + w_{\text{wind}} + w_{\text{temp}},
\qquad w = \log_{10}(\text{push})
$$

Predict **missed** if the score is above 0.

Each kick can be written as a **vector** of 0s and 1s, with one entry per group (1 = "this kick is in this group"). The score is then a **dot product** of that vector with a weight vector, plus a constant. The **decision boundary** is every point where the score equals 0. Changing the prior only changes the constant, so it slides the boundary without changing the weights.

### Smoothing (optional)

If a group has a count of 0, its whole score becomes 0, no matter what the other features say. **Add-one smoothing** prevents that:

$$
P(\text{group} \mid \text{result}) = \frac{\text{count in group} + 1}{\text{number of kicks with that result} + \text{number of groups for that feature}}
$$

Distance has 3 groups; wind and temperature have 2 each.

---

## 6. Every command: what it does, the math it shows, and why

All commands are run from the `src` folder, with the environment activated. (Using uv? Replace `python` with `uv run python`.) Any options can be combined.

### Explaining individual kicks

#### `python naive_bayes_kicks.py`

- **What it does:** works through Steps 1–5 for two real kicks: Bass's longest make and his longest miss. Every count and fraction is printed.
- **The math it shows:** the full formula from Section 5, with real numbers filled in.
- **Why:** this is the "Starting work" example. It shows exactly how one prediction is calculated, so anyone can check it by hand.

> These example kicks are included in their own counts. That's fine for showing the steps. Use `--evaluate` for a fair test.

#### `python naive_bayes_kicks.py --distance 52 --wind 15 --temp 30`

- **What it does:** the same step-by-step calculation, for a made-up kick you describe. All three values are required.
- **Why:** lets you ask "what if?" questions, like how much a 15 mph wind changes the chance of a miss at 45 yards.

#### `python naive_bayes_kicks.py --list`

- **What it does:** prints every kick used in the model, numbered, with its season, week, distance, wind, temperature and result.
- **Why:** to find specific kicks to study, and to check that the data loaded correctly. For example, confirm that all seasons are there.

#### `python naive_bayes_kicks.py --row 12`

- **What it does:** the step-by-step calculation for kick #12 from `--list`.
- **Why:** to explain any real kick, such as a memorable miss.

### Testing the model

#### `python naive_bayes_kicks.py --evaluate`

- **What it does:** predicts every kick and compares the predictions with what actually happened. It prints a **confusion matrix**, **accuracy**, **recall** and **precision**.
- **The math:** **leave-one-out testing.** Each kick is predicted using counts from all the *other* kicks, so the model never "sees" the kick it's predicting.
- **Why:** a fair measure of how well the model works on kicks it hasn't seen.
- **Bass result:** the model predicted "made" for **every** kick, for 81.0% accuracy and 0 of 26 misses caught. That's exactly the same as always guessing "made." The prior odds of a miss are 26 ÷ 111 = 0.234, so the three pushes would need to multiply to more than 4.27 for any kick to tip toward "missed," and even the riskiest kick only reached about 2.94.

#### `python naive_bayes_kicks.py --evaluate --equal-priors`

- **What it does:** runs the test twice: once with the real priors (81/19) and once with **50/50 priors**.
- **The math:** Step 1 uses P(made) = P(missed) = 0.5, so only distance, wind and temperature decide the prediction.
- **Why:** it isolates the effect of the prior, which is the project's main question.
- **Bass result:** with 50/50 priors, the model caught **19 of 26 misses** (73%), but raised **40 false alarms** on made kicks. Accuracy dropped to 65.7%.

> 50/50 is an assumption fed into the formula, not a fact about Bass. The probabilities it prints overstate his chance of missing. Use them to compare kicks with each other, not as real odds.

#### `python naive_bayes_kicks.py --evaluate --threshold 0.25`

- **What it does:** keeps the real priors, but predicts "missed" whenever P(missed) is above 25% instead of 50%.
- **The math:** only Step 5 changes. The cutoff moves from 0.50 to your value.
- **Why:** a miss might be costlier than a false alarm. For example, a coach might want a warning about any kick with a real chance of failing. In general, if a miss costs k times as much as a false alarm, the best cutoff is:
  $$
  \text{cutoff} = \frac{1}{1 + k}
  $$
  For example, k = 3 gives a cutoff of 25%.

#### `python naive_bayes_kicks.py --sweep`

- **What it does:** tests cutoffs from 5% to 50% and prints one table showing, for each cutoff, how many kicks were flagged, misses caught, false alarms, precision and accuracy. It also prints the highest P(missed) the model gave any kick.
- **Why:** shows the whole trade-off between catching misses and raising false alarms, instead of just one point.
- **Bass highlights:**

  | Cutoff | Misses caught | False alarms | Accuracy | Meaning |
  |---|---|---|---|---|
  | 50% | 0 of 26 | 0 | 81.0% | default rule; the prior wins every time |
  | 30% | 10 of 26 | 9 | 81.8% | best balance; the only cutoff that beats "always made" while catching misses |
  | 15–20% | 19 of 26 | 40 | 65.7% | identical to the 50/50-priors test |

- **Why the 15–20% rows match 50/50 priors:** with equal priors, a miss is predicted when the pushes multiply to more than 1. That's the same as P(missed) rising above the base miss rate (19%). In plain English, both rules mean "flag any kick that looks riskier than an average Bass kick." **Changing the prior and changing the cutoff are two ways of doing the same thing.**
- **Why the table jumps instead of changing smoothly:** there are only 3 × 2 × 2 = 12 kinds of kick, and every kick of the same kind gets the same probability. A whole group is flagged or un-flagged at once.

#### `python naive_bayes_kicks.py --weights`

- **What it does:** for every group, prints the counts, both likelihoods, the **push** (missed ÷ made), its log, and its effect in words.
- **The math:** the odds form and the weighted-sum form from Section 5.
- **Why:** shows how much each feature actually matters.
- **Bass result:**

  | Feature | Strongest push | Verdict |
  |---|---|---|
  | Distance | under 40 yd: ×2.38 toward made; 40–49 yd: ×2.05 toward missed | strongest feature |
  | Wind | 10+ mph: ×1.39 toward missed | moderate |
  | Temperature | about ×1.0 either way | almost no effect |

  The riskiest kick (40–49 yd, windy, cold) has pushes multiplying to about 2.94, below the 4.27 needed. That's why the default rule never predicts a miss.

### Using the whole league

#### `--league` (add it to any command above)

- **What it does:** uses every kicker's outdoor attempts from 2020–2025, saved in `league_kicks.csv`, instead of only Bass's.
- **Why:** far more data, with thousands of kicks and hundreds of misses, so the percentages are much more reliable.
- **Examples:**
  ```
  python naive_bayes_kicks.py --league --weights
  python naive_bayes_kicks.py --league --evaluate --equal-priors
  python naive_bayes_kicks.py --league --sweep
  ```

#### `--league --test-kicker T.Bass` (with `--evaluate` or `--sweep`)

- **What it does:** builds all the counts from every *other* kicker, then tests the model on Bass's kicks only.
- **Why:** this is a true "train on one group, use on another" test. The league misses more often than Bass, so the model starts with the wrong prior for him. That's the project direction **"changes in class proportions between training and use."**
- **Examples:**
  ```
  python naive_bayes_kicks.py --league --test-kicker T.Bass --evaluate
  python naive_bayes_kicks.py --league --test-kicker T.Bass --sweep
  ```

### Other options

| Option | What it changes | Why |
|---|---|---|
| `--smoothing` | Adds 1 to every count (Section 5) | Prevents one empty group from making a score 0. Matters most with small samples. |
| `--drop-blocked` | Leaves blocked kicks out instead of counting them as misses | Blocks are usually the line's fault, not the kicker's. Try both and compare. |
| `--equal-priors` | Also shows the 50/50-prior result | Isolates the effect of the prior. |
| `--threshold X` | Predicts "missed" above X instead of 0.5 | Models a miss being costlier than a false alarm. |

### The viewer window

```
python bass_kicks_gui.py
```

- **What it shows:** every Bass attempt in a table, with season, week, date, opponent, quarter, clock, score difference, distance, result, wind, temperature and roof.
- **How to use it:** click a column header to sort by it. Filter by season, result, distance range and outdoor-only. The summary line shows makes, attempts, percentage and longest make for whatever is filtered.
- **Why:** for exploring the data and finding examples. It doesn't run the classifier.

---

## 7. How to read the results

### Confusion matrix

|  | Predicted made | Predicted missed |
|---|---|---|
| **Actually made** | correct | false alarm |
| **Actually missed** | missed warning | correct catch |

### Measures

| Measure | Formula | Plain English |
|---|---|---|
| Accuracy | correct ÷ all kicks | Share of all predictions that were right |
| Recall | misses caught ÷ actual misses | Share of real misses the model saw coming |
| Precision | misses caught ÷ kicks flagged | When the model says "miss," how often it's right |
| Base rate | actual misses ÷ all kicks | What precision would be if you flagged kicks at random (19% for Bass) |

**Why accuracy alone is misleading:** misses are rare, so a "model" that always says "made" already scores 81% for Bass while catching zero misses. Always compare against that, and look at recall and precision.

---

## 8. Assumptions and limitations

- **Independent features:** the "naive" assumption, that within makes (and within misses), distance, wind and temperature are unrelated. In reality they may be linked. For example, coaches may avoid long kicks in strong wind. Linked features get partly double-counted.
- **Grouping:** where the group lines fall (40 yd, 50 yd, 10 mph, 40°F) affects the results.
- **Weather is per game:** wind and temperature are one number per game, not the conditions at the moment of the kick. Wind also has no direction, so a headwind and a tailwind look the same.
- **Small sample for Bass:** only 26 misses. One or two kicks can noticeably change the results.
- **Coach selection:** coaches decide which kicks to attempt, so the attempts aren't a random sample of all possible kicks.
- **Outdoor only:** 41 of Bass's 178 attempts were dropped because they had no weather data.
- **Choosing the cutoff:** picking the best-looking cutoff after seeing the results flatters the model. A stricter test chooses the cutoff on some seasons and checks it on another.

---

## 9. Troubleshooting

| Problem | Cause | Fix |
|---|---|---|
| `pip` is "not recognized" | The environment isn't activated, or it was created with uv, which has no pip | Activate it (Step 4), or follow "Alternative: setting up with uv." |
| "running scripts is disabled on this system" | PowerShell blocks `Activate.ps1` by default | Run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once. |
| `requirements.txt` is hundreds of lines long | It was made with `uv export` | Replace it with the two-line version: `pandas>=2.0` and `pyside6>=6.5`. |
| `Unable to find a usable engine; tried using: 'pyarrow', 'fastparquet'` | The code is reading Parquet files | These scripts read CSV, so you shouldn't see this. If an older script does, switch it to the CSV download. |
| `An Application Control policy has blocked this file` | Windows is blocking a package's DLL files | Use the CSV versions (these scripts already do). For the viewer, if PySide6 is blocked, ask for a version that uses tkinter, which comes built into Python. |
| Only around 34 kicks load | An old `bass_kicks.csv` with only one season | Delete `bass_kicks.csv` and run again to re-download. |
| `HTTP Error 404` for a season | That season's file isn't published yet | Remove that year from `SEASONS` or `LEAGUE_SEASONS`. |
| `uv export` says there's no `pyproject.toml` | The terminal isn't in the project folder | Run `Get-Location` to see where you are, then `cd` into the folder that contains `pyproject.toml`. |
| The CSV appears in the wrong folder | The scripts save to whatever folder the terminal is in | `cd src` before running. |
