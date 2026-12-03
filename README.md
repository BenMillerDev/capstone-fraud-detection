# Card Fraud Detection Under a Review Budget
 
DSCI 598 Capstone · Maryville University · Ben Miller
 
For my capstone I'm building a fraud detection model using real e-commerce transactions from Vesta, a payment company. Fraud teams usually can't review every transaction, so they focus on the ones that look the riskiest. I want to find out how much fraud a model can catch when analysts only review a small share of transactions, and have the model explain why it flagged each one.
 
**[DSCI 598 Final Report](DSCI%20598%20Final%20Report.docx)** · **[Results page](https://benmillerdev.github.io/capstone-fraud-detection/week-8/results/)** · [Week 8 README](week-8/README.md)
 
## TL;DR
 
- **Data:** 590,540 labeled card transactions from Vesta. Only about 3.5% of them are fraud, and most of the 430+ columns are anonymized.
- **Models I compared:** logistic regression, a decision tree, a random forest and LightGBM, each tuned with random search on time-ordered folds, since a fraud model will always be scoring future data. LightGBM was the best every week, so I spent Week 6 improving its features.
- **Final model:** LightGBM with Week 5's categorical levels plus frequency encoding and customer history features. It scores every transaction. On the 118,108 most recent transactions, which I held out and scored once, it reached an AUC of **0.9205** and a PR-AUC of 0.5653. It scored **0.9154** on Kaggle's hidden test set.
- **What that means for a fraud team:** reviewing the top 2% of transactions by score catches **42%** of all fraud, and 72% of the reviewed transactions really are fraud. That's almost the best balance of precision and recall the model can reach, so 2% is the review budget I recommend.
- **Where it falls short:** fraud with product type W is almost 45% of the held-out fraud, but the model catches only 13% of it at 2%. Product W never comes with device or identity data, so it needs its own handling.
- **Explanations:** SHAP values show what drives each score, and Gemini turns them into a short note for an analyst. Every note is checked automatically against the facts it was given, and all 12 example notes passed every check.
## How to review this repo
 
Each week of the project has its own folder. Start with that week's README, which says what the week's goals were, which notebooks to read and in what order, and what the results were. The notebooks are saved with their outputs, so nothing needs to be rerun to see the results.
 
| Week | Focus | Start here |
|---|---|---|
| 3 | Exploring the data, technical challenges and baseline models | [`week-3/README.md`](week-3/README.md) |
| 4 | Tuning four model types on numerical features and the first Kaggle submission | [`week-4/README.md`](week-4/README.md) |
| 5 | Testing which categorical levels are predictive, then retuning all four model types with them | [`week-5/README.md`](week-5/README.md) |
| 6 | Frequency encoding and customer history features, then a one-time evaluation of the final model on held-out data | [`week-6/README.md`](week-6/README.md) |
| 7 | Standard evaluation on every held-out transaction, SHAP explanations, error analysis and analyst notes written by Gemini | [`week-7/README.md`](week-7/README.md) |
| 8 | Two final checks, the results page and the final report | [`week-8/README.md`](week-8/README.md) |
 
If you only have a few minutes, the [final report](DSCI%20598%20Final%20Report.docx) tells the whole story and links to the notebook behind each result, and the [results page](https://benmillerdev.github.io/capstone-fraud-detection/week-8/results/) has interactive charts of the model comparison, the review budgets, the blind spot and the analyst notes. The Results table below summarizes every week in one place.
 
## The problem
 
Fraud is rare in this data, so a model that predicts "not fraud" for every transaction would be 96.5% accurate without catching any fraud at all. Accuracy doesn't tell us much here.
 
The model gives **every** transaction a fraud score, and a threshold turns those scores into decisions: transactions scored above it are flagged. In practice, the threshold depends on how many transactions a fraud team can check by hand, which I call the **review budget**. Reviewing the top 1% of transactions by score is the same as choosing the threshold that flags 1%.
 
I'm measuring the model in four ways:
- **ROC AUC and PR-AUC**, which measure how well the model ranks all transactions, fraud above legitimate, across every possible threshold.
- **Precision, recall and F1** at specific thresholds, including the default 0.5.
- **Fraud caught at a review budget**, meaning the share of all fraud found if analysts review the top 1%, 2% or 5% of transactions.
- **False alarms**, meaning how many legitimate customers get flagged along the way.
## Data
 
The data comes from the [IEEE-CIS Fraud Detection dataset](https://www.kaggle.com/competitions/ieee-fraud-detection/data), which Vesta and the IEEE Computational Intelligence Society released in 2019.
 
| File | What it holds |
|---|---|
| `train_transaction.csv` / `test_transaction.csv` | Every transaction, with the amount, product, card, address, email domain, and hundreds of anonymized count (C), time-delta (D), match (M) and Vesta-engineered (V) columns |
| `train_identity.csv` / `test_identity.csv` | Device and network details, which only some transactions have |
 
The test transactions all happen after the training period, and their labels are hidden.
 
I haven't included the data in this repo because Kaggle's competition rules don't allow redistributing it. The notebooks read it directly from Kaggle.
 
## Approach
 
1. **Explore the data** and identify the technical challenges, like the size of the data, how rare fraud is, the time gap between train and test, partial identity data, missing values and redundant anonymized columns.
2. **Build baseline models.** I started with logistic regression as a simple floor and LightGBM on every column. Both are validated on the most recent 20% of training transactions.
3. **Tune models on numerical features only.** I drop redundant V columns, then tune logistic regression, a decision tree, a random forest and LightGBM with cross-validation on time-ordered folds, and submit the best one.
4. **Add categorical features.** I use chi-square tests to find which levels of each categorical column are most predictive, keep only those, and repeat the same four-model tuning.
5. **Engineer card and customer features.** I add frequency encoding for columns with a lot of unique values, and approximate a customer from the card, billing region and account start day to describe each customer's earlier transactions. Each change is tested on its own with LightGBM.
6. **Evaluate the final model once on held-out data.** The most recent 20% of training transactions is set aside, and the final model is scored on it once with every metric, simple baselines, confusion matrices and a check for change over time.
7. **Explain the model and its mistakes.** I report the standard results on every held-out transaction, use SHAP values to show what drives each score, find which kinds of fraud the model misses, and have Gemini turn each explanation into a short note for an analyst, with automatic checks on every note.
8. **Check the findings and present them.** Two last checks on the saved held-out scores, then a results page built from the saved results and the LLM cache, and a final report.
## Decisions
 
- **Category codes stored as numbers count as categorical.** Columns like `card1`–`card6`, `addr1`, `addr2` and `id_12`–`id_38` contain numbers, but the numbers are codes for a card, a billing region or a browser, not measurements. I'm holding them back from the numerical-only models and adding them in the categorical step.
- **Tuning uses the full training set.** Every setting is scored on all 590,540 training transactions instead of a sample. It's slower (the Week 4 tuning notebook took about 80 minutes on Kaggle), but for an 8-week project I'd rather be thorough. The only sample is the 100,000 rows used to measure V-column correlations, which is a feature selection step.
- **Categorical levels are chosen inside each fold.** The tests that pick which categorical levels to keep run on each fold's training rows only, so the validation rows never help choose the features they're scored on.
- **The most recent 20% of training data is the final test set.** From Week 6 on, every decision uses the first three folds only, and the fourth fold is used once to score the final model. Kaggle's test labels are hidden, so its score is a secondary check. Weeks 4 and 5 tuned on all four folds, so Week 6's held-out number is the cleanest in the project.
- **New features only use the past.** Frequency counts come from training rows only, and customer history only uses each customer's earlier transactions, with no labels.
- **The LLM only rewrites facts it's given.** Gemini gets a transaction's score, decision and top SHAP reasons, never whether it was really fraud, and every note is checked automatically against those facts.
## Progress
 
| Week | Work | Notebook |
|---|---|---|
| 3 | Exploratory analysis and technical challenges | [`bm-fraud-detection-exploratory.ipynb`](week-3/bm-fraud-detection-exploratory.ipynb) |
| 3 | Logistic regression and LightGBM baselines with time-based validation | [`bm-fraud-baseline-models.ipynb`](week-3/bm-fraud-baseline-models.ipynb) |
| 4 | Logistic regression, decision tree, random forest and LightGBM tuned on numerical features with time-ordered cross-validation | [`bm-fraud-numeric-tuning.ipynb`](week-4/bm-fraud-numeric-tuning.ipynb) |
| 4 | Submission from the best numerical-feature model | [`bm-fraud-numeric-submission.ipynb`](week-4/bm-fraud-numeric-submission.ipynb) |
| 5 | Chi-square tests to find the predictive levels of each categorical column | [`bm-fraud-categorical-tests.ipynb`](week-5/bm-fraud-categorical-tests.ipynb) |
| 5 | The four model types retuned on numerical features plus the kept levels | [`bm-fraud-categorical-tuning.ipynb`](week-5/bm-fraud-categorical-tuning.ipynb) |
| 5 | Submission from the best model with categorical levels | [`bm-fraud-categorical-submission.ipynb`](week-5/bm-fraud-categorical-submission.ipynb) |
| 6 | Frequency encoding, customer history, class weighting and a small retune, tested on folds 1–3 | [`bm-fraud-feature-experiments.ipynb`](week-6/bm-fraud-feature-experiments.ipynb) |
| 6 | One-time held-out evaluation of the final model, then the Kaggle submission | [`bm-fraud-final-evaluation.ipynb`](week-6/bm-fraud-final-evaluation.ipynb) |
| 7 | Standard evaluation on every held-out transaction, SHAP explanations and error analysis | [`bm-fraud-explanations.ipynb`](week-7/bm-fraud-explanations.ipynb) |
| 7 | Analyst notes written by Gemini from the SHAP explanations, with automatic checks | [`bm-fraud-llm-explanations.ipynb`](week-7/bm-fraud-llm-explanations.ipynb) |
| 8 | Whether the blind-spot groups overlap, and whether earlier fraud on the same account inflates the results | [`bm-fraud-final-checks.ipynb`](week-8/bm-fraud-final-checks.ipynb) |
| 8 | Results page generated from the saved results and the LLM cache | [`build_results_page.py`](week-8/results/build_results_page.py) |
 
## Results
 
Week 3 used a single split on the most recent 20% of training data. The last fold in Weeks 4 and 5 and the held-out set in Week 6 use that same split, so the "last-20% AUC" column compares directly across weeks.
 
| Week | Model | Features | Last-20% AUC | Fraud caught reviewing top 1% | Kaggle private / public |
|---|---|---|---|---|---|
| 3 | Logistic regression | 17 numerical columns | 0.7787 | not measured | not submitted |
| 3 | LightGBM | All 432 columns | 0.9227 | not measured | not submitted |
| 4 | Logistic regression, tuned | 272 numerical columns | 0.8216 | 15.9% | not submitted |
| 4 | Decision tree, tuned | 272 numerical columns | 0.8377 | 18.5% | not submitted |
| 4 | Random forest, tuned | 272 numerical columns | 0.8664 | 23.4% | not submitted |
| 4 | LightGBM, tuned | 272 numerical columns | 0.8960 | 24.4% | 0.8936 / 0.9115 |
| 5 | Logistic regression, tuned | 272 numerical + 301 categorical levels | 0.8371 | 17.6% | not submitted |
| 5 | Decision tree, tuned | 272 numerical + 301 categorical levels | 0.8354 | 19.3% | not submitted |
| 5 | Random forest, tuned | 272 numerical + 301 categorical levels | 0.8857 | 23.6% | not submitted |
| 5 | LightGBM, tuned | 272 numerical + 301 categorical levels | 0.9126 | 24.7% | 0.9086 / 0.9326 |
| 6 | LightGBM, final model (held out) | Week 5's features + 7 frequency + 4 customer history | **0.9205** | 26.1% | **0.9154 / 0.9381** |
 
The fraud-caught column for Weeks 4 and 5 is the average across the four time-ordered folds; Week 6's is on the held-out set alone. Since fraud is 3.4–4.0% of each fold, reviewing the top 1% of transactions can catch at most about 25–29% of the fraud. LightGBM is close to that ceiling every week, and about nine of every ten transactions it puts in the top 1% are fraud.
 
Holding back the categorical-style columns in Week 4 cost about 0.027 AUC compared with Week 3. Adding the kept categorical levels in Week 5 won back about 60% of that, and Week 6's frequency encoding closed most of the rest. The final model is within 0.0022 of Week 3's all-column baseline, and its private Kaggle score rose from 0.8936 in Week 4 to 0.9154.
 
The final model's results at each review budget on the held-out set:
 
| Review budget | Fraud caught | Precision | Legitimate customers flagged |
|---|---|---|---|
| Top 1% | 26.1% | 89.8% | 121 |
| Top 2% | 42.1% | 72.4% | 653 |
| Top 5% | 60.7% | 41.7% | 3,441 |
 
Each extra review catches less fraud. Going from 1% to 2% adds 649 fraud cases for 1,181 more reviews (55% of them fraud), while going from 2% to 5% adds 755 for 3,543 more (21%). For comparison, always predicting "not fraud" is 96.6% accurate but catches nothing, and a random 1% review catches 1.0% of fraud. The [Week 6 README](week-6/README.md) has the full evaluation.
 
Week 7 added the standard view on all 118,108 held-out transactions. At the default 0.5 threshold, the model flags 1.5% of transactions with 82.9% precision and 35.9% recall. The best balance of precision and recall (F1 0.536) flags 2.2%, almost the same as a 2% review budget (F1 0.532). The model's main blind spot is fraud without device or identity details. Product type W makes up 45% of the fraud, but the model catches only 1.9% of it at a 1% budget and 13% at 2%. The [Week 7 README](week-7/README.md) has the SHAP explanations, the full error analysis and the analyst notes.
 
Week 8's checks narrowed that down. The three blind-spot groups from Week 7 turned out to be one group: every product W fraud case has no identity data, and 98% of the fraud with no identity data is product W. At a 2% budget the model catches 13.0% of product W fraud and 65.4% of the other fraud. The second check looked at whether the model was getting credit for recognizing accounts that already had fraud, since Vesta labels later transactions on a charged-back account as fraud too. About 24% of the held-out fraud comes from those customers, but taking them out raises the AUC to 0.9238 and the catch rate at 2% to 44.6%, so the results aren't inflated by them. The [Week 8 README](week-8/README.md) has both checks.
 
| Final check | Result |
|---|---|
| Product W fraud with no identity data | 1,810 of 1,810 (100%) |
| Catch rate at 2%: product W / everything else | 13.0% / 65.4% |
| Held-out fraud from customers who had fraud in training | 962 of 4,064 (23.7%) |
| AUC and catch rate at 2% without those customers | 0.9238 / 44.6% (all held-out: 0.9205 / 42.1%) |
 
## Running the notebooks
 
I run the notebooks on Kaggle because it attaches the dataset directly and gives about 30 GB of RAM, which helps since the merged data takes up several GB in memory.
 
1. On Kaggle, create a new notebook and choose **File → Import Notebook**.
2. Click **Add Input** and add the *IEEE-CIS Fraud Detection* competition. You'll need to accept its rules first.
3. Run all cells. The code reads the data from `/kaggle/input/competitions/ieee-fraud-detection`. For the longer notebooks, use **Save & Run All** instead: Week 4's tuning runs for about 80 minutes, Week 5's for about two hours, and Week 6's experiments for about an hour.
4. To submit to Kaggle, open the saved version's **Output** tab and choose `submission.csv`. Week 6's evaluation notebook writes several CSVs, so make sure to pick the right one.
5. The Week 7 LLM notebook needs three more things: the saved `bm-fraud-explanations` notebook added as an input (**Add Input → Your Work**), a Kaggle secret named `GEMINI_API_KEY`, and **Internet** turned on. Without a key, it reuses the saved notes in `llm_notes_cache.json` or falls back to a template.
6. The Week 8 final-checks notebook only needs the saved `bm-fraud-final-evaluation` notebook added as an input, for its held-out predictions.
7. The results page doesn't need Kaggle. From the repo folder, run `python week-8/results/build_results_page.py` (it only uses the Python standard library) to rebuild `week-8/results/index.html` from the saved results, then open that file in a browser.
## Repository contents
 
```
capstone-fraud-detection/
├── README.md                               project overview and results across all weeks
├── week-3/
│   ├── README.md                           Week 3 goals, findings and results
│   ├── bm-fraud-detection-exploratory.ipynb
│   └── bm-fraud-baseline-models.ipynb
├── week-4/
│   ├── README.md                           Week 4 goals, decisions and results
│   ├── bm-fraud-numeric-tuning.ipynb
│   ├── bm-fraud-numeric-submission.ipynb
│   └── tuning-results/                     every setting each model tried, with its scores
│       ├── tuning_logistic_regression.csv
│       ├── tuning_decision_tree.csv
│       ├── tuning_random_forest.csv
│       └── tuning_lightgbm.csv
├── week-5/
│   ├── README.md                           Week 5 goals, decisions and results
│   ├── bm-fraud-categorical-tests.ipynb
│   ├── bm-fraud-categorical-tuning.ipynb
│   ├── bm-fraud-categorical-submission.ipynb
│   └── tuning-results/                     every setting each model tried, with its scores
│       ├── tuning_logistic_regression.csv
│       ├── tuning_decision_tree.csv
│       ├── tuning_random_forest.csv
│       └── tuning_lightgbm.csv
├── week-6/
│   ├── README.md                           Week 6 goals, decisions and results
│   ├── bm-fraud-feature-experiments.ipynb
│   ├── bm-fraud-final-evaluation.ipynb
│   └── results/                            experiment scores and every held-out result
│       ├── week6_experiments.csv
│       ├── final_held_out_metrics.csv
│       ├── final_confusion_by_budget.csv
│       ├── final_review_budget_curve.csv
│       ├── final_auc_by_week.csv
│       ├── final_feature_importance.csv
│       └── final_held_out_predictions.csv
├── week-7/
│   ├── README.md                           Week 7 goals, explanations, error analysis and analyst notes
│   ├── bm-fraud-explanations.ipynb
│   ├── bm-fraud-llm-explanations.ipynb
│   └── results/                            evaluation tables, SHAP importance, error analysis and the notes
│       ├── full_data_results.csv
│       ├── shap_importance.csv
│       ├── shap_importance_by_group.csv
│       ├── error_analysis.csv
│       ├── shap_examples.json
│       ├── analyst_notes_v1.csv
│       ├── analyst_notes.csv
│       └── llm_notes_cache.json
└── week-8/
    ├── README.md                           Week 8 goals, final checks, results page and final report
    ├── bm-fraud-final-checks.ipynb
    └── results/                            the final checks and the results page
        ├── final_checks_blind_spot_overlap.csv
        ├── final_checks_label_propagation.csv
        ├── build_results_page.py
        ├── results_template.html
        └── index.html
```
 
- `week-3/bm-fraud-detection-exploratory.ipynb` loads and merges the data, then looks at class balance, train vs. test over time, transaction amounts, categories, identity coverage, missing values and V-column redundancy. It ends with a table of the technical challenges I found.
- `week-3/bm-fraud-baseline-models.ipynb` encodes the text columns, sets up the time-based validation split, trains both baselines, shows feature importance and writes an optional Kaggle submission file.
- `week-4/bm-fraud-numeric-tuning.ipynb` builds the numerical feature set, drops redundant V columns, and tunes all four model types on time-ordered folds, scoring each setting by AUC and fraud caught reviewing the top 1%. It ends by printing the best model and settings.
- `week-4/bm-fraud-numeric-submission.ipynb` trains that best model on all of the training data and writes the Kaggle submission file.
- `week-4/tuning-results/` holds one CSV per model type with every setting tried and its scores. These back up the Week 4 numbers in the Results table.
- `week-5/bm-fraud-categorical-tests.ipynb` runs chi-square tests on every level of the 49 categorical columns, keeps the ones that are significant and have a much higher or lower fraud rate, and checks how well they carry over to the test transactions.
- `week-5/bm-fraud-categorical-tuning.ipynb` repeats those tests inside each fold and retunes all four model types on the numerical features plus the kept levels.
- `week-5/bm-fraud-categorical-submission.ipynb` trains the best model on all of the training data and writes the Kaggle submission.
- `week-5/tuning-results/` backs up the Week 5 numbers in the Results table.
- `week-6/bm-fraud-feature-experiments.ipynb` builds the frequency encoding and customer history features and runs ten LightGBM experiments on folds 1–3 to choose the final model.
- `week-6/bm-fraud-final-evaluation.ipynb` scores the final model once on the held-out fold with every metric, the baselines, confusion matrices, the review budget curve and AUC by week, then writes the Kaggle submission.
- `week-6/results/` backs up the Week 6 numbers, and its held-out predictions are the starting point for Week 7's error analysis.
- `week-7/bm-fraud-explanations.ipynb` retrains the final model, reports precision, recall and F1 on every held-out transaction, explains the scores with SHAP values, finds which fraud the model misses, and saves 12 example transactions.
- `week-7/bm-fraud-llm-explanations.ipynb` has Gemini write a short analyst note for each example, checks every note automatically, and compares two versions of the prompt.
- `week-7/results/` backs up the Week 7 numbers and holds both versions of the notes.
- `week-8/bm-fraud-final-checks.ipynb` uses the saved held-out scores to check how much the blind-spot groups overlap and how much of the held-out fraud comes from customers who already had fraud. Nothing is retrained.
- `week-8/results/build_results_page.py` reads the saved results from Weeks 3–8 and the Week 7 LLM cache and fills `results_template.html`, writing `index.html`. The page is a single file with the data built in, so it works on GitHub Pages or opened straight from the folder.
## AI assistance
 
I used Claude (Anthropic) to help draft the notebook code, the results page, the final report and the READMEs. All of the results come from my own runs on Kaggle, and the results page only shows numbers read from the saved result files. Separately, the Week 7 analyst notes are written by Google's Gemini model as part of the project itself.
 
## Sources
 
- [Kaggle: IEEE-CIS Fraud Detection](https://www.kaggle.com/competitions/ieee-fraud-detection)
- [NVIDIA Developer Blog: Leveraging Machine Learning to Detect Fraud](https://developer.nvidia.com/blog/leveraging-machine-learning-to-detect-fraud-tips-to-developing-a-winning-kaggle-solution) (dataset size, fraud rate and the first-place team's techniques)
- [Kaggle discussion: Data Description (Details and Discussion)](https://www.kaggle.com/competitions/ieee-fraud-detection/discussion/101203) (Vesta's description of the anonymized column families and how fraud was labeled)
- [Lundberg and Lee, A Unified Approach to Interpreting Model Predictions (2017)](https://arxiv.org/abs/1705.07874) (SHAP values)
 