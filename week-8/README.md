# Week 8: Final Checks, Results Page and Final Report
 
**[DSCI 598 Final Report](../DSCI%20598%20Final%20Report.docx)** · **[Results page](https://benmillerdev.github.io/capstone-fraud-detection/week-8/results/)**
 
## This week's goals
 
- Run two last checks on the findings from Week 7 before writing them up.
- Build a results page that presents the model comparison, the review budget results, the blind spot and the Gemini analyst notes, using only the saved result files and the LLM cache.
- Write the final report, which tells the whole story and links back to the notebook behind each result.
The model doesn't change this week. Everything here uses the final model's saved scores for the 118,108 held-out transactions from Week 6.
 
## What to read, in order
 
1. **The [final report](../DSCI%20598%20Final%20Report.docx)** covers the problem, the data, every model I compared and why I chose LightGBM, the held-out results, the explanations, the checks below and my recommendations.
2. **The [results page](https://benmillerdev.github.io/capstone-fraud-detection/week-8/results/)** has interactive versions of the main results. Hovering over the charts shows the exact numbers, and the analyst notes section lets you read each Gemini note next to the facts it was given and then reveal whether the transaction was really fraud.
3. **[`bm-fraud-final-checks.ipynb`](bm-fraud-final-checks.ipynb)** runs the two checks. It's saved with its outputs.
## How I chose the final model
 
Every model type was tuned with random search and scored on the same four time-ordered folds, so each one was always validated on transactions that came after the ones it trained on. These are the best settings for each model type, by mean AUC across the folds:
 
| Model | Week 4: numerical features | Week 5: + categorical levels |
|---|---|---|
| Logistic regression | 0.8317 | 0.8447 |
| Decision tree | 0.8351 | 0.8391 |
| Random forest | 0.8691 | 0.8824 |
| **LightGBM** | **0.8926** | **0.9071** |
 
LightGBM came out on top both weeks, and it also caught the most fraud in the top 1%. So in Week 6 I only tested feature changes with LightGBM, on folds 1–3, and kept fold 4 held out. Frequency encoding helped the most, customer history helped a little when added on top of it, and class weighting made things worse. A small retune of the combined features gave the final model, which reached an AUC of 0.9146 on folds 1–3 and 0.9205 on the held-out fold. The results page and the report both show every model and experiment.
 
## Check 1: is the blind spot one group or three?
 
Week 7 found that the model rarely catches three kinds of fraud: product type W, fraud with no identity data, and fraud with no device type. The three groups were almost the same size, so I wanted to know how much they overlap.
 
They're the same group. All 1,810 product W fraud cases have no identity data, 1,810 of the 1,845 no-identity fraud cases (98.1%) are product W, and every no-identity fraud case also has no device type.
 
| Held-out fraud | Fraud cases | Share of fraud | Caught reviewing the top 2% |
|---|---|---|---|
| Other products, with identity data | 2,219 | 54.6% | 65.4% |
| Product W (never has identity data) | 1,810 | 44.5% | 13.0% |
| Other products, no identity data | 35 | 0.9% | 62.9% |
 
The 35 cases from other products without identity data were caught almost as often as the rest, but there are too few of them to say for sure whether the missing identity data is the problem or something about product W itself. Either way, product W is where the model needs help.
 
## Check 2: does earlier fraud on the same account inflate the results?
 
Vesta labeled a transaction as fraud when it was linked to a card with a reported chargeback, including later transactions on the same account. That means some held-out fraud comes from customers who already had fraud in the training data, and the model could be catching those because it recognizes the customer rather than the fraud. I matched each held-out transaction to its approximate customer from Week 6 (card, billing region and account start day) and checked whether that customer had any fraud in the first 80% of the data.
 
| Group | Transactions | Fraud cases | Fraud rate | Caught reviewing the top 2% | AUC within the group |
|---|---|---|---|---|---|
| No earlier fraud | 115,818 | 3,083 | 2.7% | 44.8% | 0.9241 |
| Customer had fraud in training | 1,957 | 962 | 49.2% | 33.8% | 0.8557 |
| No customer ID | 333 | 19 | 5.7% | 21.1% | 0.8289 |
 
About a quarter of the held-out fraud (23.7%) comes from customers who already had fraud, but the model actually catches less of it than the rest. Without those customers, the AUC goes from 0.9205 to 0.9238 and the catch rate at 2% goes from 42.1% to 44.6%. So the results aren't inflated by label propagation.
 
I think the more interesting part is that almost half of those customers' transactions are fraud, and the model isn't fully using that. A feature built from past chargebacks, using only fraud that was confirmed before each transaction, would be a natural next step.
 
## The results page
 
The page is one HTML file with the data built in, so it works on GitHub Pages or opened straight from the folder. `build_results_page.py` reads the saved results from Weeks 3–8 and fills `results_template.html` with them, so every number on the page comes from a result file and nothing is typed in by hand. The analyst notes come from `week-7/results/llm_notes_cache.json`, and the script checks that they match `analyst_notes.csv` before building.
 
The page has these sections:
 
- **Headline numbers** for the final model on the held-out data.
- **Model comparison**, with every model type from Weeks 3–6 and the Week 6 feature experiments.
- **Review budgets**, a curve of fraud caught at every budget from 0.5% to 10%, and the standard results at the default 0.5 threshold, the best F1 and the 1%, 2% and 5% budgets.
- **Blind spot**, the catch rate for each group of fraud.
- **Checks**, the results of this week's two checks.
- **What drives the scores**, the SHAP importance by feature group and the top 10 features.
- **Analyst notes**, all 12 example transactions with the Gemini note, the facts it was given, the result of each automatic check, and a button to reveal whether it was really fraud. You can switch between version 2 of the prompt, version 1 and the template fallback to see what changed.
To rebuild it after changing a result file, run this from the repo folder:
 
```
python week-8/results/build_results_page.py
```
 
## Results files
 
| File | What it holds |
|---|---|
| [`final_checks_blind_spot_overlap.csv`](results/final_checks_blind_spot_overlap.csv) | Fraud cases and catch rate at 2% for each combination of product W and identity data |
| [`final_checks_label_propagation.csv`](results/final_checks_label_propagation.csv) | Transactions, fraud rate, catch rate and AUC for customers with and without earlier fraud |
| [`build_results_page.py`](results/build_results_page.py) | Reads the saved results and the LLM cache and writes the page |
| [`results_template.html`](results/results_template.html) | The page layout, charts and styles |
| [`index.html`](results/index.html) | The generated page |
 
## Recommendations
 
- **Review the top 2% of transactions.** It catches 42% of all fraud, and 72% of the reviewed transactions are fraud. That's almost the best balance of precision and recall, and going to 5% adds a lot more false alarms for each extra fraud case caught.
- **Handle product W separately.** It's almost half the fraud and the model catches 13% of it. A separate model or a separate review queue for product W, with features that don't depend on device or identity data, would be my first step.
- **Retrain regularly.** The AUC stayed between 0.91 and 0.93 across the six weeks of held-out data, but Kaggle's test set, which comes after it, scored a little lower (0.9154). Fraud patterns change, so the model should be retrained on recent transactions on a regular schedule.
 