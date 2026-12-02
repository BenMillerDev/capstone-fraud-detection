# Week 7: Explaining the Model and Writing Analyst Notes with an LLM

## This week's goals

- Report the standard classification results for the final model on **every** held-out transaction, not just the ones inside a review budget.
- Explain what drives the model's fraud scores, overall and for single transactions, using SHAP values.
- Find out which kinds of fraud the model misses.
- Turn each explanation into a short note a fraud analyst could read, written by an LLM (Gemini), and check those notes for accuracy.

The model itself doesn't change this week. It's the Week 6 final model, retrained on the same rows, and it gives the same held-out AUC (0.9205).

## Two terms used below

- **Threshold:** the score above which a transaction is flagged as fraud.
- **Review budget:** the share of transactions a fraud team checks by hand, such as the 1% with the highest scores. Choosing a review budget is the same as choosing a threshold.

## What to read, in order

1. **[`bm-fraud-explanations.ipynb`](bm-fraud-explanations.ipynb)** retrains the final model and covers:
   - the standard evaluation on all 118,108 held-out transactions;
   - SHAP explanations;
   - the error analysis;
   - 12 example transactions saved for the notes.
2. **[`bm-fraud-llm-explanations.ipynb`](bm-fraud-llm-explanations.ipynb)** sends each example's facts to Gemini, checks every note automatically, and compares version 1 of the prompt with version 2.
3. **[`results/`](results/)** has every number behind this README.

Both notebooks are saved with their outputs.

## Results files

| File | What it holds |
|---|---|
| [`full_data_results.csv`](results/full_data_results.csv) | Confusion matrix counts, precision, recall, F1 and accuracy at the default threshold, at each review budget and at the best-F1 threshold |
| [`shap_importance.csv`](results/shap_importance.csv) | Every feature's average SHAP value over 10,000 held-out transactions |
| [`shap_importance_by_group.csv`](results/shap_importance_by_group.csv) | The same importance, grouped by where each feature came from |
| [`error_analysis.csv`](results/error_analysis.csv) | Fraud cases, fraud caught and catch rate by amount, product type, card network, card type, device type, identity data and customer history, at 1% and 2% review budgets |
| [`shap_examples.json`](results/shap_examples.json) | The 12 example transactions with the features that raised and lowered each score, their values and typical values |
| [`analyst_notes_v1.csv`](results/analyst_notes_v1.csv) | Gemini's notes from the first version of the prompt |
| [`analyst_notes.csv`](results/analyst_notes.csv) | Gemini's notes from version 2, the final version, with every check result |
| [`llm_notes_cache.json`](results/llm_notes_cache.json) | The saved version 2 Gemini responses, so the notebook can rerun without an API key |

## 1. Standard evaluation on every held-out transaction

The model gives every one of the 118,108 held-out transactions (4,064 of them fraud) a fraud score. Over all of them, the **ROC AUC is 0.9205** and the **PR-AUC is 0.5653**. This table shows the same model at different thresholds:

| Decision rule | Flagged | Fraud caught | Fraud missed | False alarms | Precision | Recall | F1 | Accuracy |
|---|---|---|---|---|---|---|---|---|
| Default threshold (0.5) | 1,763 | 1,461 | 2,603 | 302 | 82.9% | 36.0% | 0.50 | 97.5% |
| Review the top 1% | 1,182 | 1,061 | 3,003 | 121 | 89.8% | 26.1% | 0.40 | 97.4% |
| Review the top 2% | 2,363 | 1,710 | 2,354 | 653 | 72.4% | 42.1% | 0.53 | 97.5% |
| Review the top 5% | 5,906 | 2,465 | 1,599 | 3,441 | 41.7% | 60.7% | 0.49 | 95.7% |
| Best F1 (found after the fact) | 2,645 | 1,799 | 2,265 | 846 | 68.0% | 44.3% | 0.54 | 97.4% |

- **A 2% review budget is almost the best balance of precision and recall.** The best F1 (0.536) flags 2.2% of transactions, and reviewing the top 2% gets 0.532. That threshold was found by looking at the held-out results, so it's an upper bound rather than a fair test result.
- **Accuracy barely changes.** It stays between 95.7% and 97.5% while recall ranges from 26% to 61%, which is why I don't use it to compare these choices.

## 2. What drives the fraud scores

SHAP values split each transaction's score into a contribution from each feature, pushing toward fraud or toward legitimate. The overall results use a random sample of 10,000 held-out transactions.

- **The top features** are the transaction amount, C13, V69, C5 and C14, followed by `card1` frequency (Week 6).
- **By group:**

| Feature group | Share of SHAP importance |
|---|---|
| V: Vesta's engineered features | 29% |
| Categorical levels (Week 5) | 26% |
| C: counts | 18% |
| D: time gaps | 10% |
| Frequency encoding (Week 6) | 7% |
| Amount and identity flag | 5% |
| Identity measurements and distances | 3% |
| Customer history (Week 6) | 2% |

The features I built in Weeks 5 and 6 account for 35% of what drives the scores.

## 3. Which fraud the model misses

The *catch rate* is the share of a group's fraud the model catches.

| Group | Fraud cases | Caught at 1% | Caught at 2% |
|---|---|---|---|
| All fraud | 4,064 | 26.1% | 42.1% |
| Product type W | 1,810 | 1.9% | 13.0% |
| Product type C | 1,617 | 48.2% | 69.7% |
| No identity data | 1,845 | 2.6% | 14.0% |
| Identity data available | 2,219 | 45.7% | 65.4% |
| Credit card | 1,761 | 32.8% | 51.7% |
| Debit card | 2,288 | 20.9% | 34.5% |
| Amount under $25 | 700 | 41.4% | 61.9% |
| Amount over $500 | 234 | 8.5% | 29.5% |

- **The model's main blind spot is fraud without device or identity details.** Product type W is the largest group of fraud, but the model catches very little of it. Fraud with no identity data and fraud with no device type look the same, and all three groups are nearly the same size, so they're probably mostly the same transactions.
- **Large amounts are caught least often,** which matters because they're the costliest fraud.

## 4. Analyst notes written by Gemini

For 12 held-out transactions (4 fraud caught, 4 fraud missed, 4 false alarms at a 1% budget), Gemini (`gemini-3.5-flash-lite`) gets a short set of facts and writes a 3–4 sentence note an analyst could read before investigating. The facts are:
- the fraud score and whether the transaction was flagged;
- the features that raised and lowered its score, with each one's value and typical value.

**Guardrails**
- Gemini never sees whether a transaction was really fraud, since an analyst wouldn't know that either.
- Every note is checked automatically:
  - numbers must come from the facts;
  - the decision must be stated correctly;
  - no claims that a transaction is or isn't fraud;
  - no value called "high" or "low" without a typical value to compare against;
  - one short paragraph.
- Responses are cached, and without an API key the notebook falls back to a template.

**Version 1 vs. version 2.** All of version 1's notes passed the automatic checks, but reading them showed problems the checks couldn't catch. I fixed them and added checks for them:

| Problem in version 1 | Fix in version 2 | Version 2 result |
|---|---|---|
| Unsupported judgments like "high values in V45" | Each feature's typical value added to the facts; only "higher or lower than typical" allowed; new check | Gone: every comparison I could verify is correct (C1 at 41 vs. a typical 1) |
| "Other" described as "a less common value", even for debit cards | Corrected wording in the facts | Gone |
| Labels like "Decision:" copied from the facts | One-paragraph rule; new check | Gone |
| A disclaimer at the end of every note | Removed from the prompt; new check | Gone |

**What the notes show**
- **The notes are accurate.** All 12 version 2 notes passed all six checks.
- **They surface real patterns.** All four false alarms were driven mainly by C1 counts above typical. In the missed fraud, a *low* C13 raised the score, so "higher than typical" doesn't always mean riskier.
- **They can't say much more than a template.** Most of the features are anonymized, so a note can say "C1 is 41 against a typical 1" but not what that means for the customer. With named features, the same approach would be much more useful.

## Kaggle notebooks

- Explanations: [Explanations Notebook](https://www.kaggle.com/code/benmillerdev/bm-fraud-explanations)
- Analyst notes: [LLM Explanations Notebook](https://www.kaggle.com/code/benmillerdev/bm-fraud-llm-explanations)
