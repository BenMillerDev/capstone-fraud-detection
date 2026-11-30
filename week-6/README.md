# Week 6: Customer Features, Frequency Encoding and a Held-Out Final Evaluation

## This week's goals

- Use card and customer identity better. Week 5's 25 kept `card1` levels only covered about 10% of transactions.
- Choose the final model using cross-validation only, then evaluate it once on data it has never seen, following the course's practical guide.
- Report the metrics that matter for a fraud team: fraud caught and precision at different review budgets, a confusion matrix, simple baselines, and a check for overfitting and change over time.

## What to read, in order

1. **[`bm-fraud-feature-experiments.ipynb`](bm-fraud-feature-experiments.ipynb)** builds the new features and runs ten experiments on folds 1–3: each feature group on its own and together, class weighting, and a small retune. It ends by printing the chosen model.
2. **[`bm-fraud-final-evaluation.ipynb`](bm-fraud-final-evaluation.ipynb)** trains the chosen model on the first 80% of the training data and scores it once on fold 4. It shows every metric, the baselines, confusion matrices, the review budget curve, AUC by week and the top features. It then retrains on all of the training data for the Kaggle submission.
3. **[`results/`](results/)** has every number behind this README, so nothing needs to be rerun to check it.

Both notebooks are saved with their outputs.

## Results files

| File | What it holds |
|---|---|
| [`week6_experiments.csv`](results/week6_experiments.csv) | One row per experiment (A–F) with its settings and every metric averaged across folds 1–3 |
| [`final_held_out_metrics.csv`](results/final_held_out_metrics.csv) | The final model's metrics on fold 4: AUC, PR-AUC, fraud caught and precision at 1%, 2% and 5%, and training AUC |
| [`final_confusion_by_budget.csv`](results/final_confusion_by_budget.csv) | Confusion matrix counts, precision, recall, F1 and specificity at each review budget |
| [`final_review_budget_curve.csv`](results/final_review_budget_curve.csv) | Fraud caught at review budgets from 0.5% to 10%, next to a random review and the best possible |
| [`final_auc_by_week.csv`](results/final_auc_by_week.csv) | AUC and fraud rate for each week of fold 4 |
| [`final_feature_importance.csv`](results/final_feature_importance.csv) | Every feature's share of total gain in the final model |
| [`final_held_out_predictions.csv`](results/final_held_out_predictions.csv) | The final model's fraud score for each of the 118,108 held-out transactions, the starting point for Week 7's error analysis |

## Decisions

- **Fold 4 is held out as the final test set.** Folds 1–3 made every decision this week: features, class weighting and settings. Fold 4 (the most recent 20% of training data) was used once, to score the final model. Kaggle's test labels are hidden, so its score is a secondary check. One caveat: Week 5's settings, which this week started from, were chosen with fold 4 included. Its top settings tied within 0.0001, so the effect is very small.
- **Frequency counts come from training rows only.** Inside each fold, how common a value is gets counted on that fold's training rows, since a real system only knows past transactions.
- **Customer history only uses earlier transactions and no labels.** Each transaction's history features describe that customer's transactions before it.
- **LightGBM only.** It was the best model in Weeks 4 and 5 by a clear margin.

## The new features

- **Frequency encoding:** for `card1`, `card2`, `addr1`, `P_emaildomain`, `R_emaildomain`, `id_19` and `id_20`, how common each value is, as a share of the training rows. This makes all 13,553 `card1` values usable in one column.
- **Customer history:** the data has no customer ID, so I approximated one from `card1` + `addr1` + the day the account was opened (the transaction day minus `D1`). That covers 99.8% of transactions and about 217,000 approximate customers. Each transaction gets four features from that customer's earlier transactions:
  - how many there were;
  - days since the last one;
  - their average amount;
  - this amount compared with that average.

## Experiment results (folds 1–3)

| Run | What changed | AUC | PR-AUC | Fraud caught at 1% / 2% / 5% |
|---|---|---|---|---|
| A | Week 5's features | 0.9053 | 0.5900 | 24.4% / 41.6% / 59.4% |
| B | + frequency encoding | 0.9120 | 0.6017 | 24.4% / 42.0% / 60.6% |
| C | + customer history | 0.9050 | 0.5893 | 24.4% / 41.6% / 59.4% |
| D | + both | 0.9122 | 0.6000 | 24.2% / 41.8% / 60.4% |
| E | D + class weighting | 0.9059 | 0.5741 | 23.9% / 40.8% / 58.1% |
| F | Best of five retuned settings on D (chosen) | **0.9146** | **0.6062** | 24.3% / 42.0% / 61.2% |

Frequency encoding was the main gain. Customer history added almost nothing, and class weighting made the model worse. The chosen retune uses smaller trees (127 leaves instead of 255). Fraud caught at 1% barely moved across all ten runs, because the model is already close to the most it can catch at that budget.

## Final evaluation on fold 4

The chosen model, trained on days 1–141 and scored once on days 141–183:

- **AUC 0.9205** and **PR-AUC 0.5653**, with a training AUC of 0.9752. Week 5's 0.9126 on the same split used fold 4 for early stopping, so this is the cleanest number in the project so far.
- Kaggle: **0.9154 private / 0.9381 public**, up from 0.9086 / 0.9326 in Week 5.

| Review budget | Fraud caught | Precision | Legitimate customers flagged |
|---|---|---|---|
| Top 1% | 26.1% | 89.8% | 121 |
| Top 2% | 42.1% | 72.4% | 653 |
| Top 5% | 60.7% | 41.7% | 3,441 |

- **Baselines:** always predicting "not fraud" is 96.6% accurate but catches nothing, and a random 1% review catches 1.0% of fraud. The model's top 1% catches about 27 times as much.
- **Each extra review catches less fraud.** Going from 1% to 2% adds 649 fraud cases for 1,181 more reviews (55% of them fraud). Going from 2% to 5% adds 755 for 3,543 more (21%).
- **No drift within six weeks.** AUC by week ranged from 0.911 to 0.929 with no downward trend.
- **A surprise:** the fraud rate goes up with customer history, from 2.7% on a first transaction to 6.8% for customers with 20 or more earlier ones. A likely reason is that the competition labeled later transactions linked to a reported account as fraud too.

## Kaggle notebooks

- Experiments: [Feature Experiments Notebook](https://www.kaggle.com/code/benmillerdev/bm-fraud-feature-experiments)
- Final evaluation: [Final Evaluation Notebook](https://www.kaggle.com/code/benmillerdev/bm-fraud-final-evaluation)
