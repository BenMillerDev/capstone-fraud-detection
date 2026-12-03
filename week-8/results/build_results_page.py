"""
Build index.html, a static results page for the capstone: the model comparison,
how much fraud the final model catches at each review budget, where it falls
short, what drives its scores, and the analyst notes Gemini wrote.

Everything on the page comes from files already in this repo:
  - week-4/tuning-results/, week-5/tuning-results/   every setting each model type tried
  - week-6/results/                                  the experiments and the one-time held-out evaluation
  - week-7/results/                                  the full-data evaluation, SHAP, error analysis and the notes
  - week-7/results/llm_notes_cache.json              Gemini's saved version 2 notes
  - week-8/results/final_checks_*.csv                 the two final checks from bm-fraud-final-checks.ipynb

No model, data download or API key is needed. Run it from anywhere:
    python build_results_page.py
"""
import csv
import functools
import json
import pathlib
import re
from datetime import date

HERE = pathlib.Path(__file__).resolve().parent   # week-8/results
REPO = HERE.parents[1]                            # the repository root
TEMPLATE_PATH = HERE / 'results_template.html'
OUTPUT_PATH = HERE / 'index.html'                 # index.html, so GitHub Pages serves it at .../week-8/results/

REPO_URL = 'https://github.com/BenMillerDev/capstone-fraud-detection'
BRANCH = 'main'
REPORT_URL = '../../DSCI%20598%20Final%20Report.pdf'   # the final report PDF in the repo root (the Word file sits next to it)

LLM_MODEL = 'gemini-3.5-flash-lite'
PROMPT_VERSION = 'v2'

MODEL_TYPES = {
    'lightgbm': 'LightGBM',
    'random_forest': 'Random forest',
    'decision_tree': 'Decision tree',
    'logistic_regression': 'Logistic regression',
}

# Week 3 used a single split on the most recent 20% of training data, the same rows as fold 4 later on.
# These are copied from the outputs of week-3/bm-fraud-baseline-models.ipynb.
WEEK3_BASELINES = [
    {'model_type': 'logistic_regression', 'features': '17 numerical columns', 'last_auc': 0.7787},
    {'model_type': 'lightgbm', 'features': 'All 432 columns', 'last_auc': 0.9227},
]

# Kaggle scores the hidden test labels; these are copied from the competition's Submissions page.
KAGGLE_SCORES = {
    'week-4': {'private': 0.893615, 'public': 0.911546},
    'week-5': {'private': 0.908638, 'public': 0.932572},
    'week-6': {'private': 0.915436, 'public': 0.938138},
}

# The held-out results without customers who already had fraud in training. These are copied from the
# last output of week-8/bm-fraud-final-checks.ipynb (the per-group numbers are in final_checks_label_propagation.csv).
WITHOUT_EARLIER_FRAUD = {'auc': 0.9238, 'catch_rate_2pct': 0.446}

WEEK6_EXPERIMENT_NAMES = {
    'A_week5_features': "Week 5's features",
    'B_plus_frequency': '+ frequency encoding',
    'C_plus_customer_history': '+ customer history',
    'D_plus_both': '+ both',
    'E_class_weighting': '+ both, with class weighting',
}

# The version 2 checks that only read the note itself, so they can also be run on version 1's notes.
# These match the patterns in week-7/bm-fraud-llm-explanations.ipynb.
VALUE_JUDGMENT_PATTERN = r'\b(?:high|low|large|small|elevated|unusual)\b'
COPIED_LABEL_PATTERN = r'\b(?:decision|fraud score|transaction):'
DISCLAIMER_PATTERNS = [r'\bnot proof\b', r'\brather than proof\b']
CHECK_LABELS = {
    'numbers_grounded': 'Numbers from the facts',
    'decision_correct': 'Decision stated correctly',
    'no_banned_wording': 'No banned wording',
    'no_value_judgments': 'No unsupported judgments',
    'one_paragraph': 'One paragraph',
    'short_enough': 'Under 100 words',
}


# ---------------------------------------------------------------- reading files


def read_csv(relative_path):
    """Rows of a CSV in the repo, as dictionaries with numbers converted where possible."""
    with open(REPO / relative_path, newline='', encoding='utf-8') as file:
        return [{key: to_number(value) for key, value in row.items()} for row in csv.DictReader(file)]


def to_number(text):
    """'0.92' -> 0.92, '12' -> 12, 'True' -> True; anything else stays text."""
    if text in ('True', 'False'):
        return text == 'True'
    try:
        number = float(text)
    except (TypeError, ValueError):
        return text
    return int(number) if number.is_integer() and '.' not in text else number


def read_json(relative_path):
    return json.loads((REPO / relative_path).read_text(encoding='utf-8'))


@functools.lru_cache(maxsize=None)
def week6_experiments():
    """
    One row per Week 6 experiment. Uses week-6/results/week6_experiments.csv when it's in the repo;
    otherwise reads the comparison table printed in the experiments notebook, which has the same numbers.
    """
    csv_path = 'week-6/results/week6_experiments.csv'
    if (REPO / csv_path).exists():
        return tuple(read_csv(csv_path))
    print(f'note: {csv_path} not found, reading the table printed in the experiments notebook instead')
    notebook = read_json('week-6/bm-fraud-feature-experiments.ipynb')
    for cell in notebook['cells']:
        if cell['cell_type'] == 'code' and 'all_results = load_saved_experiments()' in ''.join(cell['source']):
            text = ''.join(''.join(output.get('text', '')) for output in cell.get('outputs', []))
            lines = [line.split() for line in text.strip().splitlines() if line.strip()]
            header = lines[0]
            return tuple({name: to_number(value) for name, value in zip(header, values)} for values in lines[1:])
    raise SystemExit('Week 6 experiment results not found')


# ---------------------------------------------------------------- page sections


def model_comparison():
    """
    Every model type tested, on the same split: the most recent 20% of the training data.
    Weeks 4 and 5 list the best setting of each model type, chosen by mean AUC across four time-ordered folds.
    """
    rows = []
    for baseline in WEEK3_BASELINES:
        rows.append({'stage': 'Week 3', 'stage_note': 'Baselines, one split', **baseline,
                     'cv_auc': None, 'caught_1pct': None, 'kaggle': None})
    stages = [('week-4', 'Week 4', 'Tuned on numerical features', '272 numerical columns'),
              ('week-5', 'Week 5', '+ predictive categorical levels', '272 numerical + 301 categorical levels')]
    for folder, stage, note, features in stages:
        for model_type in MODEL_TYPES:
            best = read_csv(f'{folder}/tuning-results/tuning_{model_type}.csv')[0]   # each file is sorted best first
            rows.append({
                'stage': stage, 'stage_note': note, 'model_type': model_type, 'features': features,
                'cv_auc': best['mean_auc'], 'last_auc': best['last_fold_auc'],
                'caught_1pct': best['fraud_caught_top_1pct'],
                'kaggle': KAGGLE_SCORES[folder] if model_type == 'lightgbm' else None,
            })
    held_out = read_csv('week-6/results/final_held_out_metrics.csv')[0]
    chosen = max(week6_experiments(), key=lambda row: row['auc'])
    rows.append({
        'stage': 'Week 6', 'stage_note': 'Final model, tested once on held-out data', 'model_type': 'lightgbm',
        'features': 'Week 5 + frequency encoding + customer history', 'cv_auc': chosen['auc'],
        'last_auc': held_out['auc'], 'caught_1pct': held_out['fraud_caught_top_1pct'],
        'kaggle': KAGGLE_SCORES['week-6'], 'final': True,
    })
    return rows


def experiments():
    """Week 6's LightGBM experiments on folds 1-3, best first, with the retunes folded into one row for the best."""
    rows = sorted(week6_experiments(), key=lambda row: row['auc'], reverse=True)
    retunes = [row for row in rows if str(row['experiment']).startswith('F_retune')]
    best_retune = retunes[0]
    shown = []
    for row in rows:
        name = row['experiment']
        if name.startswith('F_retune') and row is not best_retune:
            continue
        label = WEEK6_EXPERIMENT_NAMES.get(name, f'+ both, best of {len(retunes)} retuned settings')
        shown.append({
            'run': name[0], 'label': label, 'auc': row['auc'], 'pr_auc': row['pr_auc'],
            'caught_1pct': row['fraud_caught_top_1pct'], 'caught_2pct': row['fraud_caught_top_2pct'],
            'caught_5pct': row['fraud_caught_top_5pct'], 'train_auc': row['train_auc'],
            'chosen': row is rows[0],
        })
    return shown


def error_analysis():
    """Catch rate by group at the 1% and 2% review budgets, one list of groups per way of grouping."""
    groupings = {}
    for row in read_csv('week-7/results/error_analysis.csv'):
        groups = groupings.setdefault(row['grouping'], {})
        group = groups.setdefault(str(row['group']), {'group': str(row['group']), 'fraud_cases': row['fraud_cases']})
        group['rate_1pct' if row['review_budget'] == '1%' else 'rate_2pct'] = row['catch_rate']
    return {name: list(groups.values()) for name, groups in groupings.items()}


def style_checks(note):
    """The version 2 checks that don't need the facts, so they can show what version 1's notes would have failed."""
    lower_note = note.lower()
    found = {
        'no_value_judgments': sorted(set(re.findall(VALUE_JUDGMENT_PATTERN, lower_note))),
        'one_paragraph': ['line break or copied label'] if ('\n' in note.strip() or re.search(COPIED_LABEL_PATTERN, lower_note)) else [],
        'no_banned_wording': ['disclaimer'] if any(re.search(pattern, lower_note) for pattern in DISCLAIMER_PATTERNS) else [],
    }
    return {name: {'passed': not problems, 'found': problems} for name, problems in found.items()}


def analyst_notes():
    """The 12 example transactions with their facts, Gemini's notes (from the cache), version 1's notes and the template."""
    examples = read_json('week-7/results/shap_examples.json')
    cache = read_json('week-7/results/llm_notes_cache.json')
    version2 = {row['transaction_id']: row for row in read_csv('week-7/results/analyst_notes.csv')}
    version1 = {row['transaction_id']: row for row in read_csv('week-7/results/analyst_notes_v1.csv')}

    notes = []
    for example in examples:
        transaction_id = example['transaction_id']
        cached_note = cache.get(f'{LLM_MODEL}|{PROMPT_VERSION}|{transaction_id}')
        row2, row1 = version2[transaction_id], version1[transaction_id]
        if cached_note is not None and cached_note.strip() != str(row2['note']).strip():
            raise SystemExit(f'cache and analyst_notes.csv disagree for transaction {transaction_id}')
        notes.append({
            'transaction_id': transaction_id,
            'outcome': example['outcome'],
            'fraud_score': example['fraud_score'],
            'higher_than': example['score_higher_than_share'],
            'flagged': example['flagged'],
            'review_budget': example['review_budget'],
            'context': example['context'],
            'raises': example['raises_score'],
            'lowers': example['lowers_score'],
            'v2': {
                'note': cached_note or row2['note'], 'words': row2['words'],
                'checks': [{'label': CHECK_LABELS[name], 'passed': bool(row2[name])} for name in CHECK_LABELS],
            },
            'v1': {
                'note': row1['note'], 'words': row1['words'],
                'checks': [{'label': CHECK_LABELS[name], 'passed': bool(row1[name])}
                           for name in ['numbers_grounded', 'decision_correct', 'no_banned_wording', 'short_enough']],
                'later_checks': [{'label': CHECK_LABELS[name], **result} for name, result in style_checks(str(row1['note'])).items()],
            },
            'template': row2['template_note'],
        })
    has_typical = any(reason.get('typical_text') for note in notes for reason in note['raises'] + note['lowers'])
    return notes, has_typical


def feature_group(feature):
    """
    Which group a model feature belongs to. The same rules as feature_group in week-7/bm-fraud-explanations.ipynb;
    shap_importance.csv was saved before that notebook added the group, so it's worked out again here.
    """
    if feature.endswith('__frequency'):
        return 'frequency encoding (Week 6)'
    if feature.startswith('customer_') or feature == 'amount_vs_customer_mean':
        return 'customer history (Week 6)'
    if '__' in feature:
        return 'categorical levels (Week 5)'
    if feature in ('TransactionAmt', 'has_identity'):
        return 'amount and identity flag'
    family = 'id' if feature.startswith('id_') else feature.rstrip('0123456789')
    family_names = {'V': 'V: Vesta engineered', 'C': 'C: counts', 'D': 'D: time gaps', 'dist': 'dist: distances', 'id': 'id_01-id_11: identity'}
    return family_names.get(family, 'other')


def shap_top_features(count):
    """The features with the largest average SHAP values, with their group."""
    rows = read_csv('week-7/results/shap_importance.csv')[:count]
    return [{**row, 'group': feature_group(row['feature'])} for row in rows]


def final_checks():
    """The Week 8 checks: how the blind-spot groups overlap, and how the model does on customers who already had fraud."""
    overlap_path = 'week-8/results/final_checks_blind_spot_overlap.csv'
    propagation_path = 'week-8/results/final_checks_label_propagation.csv'
    if not (REPO / overlap_path).exists() or not (REPO / propagation_path).exists():
        print('note: the final-check CSVs are not in week-8/results yet, so the page leaves that section out')
        return None
    return {
        'overlap': read_csv(overlap_path),
        'propagation': read_csv(propagation_path),
        'without_earlier_fraud': WITHOUT_EARLIER_FRAUD,
    }


def summary(models, thresholds, notes):
    """The headline numbers at the top of the page."""
    final = models[-1]
    two_percent = next(row for row in thresholds if row['decision_rule'] == 'review the top 2%')
    held_out_count = two_percent['flagged'] + two_percent['correctly_passed'] + two_percent['fraud_missed']
    fraud_count = two_percent['fraud_caught'] + two_percent['fraud_missed']
    return {
        'held_out_auc': final['last_auc'],
        'held_out_transactions': held_out_count,
        'held_out_fraud': fraud_count,
        'caught_2pct': two_percent['recall'],
        'caught_2pct_count': two_percent['fraud_caught'],
        'precision_2pct': two_percent['precision'],
        'kaggle_private': final['kaggle']['private'],
        'notes_passed': sum(all(check['passed'] for check in note['v2']['checks']) for note in notes),
        'notes_total': len(notes),
    }


def build_page_data():
    models = model_comparison()
    thresholds = read_csv('week-7/results/full_data_results.csv')
    notes, has_typical = analyst_notes()
    return {
        'built': date.today().isoformat(),
        'repo_url': REPO_URL,
        'branch': BRANCH,
        'report_url': REPORT_URL,
        'llm': {'model': LLM_MODEL, 'prompt_version': PROMPT_VERSION},
        'summary': summary(models, thresholds, notes),
        'models': models,
        'model_types': MODEL_TYPES,
        'experiments': experiments(),
        'thresholds': thresholds,
        'curve': read_csv('week-6/results/final_review_budget_curve.csv'),
        'weekly_auc': read_csv('week-6/results/final_auc_by_week.csv'),
        'errors': error_analysis(),
        'shap_groups': read_csv('week-7/results/shap_importance_by_group.csv'),
        'shap_top': shap_top_features(10),
        'notes': notes,
        'has_typical': has_typical,
        'checks': final_checks(),
    }


def main():
    page_data = build_page_data()
    # '</' inside the embedded JSON would close the <script> tag early
    data_json = json.dumps(page_data, ensure_ascii=False).replace('</', '<\\/')
    page = TEMPLATE_PATH.read_text(encoding='utf-8').replace('__PAGE_DATA__', data_json)
    OUTPUT_PATH.write_text(page, encoding='utf-8')

    s = page_data['summary']
    print(f"wrote {OUTPUT_PATH.name}: {len(page_data['models'])} models, {len(page_data['experiments'])} experiments, "
          f"{len(page_data['notes'])} analyst notes")
    print(f"  held-out AUC {s['held_out_auc']:.4f}; top 2% catches {s['caught_2pct']:.1%} at {s['precision_2pct']:.1%} precision")
    print(f"  notes passing every check: {s['notes_passed']} of {s['notes_total']}; typical values in the facts: {page_data['has_typical']}")


if __name__ == '__main__':
    main()
