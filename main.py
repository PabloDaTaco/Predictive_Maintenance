from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sklearn
from sklearn.model_selection import (
    train_test_split, StratifiedKFold, GridSearchCV, cross_val_predict
)
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, ConfusionMatrixDisplay
)

SEED = 42
DEPTHS = [3, 5, 7, 10, 15, None]
THRESHOLDS = np.arange(0.10, 0.96, 0.05).round(2)
ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / 'final_results'
OUTPUT.mkdir(exist_ok=True)
SHOW_PLOTS = False  # Set True to display figures as well as save them.


def save_figure(name):
    plt.tight_layout()
    plt.savefig(OUTPUT / name, dpi=300, bbox_inches='tight')
    if SHOW_PLOTS:
        plt.show()
    plt.close()


def metrics(y, predictions):
    tn, fp, fn, tp = confusion_matrix(y, predictions, labels=[0, 1]).ravel()
    return {
        'Accuracy': accuracy_score(y, predictions),
        'Precision': precision_score(y, predictions, zero_division=0),
        'Recall': recall_score(y, predictions, zero_division=0),
        'F1': f1_score(y, predictions, zero_division=0),
        'TN': tn, 'FP': fp, 'FN': fn, 'TP': tp
    }


def main():
    # 1. Load and preprocess (same predictors and split as original main.py).
    data = pd.read_csv(ROOT / 'ai4i2020.csv')
    numerical = ['Air temperature [K]', 'Process temperature [K]',
                 'Rotational speed [rpm]', 'Torque [Nm]', 'Tool wear [min]']
    target = 'Machine failure'
    # Known product categories: encoding does not learn from test outcomes.
    data['Type'] = pd.Categorical(data['Type'], categories=['L', 'M', 'H'])
    X = pd.get_dummies(data[['Type'] + numerical], columns=['Type'], dtype=int)
    X = X[['Type_L', 'Type_M', 'Type_H'] + numerical]
    y = data[target]
    if data[['Type'] + numerical + [target]].isna().any().any():
        raise ValueError('Missing or invalid values in selected columns.')
    if set(y.unique()) != {0, 1}:
        raise ValueError('Expected binary labels 0 and 1.')
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=SEED, stratify=y)
    cv = StratifiedKFold(n_splits=5, shuffle=False)
    print('Python:', sys.version.split()[0], '| scikit-learn:', sklearn.__version__)
    print('Training:', len(y_train), '| Testing:', len(y_test))
    print('Class counts:\n', y.value_counts().sort_index())

    # 2. Original balanced models, retained for comparison.
    dt = DecisionTreeClassifier(max_depth=5, class_weight='balanced', random_state=SEED)
    rf = RandomForestClassifier(n_estimators=100, max_depth=5,
                                class_weight='balanced', random_state=SEED, n_jobs=-1)
    lr = make_pipeline(StandardScaler(), LogisticRegression(
        class_weight='balanced', max_iter=1000, random_state=SEED))
    baseline = {'Logistic Regression': lr, 'Decision Tree (original)': dt,
                'Random Forest (original)': rf}
    for model in baseline.values():
        model.fit(X_train, y_train)

    # 3. Select maximum depth using mean failure-class F1 on training folds.
    # Keep other parameters fixed to isolate the effect of depth.
    searches = {}
    depth_rows = []
    for name, estimator in [('Decision Tree', dt), ('Random Forest', rf)]:
        search = GridSearchCV(estimator, {'max_depth': DEPTHS}, cv=cv,
                              scoring='f1', refit=True, n_jobs=1)
        search.fit(X_train, y_train)
        searches[name] = search
        print(f'\n{name}: best depth = {search.best_params_["max_depth"]}; '
              f'mean CV F1 = {search.best_score_:.4f}')
        for depth, mean, std in zip(search.cv_results_['param_max_depth'],
                                   search.cv_results_['mean_test_score'],
                                   search.cv_results_['std_test_score']):
            depth_rows.append({'Model': name, 'Depth': str(depth),
                               'Mean CV F1': mean, 'SD CV F1': std})
    depth_table = pd.DataFrame(depth_rows)
    depth_table.to_csv(OUTPUT / 'depth_cv_results.csv', index=False)
    dt_tuned = searches['Decision Tree'].best_estimator_
    rf_tuned = searches['Random Forest'].best_estimator_

    # 4. Choose Random Forest threshold using out-of-fold TRAINING probabilities.
    # This is sequential tuning: depth first, then threshold; no test labels used.
    oof = cross_val_predict(rf_tuned, X_train, y_train, cv=cv,
                            method='predict_proba', n_jobs=1)[:, 1]
    threshold_table = pd.DataFrame([
        {'Threshold': t, **metrics(y_train, (oof >= t).astype(int))}
        for t in THRESHOLDS
    ])
    # Prefer higher recall if F1 ties, then threshold nearest 0.50.
    ranked = threshold_table.assign(distance=(threshold_table.Threshold - 0.5).abs())
    best = ranked.sort_values(['F1', 'Recall', 'distance'],
                              ascending=[False, False, True]).iloc[0]
    threshold = float(best['Threshold'])
    threshold_table.to_csv(OUTPUT / 'threshold_cv_results.csv', index=False)
    print(f'\nSelected RF threshold: {threshold:.2f}; pooled OOF F1: {best["F1"]:.4f}')
    pd.DataFrame([
        {'Model': name, 'Best max_depth': str(search.best_params_['max_depth']),
         'Mean CV F1': search.best_score_,
         'Final threshold': threshold if name == 'Random Forest' else 0.5}
        for name, search in searches.items()
    ]).to_csv(OUTPUT / 'selected_parameters.csv', index=False)

    # 5. Evaluate all fixed model configurations on the same test set.
    # Do not use these test results to change depths or thresholds.
    predictions = {name: model.predict(X_test) for name, model in baseline.items()}
    predictions['Decision Tree (tuned)'] = dt_tuned.predict(X_test)
    predictions['Random Forest (tuned depth)'] = rf_tuned.predict(X_test)
    predictions['Random Forest (tuned depth + threshold)'] = (
        rf_tuned.predict_proba(X_test)[:, 1] >= threshold).astype(int)
    results = pd.DataFrame([{'Model': name, **metrics(y_test, pred)}
                            for name, pred in predictions.items()])
    results.to_csv(OUTPUT / 'final_model_comparison.csv', index=False)
    print('\nFINAL TEST RESULTS\n', results.to_string(index=False, float_format='%.4f'))
    print('\nHighest observed test F1:', results.loc[results.F1.idxmax(), 'Model'])

    # 6. Figures for the final report.
    plt.figure(figsize=(7, 4))
    counts = y.value_counts().reindex([0, 1])
    plt.bar(['No Failure', 'Failure'], counts.values)
    for i, count in enumerate(counts):
        plt.text(i, count, f'{count:,} ({count / len(y):.1%})', ha='center', va='bottom')
    plt.ylim(0, counts.max() * 1.15)
    plt.ylabel('Observations')
    plt.title('Machine Failure Class Distribution')
    save_figure('class_distribution.png')

    plt.figure(figsize=(8, 5))
    for name, group in depth_table.groupby('Model', sort=False):
        plt.errorbar(group.Depth, group['Mean CV F1'], yerr=group['SD CV F1'],
                     marker='o', capsize=3, label=name)
    plt.xlabel('Maximum depth (None = unlimited)')
    plt.ylabel('Mean five-fold F1 score')
    plt.title('Hyperparameter Tuning on Training Data')
    plt.legend()
    plt.grid(alpha=0.25)
    save_figure('depth_cv_comparison.png')

    plt.figure(figsize=(8, 5))
    for metric in ['Precision', 'Recall', 'F1']:
        plt.plot(threshold_table.Threshold, threshold_table[metric], marker='o', label=metric)
    plt.axvline(threshold, linestyle='--', label=f'Selected: {threshold:.2f}')
    plt.xlabel('Prediction threshold')
    plt.ylabel('Score')
    plt.title('Random Forest: Out-of-Fold Training Threshold Analysis')
    plt.ylim(0, 1.05)
    plt.legend()
    plt.grid(alpha=0.25)
    save_figure('threshold_cv_analysis.png')

    ax = results.set_index('Model')[['Precision', 'Recall', 'F1']].plot.barh(figsize=(10, 6))
    ax.set_xlim(0, 1.05)
    ax.set_xlabel('Test score')
    ax.set_title('Original and Optimized Model Comparison')
    save_figure('final_model_comparison.png')

    for name, pred in predictions.items():
        ConfusionMatrixDisplay.from_predictions(y_test, pred, labels=[0, 1],
            display_labels=['No Failure', 'Failure'], cmap='Blues', colorbar=False)
        plt.title(name)
        filename = ''.join(c if c.isalnum() else '_' for c in name).strip('_')
        save_figure(f'confusion_{filename}.png')

    importance = pd.Series(rf_tuned.feature_importances_, index=X.columns, name='Importance')
    importance = importance.sort_values(ascending=False)
    importance.to_csv(OUTPUT / 'feature_importance.csv', header=True)
    print('\nTUNED RANDOM FOREST FEATURE IMPORTANCE\n', importance.to_string())
    importance.sort_values().plot.barh(figsize=(8, 5))
    plt.xlabel('Impurity-based importance')
    plt.title('Tuned Random Forest Feature Importance')
    save_figure('feature_importance.png')

    # Display only the first three levels so the optimized tree stays readable.
    plt.figure(figsize=(18, 8))
    plot_tree(dt_tuned, max_depth=3, feature_names=list(X.columns),
              class_names=['No Failure', 'Failure'], filled=True, rounded=True, fontsize=8)
    plt.title('Optimized Decision Tree (top levels only)')
    save_figure('decision_tree.png')
    print(f'\nTables and figures saved to {OUTPUT}')

    additional_analysis(data, X, y, X_train, X_test, y_train, y_test,
                        cv, baseline, searches, rf_tuned, threshold, predictions)


# 7. Additional analyses requested for the conference manuscript.
# Original analysis above is unchanged.
def additional_analysis(data, X, y, X_train, X_test, y_train, y_test,
                        cv, baseline, searches, rf_tuned, threshold, predictions):
    from sklearn.base import clone
    from sklearn.metrics import average_precision_score, precision_recall_curve, auc

    out = OUTPUT / 'additional_results'
    out.mkdir(exist_ok=True)
    print('\nRunning additional manuscript analyses...', flush=True)

    def save_table(rows, filename):
        pd.DataFrame(rows).to_csv(out / filename, index=False)

    def save_plot(filename):
        plt.tight_layout()
        plt.savefig(out / filename, dpi=300, bbox_inches='tight')
        if SHOW_PLOTS:
            plt.show()
        plt.close()

    def evaluate(labels, probabilities, cutoff=0.5, predicted=None):
        if predicted is None:
            predicted = (probabilities >= cutoff).astype(int)
        precision, recall, _ = precision_recall_curve(labels, probabilities)
        return {**metrics(labels, predicted),
                'Macro F1': f1_score(labels, predicted, average='macro', zero_division=0),
                'Average precision': average_precision_score(labels, probabilities),
                'PR AUC (trapezoidal)': auc(recall, precision)}

    def choose_threshold(model, train, labels, folds):
        p = cross_val_predict(model, train, labels, cv=folds,
                              method='predict_proba', n_jobs=1)[:, 1]
        return float(max(THRESHOLDS, key=lambda t: (
            f1_score(labels, p >= t, zero_division=0),
            recall_score(labels, p >= t, zero_division=0), -abs(t - 0.5))))

    # Comment 2: add physics features without changing the original X.
    X_physics = X.copy()
    X_physics['Temperature difference [K]'] = (
        data['Process temperature [K]'] - data['Air temperature [K]'])
    X_physics['Mechanical power [W]'] = (
        data['Torque [Nm]'] * data['Rotational speed [rpm]'] * 2 * np.pi / 60)
    X_physics['Wear torque product [min Nm]'] = (
        data['Tool wear [min]'] * data['Torque [Nm]'])
    feature_sets = {'Original': X, 'Physics-informed': X_physics}
    templates = {'Decision Tree': baseline['Decision Tree (original)'],
                 'Random Forest': baseline['Random Forest (original)'],
                 'Logistic Regression': baseline['Logistic Regression']}
    grids = {'Decision Tree': {'max_depth': DEPTHS},
             'Random Forest': {'max_depth': DEPTHS},
             'Logistic Regression': {'logisticregression__C': [0.001, 0.01, 0.1, 1, 10, 100]}}

    def tune_model(name, train, labels, folds):
        return GridSearchCV(clone(templates[name]), grids[name], cv=folds,
                            scoring='f1', refit=True, n_jobs=1).fit(train, labels)

    # Comment 4: tune logistic regression too; use the same split and tuning
    # protocol for the original and physics-informed feature comparisons.
    comparison, pr_models, selected_predictions = [], {}, {}
    for feature_name, features in feature_sets.items():
        train, test = features.loc[X_train.index], features.loc[X_test.index]
        for name in templates:
            print(f'Feature comparison: {feature_name} / {name}', flush=True)
            search = (searches[name] if feature_name == 'Original' and name in searches
                      else tune_model(name, train, y_train, cv))
            model = search.best_estimator_
            cutoff = choose_threshold(model, train, y_train, cv)
            p = model.predict_proba(test)[:, 1]
            key = f'{feature_name} / {name}'
            for label, t, pred in [('Default', 0.5, model.predict(test)),
                                   ('Selected', cutoff, (p >= cutoff).astype(int))]:
                comparison.append({'Feature set': feature_name, 'Model': name,
                                   'Parameters': str(search.best_params_),
                                   'Mean CV F1': search.best_score_, 'Threshold rule': label,
                                   'Threshold': t, **evaluate(y_test, p, t, pred)})
            pr_models[key] = p
            selected_predictions[key] = (p >= cutoff).astype(int)
    save_table(comparison, 'physics_feature_comparison.csv')

    # Original six configurations: add probability-based metrics and CIs.
    original_models = {**baseline,
                       'Decision Tree (tuned)': searches['Decision Tree'].best_estimator_,
                       'Random Forest (tuned depth)': rf_tuned,
                       'Random Forest (tuned depth + threshold)': rf_tuned}
    original_probabilities = {name: model.predict_proba(X_test)[:, 1]
                              for name, model in original_models.items()}
    yy = y_test.to_numpy()
    rng = np.random.default_rng(SEED)
    positives, negatives = np.flatnonzero(yy == 1), np.flatnonzero(yy == 0)
    # Stratified, paired bootstrap: same resampled rows for each configuration.
    draws = np.column_stack([rng.choice(positives, (2000, len(positives)), replace=True),
                             rng.choice(negatives, (2000, len(negatives)), replace=True)])
    boot_f1, uncertainty = {}, []
    for name, pred in predictions.items():
        pred = np.asarray(pred)
        p = original_probabilities[name]
        samples = pred[draws]
        tp = samples[:, :len(positives)].sum(axis=1)
        fp = samples[:, len(positives):].sum(axis=1)
        f = 2 * tp / (len(positives) + tp + fp)
        ap = np.array([average_precision_score(yy[idx], p[idx]) for idx in draws])
        boot_f1[name] = f
        flo, fhi = np.quantile(f, [0.025, 0.975])
        alo, ahi = np.quantile(ap, [0.025, 0.975])
        uncertainty.append({'Model': name, **evaluate(yy, p, predicted=pred),
                            'F1 CI lower': flo, 'F1 CI upper': fhi,
                            'AP CI lower': alo, 'AP CI upper': ahi})
    save_table(uncertainty, 'original_metrics_with_uncertainty.csv')
    diff = (boot_f1['Random Forest (tuned depth + threshold)'] -
            boot_f1['Random Forest (tuned depth)'])
    save_table([{'Comparison': 'Selected minus default RF threshold',
                 'F1 difference': f1_score(yy, predictions['Random Forest (tuned depth + threshold)']) -
                 f1_score(yy, predictions['Random Forest (tuned depth)']),
                 'CI lower': np.quantile(diff, 0.025), 'CI upper': np.quantile(diff, 0.975)}],
               'paired_threshold_difference.csv')

    plt.figure(figsize=(8, 5))
    for name, p in pr_models.items():
        precision, recall, _ = precision_recall_curve(yy, p)
        plt.step(recall, precision, where='post',
                 label=f'{name} (AP={average_precision_score(yy, p):.3f})')
    plt.axhline(yy.mean(), linestyle='--', color='gray', label='Failure prevalence')
    plt.xlabel('Recall'); plt.ylabel('Precision'); plt.legend(fontsize=7)
    save_plot('precision_recall.png')

    # Matched class-weight / threshold comparison at original depth 5.
    weighting = []
    for name in ['Decision Tree', 'Random Forest']:
        for weight in [None, 'balanced']:
            model = clone(templates[name]).set_params(class_weight=weight).fit(X_train, y_train)
            cutoff = choose_threshold(model, X_train, y_train, cv)
            p = model.predict_proba(X_test)[:, 1]
            for label, t, pred in [('Default', .5, model.predict(X_test)),
                                   ('Selected', cutoff, (p >= cutoff).astype(int))]:
                weighting.append({'Model': name, 'Class weight': str(weight),
                                  'Threshold rule': label, 'Threshold': t,
                                  **evaluate(yy, p, t, pred)})
    save_table(weighting, 'weighting_threshold_comparison.csv')

    # Comment 3: failure-mode flags are diagnostic labels, never predictors.
    modes = ['TWF', 'HDF', 'PWF', 'OSF', 'RNF']
    flags = data.loc[X_test.index, modes].astype(bool)
    physical = flags[['HDF', 'PWF', 'OSF']].any(axis=1)
    stochastic = flags[['TWF', 'RNF']].any(axis=1)
    masks = {name: flags[name] for name in modes}
    masks.update({'Stochastic only': stochastic & ~physical,
                  'Mechanical modes': physical, 'Multiple flags': flags.sum(axis=1) > 1,
                  'No recorded mode': ~flags.any(axis=1)})
    failure_rows = []
    for name, pred in {**predictions, **selected_predictions}.items():
        for mode, mask in masks.items():
            mask = mask.to_numpy() & (yy == 1)
            total = int(mask.sum())
            detected = int((mask & (np.asarray(pred) == 1)).sum())
            failure_rows.append({'Model': name, 'Failure mode': mode,
                                 'Actual failures': total, 'Detected': detected,
                                 'Missed': total - detected,
                                 'Recall': detected / total if total else np.nan})
    save_table(failure_rows, 'failure_modes.csv')
    # Idealized recall if only mechanically flagged positives were detected.
    # This is a diagnostic scenario, not a universal upper bound on recall.
    mode_counts = []
    for partition, frame in [('Full dataset', data), ('Test set', data.loc[X_test.index])]:
        positive = frame['Machine failure'].eq(1)
        f = frame[modes].astype(bool)
        mechanical = f[['HDF', 'PWF', 'OSF']].any(axis=1)
        stochastic = f[['TWF', 'RNF']].any(axis=1)
        mode_counts.append({'Partition': partition, 'Failures': int(positive.sum()),
                            'Mechanical flagged failures': int((positive & mechanical).sum()),
                            'Stochastic-only failures': int((positive & stochastic & ~mechanical).sum()),
                            'Unflagged failures': int((positive & ~f.any(axis=1)).sum()),
                            'Mechanical-only detection scenario recall': (positive & mechanical).sum() / positive.sum()})
    save_table(mode_counts, 'failure_mode_counts.csv')

    # Comment 11: grouped permutation importance on the ORIGINAL tuned RF.
    # Shuffle original product type as a group by moving all 3 encoded columns
    # together using the same row permutation; equivalent to shuffle/re-encode.
    groups = {'Product type': ['Type_L', 'Type_M', 'Type_H'],
              'Air temperature': ['Air temperature [K]'],
              'Process temperature': ['Process temperature [K]'],
              'Rotational speed': ['Rotational speed [rpm]'],
              'Torque': ['Torque [Nm]'], 'Tool wear': ['Tool wear [min]'],
              'Temperature pair (joint)': ['Air temperature [K]', 'Process temperature [K]']}
    p0 = rf_tuned.predict_proba(X_test)[:, 1]
    ap0 = average_precision_score(yy, p0)
    f0 = f1_score(yy, p0 >= threshold)
    rng = np.random.default_rng(SEED)
    perm = []
    for group, cols in groups.items():
        for repeat in range(30):
            shuffled = X_test.copy()
            shuffled.loc[:, cols] = X_test[cols].iloc[rng.permutation(len(X_test))].to_numpy()
            p = rf_tuned.predict_proba(shuffled)[:, 1]
            perm.append({'Feature': group, 'Repeat': repeat + 1,
                         'AP drop': ap0 - average_precision_score(yy, p),
                         'F1 drop': f0 - f1_score(yy, p >= threshold, zero_division=0)})
    save_table(perm, 'permutation_repeats.csv')
    perm = pd.DataFrame(perm)
    impurity = pd.Series(rf_tuned.feature_importances_, index=X.columns)
    summary = []
    for group, cols in groups.items():
        r = perm[perm.Feature == group]
        summary.append({'Feature': group, 'Impurity importance': impurity[cols].sum(),
                        'AP mean drop': r['AP drop'].mean(), 'AP SD': r['AP drop'].std(),
                        'F1 mean drop': r['F1 drop'].mean(), 'F1 SD': r['F1 drop'].std(),
                        'Threshold': threshold, 'Baseline AP': ap0, 'Baseline F1': f0})
    save_table(summary, 'permutation_summary.csv')
    order = pd.DataFrame(summary).sort_values('AP mean drop').Feature.tolist()
    fig, axes = plt.subplots(1, 3, figsize=(12, 5), sharey=True)
    z = pd.DataFrame(summary).set_index('Feature').loc[order]
    pos = np.arange(1, len(order) + 1)
    axes[0].barh(pos, z['Impurity importance']); axes[0].set_xlabel('Impurity importance')
    for ax, col in zip(axes[1:], ['AP drop', 'F1 drop']):
        ax.boxplot([perm.loc[perm.Feature == g, col] for g in order], vert=False,
                   positions=pos, manage_ticks=False)
        ax.axvline(0, color='gray', linestyle='--'); ax.set_xlabel(col)
    axes[0].set_yticks(pos); axes[0].set_yticklabels(order)
    save_plot('importance_comparison.png')

    # Comment 4: one additional 5-fold nested CV across the full benchmark.
    # Each outer fold is unseen by its own inner tuning procedure.
    # This is not an independent external validation; earlier exploration used this dataset.
    nested = []
    outer = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    for fold, (tr, te) in enumerate(outer.split(X, y), 1):
        print(f'Nested cross-validation: fold {fold}/5', flush=True)
        inner = StratifiedKFold(n_splits=5, shuffle=False)
        for feature_name, features in feature_sets.items():
            for name in templates:
                train, test = features.iloc[tr], features.iloc[te]
                labels = y.iloc[tr]
                search = tune_model(name, train, labels, inner)
                model = search.best_estimator_
                cutoff = choose_threshold(model, train, labels, inner)
                p = model.predict_proba(test)[:, 1]
                nested.append({'Fold': fold, 'Feature set': feature_name, 'Model': name,
                               'Parameters': str(search.best_params_), 'Threshold': cutoff,
                               **evaluate(y.iloc[te], p, cutoff)})
        save_table(nested, 'nested_cv_folds.csv')
    summary = pd.DataFrame(nested).groupby(['Feature set', 'Model'])[
        ['F1', 'Macro F1', 'Average precision', 'PR AUC (trapezoidal)', 'Precision', 'Recall']].agg(['mean', 'std'])
    summary.columns = [' '.join(c) for c in summary.columns]
    summary.to_csv(out / 'nested_cv_summary.csv')
    print(f'Additional results saved to {out}', flush=True)


if __name__ == '__main__':
    main()