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


if __name__ == '__main__':
    main()