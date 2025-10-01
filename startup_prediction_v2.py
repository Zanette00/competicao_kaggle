"""
Startup Success Prediction - Target: accuracy >= 0.8000
Specs: Python + NumPy, Pandas, Scikit-Learn only
"""

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import StratifiedKFold, RandomizedSearchCV, cross_val_predict
from sklearn.preprocessing import StandardScaler, PowerTransformer, OneHotEncoder, OrdinalEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import (
    HistGradientBoostingClassifier, GradientBoostingClassifier,
    RandomForestClassifier, ExtraTreesClassifier, VotingClassifier, StackingClassifier
)
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.feature_selection import SelectKBest, mutual_info_classif

# Seeds
SEEDS = [13, 42, 2023, 2024, 2025]

# 1) Ingestão e checagens
def load_and_check():
    train = pd.read_csv('campeonato-inteli-modulo3-2025/train.csv')
    test = pd.read_csv('campeonato-inteli-modulo3-2025/test.csv')
    sample_sub = pd.read_csv('campeonato-inteli-modulo3-2025/sample_submission.csv')
    
    print("=" * 60)
    print("DATASET INFO")
    print("=" * 60)
    print(f"Train shape: {train.shape}")
    print(f"Test shape: {test.shape}")
    
    # Detectar target e ID
    target = 'labels'
    id_col = 'id'
    
    # Sanity checks
    print(f"\nTarget distribution:")
    print(train[target].value_counts(normalize=True))
    print(f"\nMissing values (>0):")
    missing = train.isnull().sum()
    print(missing[missing > 0])
    print(f"\nDuplicates: {train.duplicated().sum()}")
    
    return train, test, sample_sub, target, id_col

# 2) Tipagem
def detect_types(df, id_col, target):
    X = df.drop([id_col, target], axis=1) if target in df.columns else df.drop([id_col], axis=1)
    
    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
    
    # Remover constantes
    for col in num_cols[:]:
        if X[col].nunique() <= 1:
            num_cols.remove(col)
    
    return num_cols, cat_cols

# 3) Transformers customizados
class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Feature engineering: ratios, logs, bins, flags"""
    
    def __init__(self):
        self.cols = None
    
    def fit(self, X, y=None):
        self.cols = X.columns.tolist()
        return self
    
    def transform(self, X):
        X = pd.DataFrame(X, columns=self.cols) if not isinstance(X, pd.DataFrame) else X.copy()
        
        # Missing flags (>5%)
        for col in X.columns:
            if X[col].isnull().mean() > 0.05:
                X[f'isna_{col}'] = X[col].isnull().astype(int)
        
        # Razões e densidades
        if 'funding_total_usd' in X.columns and 'funding_rounds' in X.columns:
            X['funding_per_round'] = X['funding_total_usd'] / (X['funding_rounds'] + 1)
        
        if 'funding_total_usd' in X.columns and 'age_last_funding_year' in X.columns:
            X['funding_per_year'] = X['funding_total_usd'] / (X['age_last_funding_year'].fillna(1) + 1)
        
        if 'relationships' in X.columns and 'funding_total_usd' in X.columns:
            X['funding_per_relationship'] = X['funding_total_usd'] / (X['relationships'] + 1)
        
        # Logs (skew > 1)
        for col in ['funding_total_usd', 'relationships', 'milestones']:
            if col in X.columns:
                if X[col].skew() > 1:
                    X[f'{col}_log1p'] = np.log1p(X[col])
        
        # Interações top
        if 'funding_total_usd' in X.columns and 'relationships' in X.columns:
            X['fund_x_rel'] = X['funding_total_usd'] * X['relationships']
        
        # Progressão de rounds
        round_cols = ['has_roundA', 'has_roundB', 'has_roundC', 'has_roundD']
        if all(c in X.columns for c in round_cols):
            X['round_progression'] = (
                X['has_roundA'] * 1 +
                X['has_roundB'] * 4 +
                X['has_roundC'] * 16 +
                X['has_roundD'] * 64
            )
            X['reached_late_stage'] = X[['has_roundC', 'has_roundD']].max(axis=1)
        
        # Clip outliers (99th percentile)
        if 'funding_total_usd' in X.columns:
            p99 = X['funding_total_usd'].quantile(0.99)
            X['funding_total_usd'] = X['funding_total_usd'].clip(upper=p99)
        
        return X

class RareGrouper(BaseEstimator, TransformerMixin):
    """Group rare categories (<1% freq) to __OTHER__"""
    
    def __init__(self, threshold=0.01):
        self.threshold = threshold
        self.rare_map = {}
    
    def fit(self, X, y=None):
        if isinstance(X, pd.DataFrame):
            for col in X.select_dtypes(include=['object']).columns:
                freq = X[col].value_counts(normalize=True)
                self.rare_map[col] = freq[freq < self.threshold].index.tolist()
        return self
    
    def transform(self, X):
        X = X.copy()
        if isinstance(X, pd.DataFrame):
            for col, rare_cats in self.rare_map.items():
                if col in X.columns:
                    X[col] = X[col].apply(lambda x: '__OTHER__' if x in rare_cats else x)
        return X

class TargetEncoder(BaseEstimator, TransformerMixin):
    """Target encoding with KFold to prevent leakage"""
    
    def __init__(self, cv=5, random_state=42):
        self.cv = cv
        self.random_state = random_state
        self.encodings = {}
        self.global_mean = None
    
    def fit(self, X, y):
        self.global_mean = y.mean()
        
        if not isinstance(X, pd.DataFrame):
            return self
        
        cat_cols = X.select_dtypes(include=['object']).columns
        kf = StratifiedKFold(n_splits=self.cv, shuffle=True, random_state=self.random_state)
        
        for col in cat_cols:
            col_map = {}
            for train_idx, _ in kf.split(X, y):
                X_fold = X.iloc[train_idx]
                y_fold = y.iloc[train_idx]
                
                for cat in X_fold[col].unique():
                    if cat not in col_map:
                        col_map[cat] = []
                    col_map[cat].append(y_fold[X_fold[col] == cat].mean())
            
            self.encodings[col] = {cat: np.mean(means) for cat, means in col_map.items()}
        
        return self
    
    def transform(self, X):
        X = X.copy()
        
        if not isinstance(X, pd.DataFrame):
            return X
        
        for col, mapping in self.encodings.items():
            if col in X.columns:
                X[f'{col}_target'] = X[col].map(mapping).fillna(self.global_mean)
                X = X.drop(columns=[col])
        
        return X

# 4) Pipeline builder
def build_pipeline(strategy='target', scaled=False):
    """Build preprocessing + model pipeline"""
    
    num_transformer = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', PowerTransformer() if scaled else 'passthrough')
    ])
    
    if strategy == 'target':
        cat_transformer = Pipeline([
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('rare', RareGrouper(threshold=0.01)),
            ('target', TargetEncoder())
        ])
    elif strategy == 'onehot':
        cat_transformer = Pipeline([
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('rare', RareGrouper(threshold=0.01)),
            ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
        ])
    elif strategy == 'ordinal':
        cat_transformer = Pipeline([
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('rare', RareGrouper(threshold=0.01)),
            ('ordinal', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1))
        ])
    else:  # count
        cat_transformer = Pipeline([
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('rare', RareGrouper(threshold=0.01))
        ])
    
    return num_transformer, cat_transformer

# 5) Models and param grids
def get_models_and_params():
    models = {
        'HGB': (
            HistGradientBoostingClassifier(early_stopping=True, validation_fraction=0.1, random_state=42),
            {
                'clf__learning_rate': [0.02, 0.05, 0.1],
                'clf__max_depth': [None, 5, 7],
                'clf__max_leaf_nodes': [31, 63],
                'clf__min_samples_leaf': [10, 20, 50],
                'clf__l2_regularization': [0.0, 1e-3, 1e-2]
            }
        ),
        'RF': (
            RandomForestClassifier(random_state=42, n_jobs=-1),
            {
                'clf__n_estimators': [600, 1000],
                'clf__max_depth': [None, 12, 16],
                'clf__min_samples_leaf': [1, 2, 5],
                'clf__max_features': ['sqrt', 0.5],
                'clf__class_weight': [None, 'balanced']
            }
        ),
        'ET': (
            ExtraTreesClassifier(random_state=42, n_jobs=-1),
            {
                'clf__n_estimators': [600, 1000],
                'clf__max_depth': [None, 12],
                'clf__min_samples_leaf': [1, 2, 5],
                'clf__max_features': ['sqrt', None],
                'clf__class_weight': [None, 'balanced']
            }
        ),
        'LR': (
            LogisticRegression(max_iter=2000, solver='lbfgs', random_state=42),
            {
                'clf__C': [0.1, 0.3, 1, 3, 10],
                'clf__class_weight': [None, 'balanced']
            }
        )
    }
    
    return models

# 6) Threshold optimization
def optimize_threshold(y_true, y_proba):
    thresholds = np.linspace(0.3, 0.7, 81)
    best_acc = 0
    best_t = 0.5
    
    for t in thresholds:
        acc = accuracy_score(y_true, (y_proba >= t).astype(int))
        if acc > best_acc:
            best_acc = acc
            best_t = t
    
    return best_t, best_acc

# 7) Main training loop
def main():
    print("\n" + "=" * 60)
    print("STARTUP SUCCESS PREDICTION - TARGET: >=80%")
    print("=" * 60 + "\n")
    
    # Load data
    train, test, sample_sub, target, id_col = load_and_check()
    
    # Detect types
    num_cols, cat_cols = detect_types(train, id_col, target)
    print(f"\nNumeric features: {len(num_cols)}")
    print(f"Categorical features: {len(cat_cols)}")
    
    # Prepare data
    X_train = train.drop([id_col, target], axis=1)
    y_train = train[target]
    X_test = test.drop([id_col], axis=1)
    
    # Results storage
    all_results = []
    
    # Get models
    models_dict = get_models_and_params()
    
    # Encoding strategies to test
    strategies = ['target', 'onehot']
    
    print("\n" + "=" * 60)
    print("TRAINING & EVALUATION")
    print("=" * 60)
    
    for seed in SEEDS[:3]:  # Use 3 seeds for speed
        print(f"\nSeed: {seed}")
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        
        for strategy in strategies:
            for model_name, (model, params) in models_dict.items():
                
                # Skip scaling for tree models
                needs_scaling = model_name in ['LR', 'SVC']
                
                # Build pipeline
                num_trans, cat_trans = build_pipeline(strategy, scaled=needs_scaling)
                
                preprocessor = ColumnTransformer([
                    ('num', num_trans, num_cols),
                    ('cat', cat_trans, cat_cols)
                ], remainder='drop')
                
                pipe = Pipeline([
                    ('fe', FeatureEngineer()),
                    ('prep', preprocessor),
                    ('clf', model)
                ])
                
                # RandomizedSearch
                search = RandomizedSearchCV(
                    pipe, params, n_iter=30, cv=cv,
                    scoring='accuracy', n_jobs=-1, random_state=seed
                )
                
                try:
                    search.fit(X_train, y_train)
                    
                    # OOF predictions
                    oof_proba = cross_val_predict(
                        search.best_estimator_, X_train, y_train,
                        cv=cv, method='predict_proba', n_jobs=-1
                    )[:, 1]
                    
                    # Optimize threshold
                    best_t, best_acc = optimize_threshold(y_train, oof_proba)
                    
                    all_results.append({
                        'seed': seed,
                        'strategy': strategy,
                        'model': model_name,
                        'cv_score': search.best_score_,
                        'threshold': best_t,
                        'oof_acc': best_acc,
                        'estimator': search.best_estimator_
                    })
                    
                    print(f"  {strategy:8s} + {model_name:4s}: CV={search.best_score_:.4f}, "
                          f"OOF={best_acc:.4f} (t={best_t:.3f})")
                
                except Exception as e:
                    print(f"  {strategy:8s} + {model_name:4s}: FAILED - {str(e)[:50]}")
    
    # Find best model
    print("\n" + "=" * 60)
    print("BEST MODELS")
    print("=" * 60)
    
    results_df = pd.DataFrame(all_results)
    top_results = results_df.nlargest(5, 'oof_acc')
    
    for idx, row in top_results.iterrows():
        print(f"{row['model']:4s} + {row['strategy']:8s}: {row['oof_acc']:.4f} "
              f"(seed={row['seed']}, t={row['threshold']:.3f})")
    
    # Select best
    best = results_df.loc[results_df['oof_acc'].idxmax()]
    print(f"\nBest: {best['model']} + {best['strategy']} = {best['oof_acc']:.4f}")
    
    # Try ensemble if not >= 0.80
    if best['oof_acc'] < 0.80:
        print("\n" + "=" * 60)
        print("TRYING ENSEMBLE")
        print("=" * 60)
        
        # Get top 3 diverse models
        top_models = results_df.nlargest(3, 'oof_acc')
        
        estimators = [(f"model_{i}", row['estimator']) 
                     for i, (_, row) in enumerate(top_models.iterrows())]
        
        ensemble = VotingClassifier(estimators=estimators, voting='soft')
        
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        oof_proba = cross_val_predict(
            ensemble, X_train, y_train, cv=cv,
            method='predict_proba', n_jobs=-1
        )[:, 1]
        
        best_t, best_acc = optimize_threshold(y_train, oof_proba)
        
        print(f"Ensemble OOF: {best_acc:.4f} (t={best_t:.3f})")
        
        if best_acc > best['oof_acc']:
            print("Ensemble is better!")
            final_model = ensemble
            final_threshold = best_t
            final_score = best_acc
        else:
            final_model = best['estimator']
            final_threshold = best['threshold']
            final_score = best['oof_acc']
    else:
        final_model = best['estimator']
        final_threshold = best['threshold']
        final_score = best['oof_acc']
    
    # Final training and prediction
    print("\n" + "=" * 60)
    print("FINAL MODEL TRAINING")
    print("=" * 60)
    
    final_model.fit(X_train, y_train)
    test_proba = final_model.predict_proba(X_test)[:, 1]
    test_pred = (test_proba >= final_threshold).astype(int)
    
    # Create submission
    submission = sample_sub.copy()
    submission['labels'] = test_pred
    submission.to_csv('submission_v2.csv', index=False)
    
    # Final report
    print("\n" + "=" * 60)
    print("FINAL RESULTS")
    print("=" * 60)
    print(f"Score: {final_score:.4f}")
    print(f"Threshold: {final_threshold:.3f}")
    print(f"File: submission_v2.csv")
    
    if final_score >= 0.80:
        print("\nSUCCESS: Target >=80% achieved!")
    else:
        print(f"\nGap to 80%: {0.80 - final_score:.4f}")
    
    print("=" * 60)
    
    return submission, final_score

if __name__ == "__main__":
    submission, score = main()

