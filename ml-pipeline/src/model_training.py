"""
Model Training and Evaluation with 8 Classification Algorithms
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (
    RandomForestClassifier, 
    GradientBoostingClassifier,
    AdaBoostClassifier,
    ExtraTreesClassifier
)
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, average_precision_score
)
from sklearn.preprocessing import StandardScaler
import time
from typing import Dict, Tuple, Any, List
import copy


class ModelTrainer:
    """Train and evaluate models with different sampling strategies"""
    
    def __init__(self):
        self.scaler = StandardScaler()
        self.model_configs = {
            'logistic_regression': lambda: LogisticRegression(max_iter=1000, random_state=42),
            'random_forest': lambda: RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1),
            'xgboost': lambda: XGBClassifier(n_estimators=100, max_depth=6, random_state=42, eval_metric='logloss', verbosity=0),
            'gradient_boosting': lambda: GradientBoostingClassifier(n_estimators=100, max_depth=5, random_state=42),
            'adaboost': lambda: AdaBoostClassifier(n_estimators=100, random_state=42, algorithm='SAMME'),
            'extra_trees': lambda: ExtraTreesClassifier(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1),
            'knn': lambda: KNeighborsClassifier(n_neighbors=5, n_jobs=-1),
            'svm': lambda: SVC(kernel='rbf', probability=True, random_state=42, max_iter=1000),
        }
        
        # Models that support feature importance
        self.tree_models = ['random_forest', 'xgboost', 'gradient_boosting', 'adaboost', 'extra_trees']
    
    def get_model(self, model_name: str):
        """Get a fresh model instance"""
        if model_name in self.model_configs:
            return self.model_configs[model_name]()
        raise ValueError(f"Unknown model: {model_name}")
    
    def extract_feature_importance(self, model, feature_names: List[str], model_name: str) -> Dict:
        """Extract feature importance from tree-based models"""
        if model_name not in self.tree_models:
            return {}
        
        try:
            if hasattr(model, 'feature_importances_'):
                importances = model.feature_importances_
                importance_dict = {
                    'features': feature_names,
                    'importances': importances.tolist(),
                    'sorted': sorted(
                        zip(feature_names, importances),
                        key=lambda x: x[1],
                        reverse=True
                    )
                }
                return importance_dict
        except Exception as e:
            print(f"Error extracting feature importance: {e}")
        return {}
    
    def train_and_evaluate(
        self, 
        X_train: pd.DataFrame, 
        y_train: pd.Series,
        X_test: pd.DataFrame,
        y_test: pd.Series,
        model_name: str = 'xgboost'
    ) -> Tuple[Dict[str, Any], Any]:
        """
        Train model and evaluate on test set
        Returns comprehensive metrics including confusion matrix details
        """
        
        # Create fresh scaler for each training run
        scaler = StandardScaler()
        
        # Get feature names before scaling
        feature_names = list(X_train.columns)
        
        # Scale features
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # Get a fresh model instance
        model = self.get_model(model_name)
        
        # Train with timing
        start_time = time.time()
        model.fit(X_train_scaled, y_train)
        training_time = time.time() - start_time
        
        # Predictions
        y_pred = model.predict(X_test_scaled)
        y_proba = model.predict_proba(X_test_scaled)[:, 1]
        
        # Calculate metrics
        metrics = {
            'model_name': model_name,
            'training_samples': len(X_train),
            'test_samples': len(X_test),
            'training_time_seconds': round(training_time, 3),
            'accuracy': round(accuracy_score(y_test, y_pred), 4),
            'precision': round(precision_score(y_test, y_pred, zero_division=0), 4),
            'recall': round(recall_score(y_test, y_pred, zero_division=0), 4),
            'f1_score': round(f1_score(y_test, y_pred, zero_division=0), 4),
            'roc_auc': round(roc_auc_score(y_test, y_proba), 4),
            'average_precision': round(average_precision_score(y_test, y_proba), 4),
        }
        
        # Confusion matrix with detailed breakdown
        cm = confusion_matrix(y_test, y_pred)
        tn, fp, fn, tp = cm.ravel()
        
        metrics['confusion_matrix'] = cm.tolist()
        metrics['true_negatives'] = int(tn)
        metrics['false_positives'] = int(fp)
        metrics['false_negatives'] = int(fn)
        metrics['true_positives'] = int(tp)
        
        # Calculate rates (important for fraud detection)
        total = tn + fp + fn + tp
        metrics['fn_rate'] = round(fn / (fn + tp) if (fn + tp) > 0 else 0, 4)  # Miss rate
        metrics['fp_rate'] = round(fp / (fp + tn) if (fp + tn) > 0 else 0, 4)  # False alarm rate
        metrics['tn_rate'] = round(tn / (tn + fp) if (tn + fp) > 0 else 0, 4)  # Specificity
        metrics['tp_rate'] = round(tp / (tp + fn) if (tp + fn) > 0 else 0, 4)  # Sensitivity/Recall
        
        # Extract feature importance for tree-based models
        feature_importance = self.extract_feature_importance(model, feature_names, model_name)
        if feature_importance:
            metrics['feature_importance'] = feature_importance
        
        return metrics, model
    
    def train_all_models(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_test: pd.DataFrame,
        y_test: pd.Series,
        models_to_train: List[str] = None
    ) -> Tuple[pd.DataFrame, Dict]:
        """Train all models and return comparative results"""
        
        if models_to_train is None:
            models_to_train = list(self.model_configs.keys())
        
        all_results = []
        detailed_results = {}
        
        for model_name in models_to_train:
            print(f"\nTraining {model_name}...")
            try:
                metrics, model = self.train_and_evaluate(
                    X_train, y_train, X_test, y_test, model_name
                )
                all_results.append(metrics)
                detailed_results[model_name] = metrics
                
                print(f"  F1: {metrics['f1_score']:.4f} | Recall: {metrics['recall']:.4f} | FN Rate: {metrics['fn_rate']:.4f}")
            except Exception as e:
                print(f"  Error training {model_name}: {e}")
        
        summary_df = pd.DataFrame(all_results)
        return summary_df, detailed_results
    
    def run_sampling_comparison(
        self,
        sampling_results: Dict[str, Tuple[pd.DataFrame, pd.Series]],
        X_test: pd.DataFrame,
        y_test: pd.Series,
        model_name: str = 'xgboost'
    ) -> Tuple[pd.DataFrame, Dict]:
        """
        Run model training for each sampling strategy and compare results
        """
        
        all_results = []
        detailed_results = {}
        
        for strategy_name, (X_train, y_train) in sampling_results.items():
            print(f"\nTraining with {strategy_name}...")
            
            metrics, model = self.train_and_evaluate(
                X_train, y_train, X_test, y_test, model_name
            )
            
            metrics['sampling_strategy'] = strategy_name
            all_results.append(metrics)
            detailed_results[strategy_name] = metrics
            
            print(f"  Accuracy: {metrics['accuracy']:.4f}")
            print(f"  Precision: {metrics['precision']:.4f}")
            print(f"  Recall: {metrics['recall']:.4f}")
            print(f"  F1 Score: {metrics['f1_score']:.4f}")
            print(f"  ROC AUC: {metrics['roc_auc']:.4f}")
        
        # Create summary dataframe
        summary_cols = [
            'sampling_strategy', 'training_samples', 'accuracy', 
            'precision', 'recall', 'f1_score', 'roc_auc', 
            'average_precision', 'training_time_seconds'
        ]
        
        summary_df = pd.DataFrame(all_results)[summary_cols]
        
        return summary_df, detailed_results
