"""
Active Learning with Uncertainty Sampling
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
from sklearn.metrics import f1_score, roc_auc_score, precision_score, recall_score
from typing import Tuple, List, Dict
import time


class ActiveLearner:
    """
    Active Learning implementation using uncertainty sampling
    """
    
    def __init__(self, df: pd.DataFrame, target_col: str = 'is_laundered'):
        self.df = df.copy()
        self.target_col = target_col
        self.feature_cols = [
            'amount', 'sender_account_age_days', 'receiver_account_age_days',
            'sender_transaction_count_30d', 'receiver_transaction_count_30d',
            'sender_avg_transaction_amount', 'is_international', 'is_high_risk_country',
            'time_since_last_transaction_hrs', 'transaction_hour', 'transaction_day_of_week',
            'amount_deviation_from_avg', 'is_round_amount'
        ]
        self.scaler = StandardScaler()
        self.iteration_results = []
        self.uncertainty_history = []
        
    def calculate_entropy(self, probabilities: np.ndarray) -> np.ndarray:
        """
        Calculate prediction entropy (uncertainty measure)
        Higher entropy = more uncertain
        """
        # Avoid log(0)
        probabilities = np.clip(probabilities, 1e-10, 1 - 1e-10)
        
        # Binary classification entropy
        entropy = -(
            probabilities * np.log2(probabilities) + 
            (1 - probabilities) * np.log2(1 - probabilities)
        )
        
        return entropy
    
    def get_most_uncertain_samples(
        self, 
        model, 
        X_pool: pd.DataFrame, 
        n_samples: int
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get indices of most uncertain samples in the pool
        """
        # Scale features
        X_pool_scaled = self.scaler.transform(X_pool)
        
        # Get prediction probabilities
        probabilities = model.predict_proba(X_pool_scaled)[:, 1]
        
        # Calculate entropy
        entropy = self.calculate_entropy(probabilities)
        
        # Get indices of highest entropy samples
        uncertain_indices = np.argsort(entropy)[-n_samples:]
        
        return uncertain_indices, entropy
    
    def run_active_learning_loop(
        self,
        initial_sample_size: int = 5000,
        samples_per_iteration: int = 2000,
        n_iterations: int = 10,
        test_size: float = 0.2
    ) -> pd.DataFrame:
        """
        Run the active learning loop
        """
        
        print(f"\nStarting Active Learning")
        print(f"  Initial sample: {initial_sample_size:,}")
        print(f"  Samples per iteration: {samples_per_iteration:,}")
        print(f"  Iterations: {n_iterations}")
        
        # Split into train pool and test set
        train_pool, test_data = train_test_split(
            self.df,
            test_size=test_size,
            stratify=self.df[self.target_col],
            random_state=42
        )
        
        X_test = test_data[self.feature_cols]
        y_test = test_data[self.target_col]
        
        # Initial random sample (stratified)
        initial_sample, remaining_pool = train_test_split(
            train_pool,
            train_size=initial_sample_size,
            stratify=train_pool[self.target_col],
            random_state=42
        )
        
        # Current training set
        current_train = initial_sample.copy()
        pool = remaining_pool.copy().reset_index(drop=True)
        
        results = []
        
        # Initial model (Iteration 0)
        print(f"\n--- Iteration 0 (Initial) ---")
        model, metrics = self._train_and_evaluate(current_train, X_test, y_test)
        metrics['iteration'] = 0
        metrics['training_samples'] = len(current_train)
        metrics['pool_remaining'] = len(pool)
        metrics['sampling_method'] = 'initial_stratified'
        results.append(metrics)
        
        print(f"  Training samples: {len(current_train):,}")
        print(f"  F1 Score: {metrics['f1_score']:.4f}")
        print(f"  ROC AUC: {metrics['roc_auc']:.4f}")
        
        # Active learning iterations
        for iteration in range(1, n_iterations + 1):
            print(f"\n--- Iteration {iteration} ---")
            
            if len(pool) < samples_per_iteration:
                print("  Pool exhausted!")
                break
            
            # Get most uncertain samples
            X_pool = pool[self.feature_cols]
            uncertain_indices, entropy = self.get_most_uncertain_samples(
                model, X_pool, samples_per_iteration
            )
            
            # Store uncertainty data for visualization
            self._store_uncertainty_data(pool, entropy, iteration)
            
            # Add uncertain samples to training set
            uncertain_samples = pool.iloc[uncertain_indices]
            current_train = pd.concat([current_train, uncertain_samples], ignore_index=True)
            
            # Remove from pool
            pool = pool.drop(pool.index[uncertain_indices]).reset_index(drop=True)
            
            # Retrain model
            model, metrics = self._train_and_evaluate(current_train, X_test, y_test)
            metrics['iteration'] = iteration
            metrics['training_samples'] = len(current_train)
            metrics['pool_remaining'] = len(pool)
            metrics['sampling_method'] = 'uncertainty'
            metrics['avg_entropy_selected'] = float(entropy[uncertain_indices].mean())
            results.append(metrics)
            
            print(f"  Training samples: {len(current_train):,}")
            print(f"  Avg entropy of selected: {metrics['avg_entropy_selected']:.4f}")
            print(f"  F1 Score: {metrics['f1_score']:.4f}")
            print(f"  ROC AUC: {metrics['roc_auc']:.4f}")
        
        # Also run random sampling comparison
        print("\n--- Random Sampling Comparison ---")
        random_results = self._run_random_baseline(
            train_pool, X_test, y_test, 
            initial_sample_size, samples_per_iteration, n_iterations
        )
        
        self.iteration_results = results
        self.random_results = random_results
        
        # Combine results
        results_df = pd.DataFrame(results)
        random_df = pd.DataFrame(random_results)
        random_df['sampling_method'] = 'random_baseline'
        
        combined = pd.concat([results_df, random_df], ignore_index=True)
        
        return combined
    
    def _train_and_evaluate(
        self, 
        train_data: pd.DataFrame,
        X_test: pd.DataFrame,
        y_test: pd.Series
    ) -> Tuple[XGBClassifier, Dict]:
        """Train model and return metrics"""
        
        X_train = train_data[self.feature_cols]
        y_train = train_data[self.target_col]
        
        # Scale
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Train
        model = XGBClassifier(
            n_estimators=100, 
            max_depth=6, 
            random_state=42,
            eval_metric='logloss',
            verbosity=0
        )
        
        start_time = time.time()
        model.fit(X_train_scaled, y_train)
        training_time = time.time() - start_time
        
        # Evaluate
        y_pred = model.predict(X_test_scaled)
        y_proba = model.predict_proba(X_test_scaled)[:, 1]
        
        metrics = {
            'f1_score': round(f1_score(y_test, y_pred, zero_division=0), 4),
            'roc_auc': round(roc_auc_score(y_test, y_proba), 4),
            'precision': round(precision_score(y_test, y_pred, zero_division=0), 4),
            'recall': round(recall_score(y_test, y_pred, zero_division=0), 4),
            'training_time': round(training_time, 3),
            'class_1_in_train': int((y_train == 1).sum()),
            'class_1_ratio': round((y_train == 1).mean(), 4)
        }
        
        return model, metrics
    
    def _run_random_baseline(
        self,
        train_pool: pd.DataFrame,
        X_test: pd.DataFrame,
        y_test: pd.Series,
        initial_size: int,
        samples_per_iter: int,
        n_iterations: int
    ) -> List[Dict]:
        """Run random sampling baseline for comparison"""
        
        results = []
        pool = train_pool.copy()
        
        for iteration in range(n_iterations + 1):
            sample_size = initial_size + (iteration * samples_per_iter)
            
            if sample_size > len(pool):
                break
            
            # Random sample
            sample = pool.sample(n=sample_size, random_state=42)
            
            _, metrics = self._train_and_evaluate(sample, X_test, y_test)
            metrics['iteration'] = iteration
            metrics['training_samples'] = sample_size
            results.append(metrics)
        
        return results
    
    def _store_uncertainty_data(
        self, 
        pool: pd.DataFrame, 
        entropy: np.ndarray, 
        iteration: int
    ):
        """Store uncertainty data for visualization"""
        
        # Sample for visualization (too many points otherwise)
        sample_size = min(10000, len(pool))
        sample_indices = np.random.choice(len(pool), size=sample_size, replace=False)
        
        viz_data = pool.iloc[sample_indices][self.feature_cols].copy()
        viz_data['entropy'] = entropy[sample_indices]
        viz_data['iteration'] = iteration
        
        self.uncertainty_history.append(viz_data)
    
    def get_uncertainty_visualization_data(self) -> pd.DataFrame:
        """Get combined uncertainty data for visualization"""
        if not self.uncertainty_history:
            return pd.DataFrame()
        return pd.concat(self.uncertainty_history, ignore_index=True)
