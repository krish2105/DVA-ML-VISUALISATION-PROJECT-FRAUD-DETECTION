"""
Run all sampling experiments and save results
Trains 8 classification models with confusion matrix and feature importance
"""

import sys
import os

# Add src path for both Docker and local development
sys.path.append('/app/src')
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

import pandas as pd
import json
from sampling_strategies import SamplingStrategies, compare_sample_distributions  # type: ignore
from model_training import ModelTrainer  # type: ignore
from active_learning import ActiveLearner  # type: ignore

# Paths
DATA_PATH = "/app/data/transactions.parquet"
RESULTS_PATH = "/app/results"

# Models to train (prioritizing low false negatives)
MODELS_TO_TRAIN = [
    'xgboost',
    'random_forest', 
    'gradient_boosting',
    'extra_trees',
    'adaboost',
    'logistic_regression',
    'knn',
    'svm'
]


def run_part1_experiments():
    """Part 1: Sampling Strategy Comparison with All Models"""
    
    print("="*60)
    print("PART 1: SAMPLING STRATEGY COMPARISON")
    print("="*60)
    
    # Load data
    print("\nLoading data...")
    df = pd.read_parquet(DATA_PATH)
    print(f"Loaded {len(df):,} records")
    
    # Initialize
    sampler = SamplingStrategies(df)
    trainer = ModelTrainer()
    
    # Get test set (held out from all experiments)
    X_test, y_test = sampler.get_full_test_set(test_size=0.2)
    print(f"Test set: {len(X_test):,} samples")
    
    # Sample sizes to compare
    sample_sizes = [10000, 50000, 100000]
    
    all_results = []
    all_confusion_matrices = []
    all_feature_importance = {}
    
    for sample_size in sample_sizes:
        print(f"\n{'='*40}")
        print(f"Sample Size: {sample_size:,}")
        print(f"{'='*40}")
        
        # Generate samples with different strategies
        sampling_results = {
            'random': sampler.random_sampling(sample_size),
            'stratified': sampler.stratified_sampling(sample_size),
            'cluster_based': sampler.cluster_based_sampling(sample_size)
        }
        
        # Compare distributions
        dist_comparison = compare_sample_distributions(sampling_results)
        print("\nSample Distributions:")
        print(dist_comparison.to_string(index=False))
        
        # For each sampling strategy, train all models
        for strategy_name, (X_train, y_train) in sampling_results.items():
            print(f"\n--- Strategy: {strategy_name} ---")
            
            # Train all models
            summary_df, detailed_results = trainer.train_all_models(
                X_train, y_train, X_test, y_test,
                models_to_train=MODELS_TO_TRAIN
            )
            
            # Add metadata
            summary_df['sampling_strategy'] = strategy_name
            summary_df['sample_size'] = sample_size
            all_results.append(summary_df)
            
            # Collect confusion matrices
            for model_name, metrics in detailed_results.items():
                cm_data = {
                    'model_name': model_name,
                    'sampling_strategy': strategy_name,
                    'sample_size': sample_size,
                    'true_positives': metrics['true_positives'],
                    'true_negatives': metrics['true_negatives'],
                    'false_positives': metrics['false_positives'],
                    'false_negatives': metrics['false_negatives'],
                    'fn_rate': metrics['fn_rate'],
                    'fp_rate': metrics['fp_rate'],
                    'recall': metrics['recall'],
                    'precision': metrics['precision'],
                    'f1_score': metrics['f1_score']
                }
                all_confusion_matrices.append(cm_data)
                
                # Collect feature importance
                if 'feature_importance' in metrics:
                    key = f"{strategy_name}_{model_name}_{sample_size}"
                    all_feature_importance[key] = {
                        'model_name': model_name,
                        'sampling_strategy': strategy_name,
                        'sample_size': sample_size,
                        'importance': metrics['feature_importance']['sorted'][:15]
                    }
    
    # Combine all results
    final_results = pd.concat(all_results, ignore_index=True)
    final_results.to_csv(f"{RESULTS_PATH}/part1_summary.csv", index=False)
    
    # Save confusion matrices
    cm_df = pd.DataFrame(all_confusion_matrices)
    cm_df.to_csv(f"{RESULTS_PATH}/confusion_matrices.csv", index=False)
    
    # Save feature importance
    with open(f"{RESULTS_PATH}/feature_importance.json", 'w') as f:
        json.dump(all_feature_importance, f, indent=2)
    
    # Find best models by lowest FN rate
    print("\n" + "="*60)
    print("BEST MODELS BY LOWEST FALSE NEGATIVE RATE")
    print("="*60)
    
    for strategy in ['random', 'stratified', 'cluster_based']:
        strategy_data = cm_df[cm_df['sampling_strategy'] == strategy]
        best = strategy_data.loc[strategy_data['fn_rate'].idxmin()]
        print(f"\n{strategy.upper()}:")
        print(f"  Best Model: {best['model_name']}")
        print(f"  FN Rate: {best['fn_rate']:.4f}")
        print(f"  Recall: {best['recall']:.4f}")
    
    return final_results


def run_model_comparison():
    """Run comprehensive model comparison"""
    
    print("\n" + "="*60)
    print("COMPREHENSIVE MODEL COMPARISON")
    print("="*60)
    
    df = pd.read_parquet(DATA_PATH)
    sampler = SamplingStrategies(df)
    trainer = ModelTrainer()
    
    X_train, y_train = sampler.stratified_sampling(50000)
    X_test, y_test = sampler.get_full_test_set(test_size=0.2)
    
    summary_df, detailed_results = trainer.train_all_models(
        X_train, y_train, X_test, y_test,
        models_to_train=MODELS_TO_TRAIN
    )
    
    summary_df.to_csv(f"{RESULTS_PATH}/model_comparison.csv", index=False)
    
    detailed_for_json = {}
    for model_name, metrics in detailed_results.items():
        result = {k: v for k, v in metrics.items()}
        if 'feature_importance' in result:
            result['feature_importance'] = result['feature_importance']['sorted'][:15]
        detailed_for_json[model_name] = result
    
    with open(f"{RESULTS_PATH}/model_comparison_detailed.json", 'w') as f:
        json.dump(detailed_for_json, f, indent=2)
    
    return summary_df


def run_part2_experiments():
    """Part 2: Active Learning"""
    
    print("\n" + "="*60)
    print("PART 2: ACTIVE LEARNING WITH UNCERTAINTY SAMPLING")
    print("="*60)
    
    df = pd.read_parquet(DATA_PATH)
    learner = ActiveLearner(df)
    
    results = learner.run_active_learning_loop(
        initial_sample_size=5000,
        samples_per_iteration=2000,
        n_iterations=10,
        test_size=0.2
    )
    
    results.to_csv(f"{RESULTS_PATH}/part2_active_learning.csv", index=False)
    
    uncertainty_data = learner.get_uncertainty_visualization_data()
    uncertainty_data.to_csv(f"{RESULTS_PATH}/part2_uncertainty_data.csv", index=False)
    
    print(results.to_string(index=False))
    return results


if __name__ == "__main__":
    os.makedirs(RESULTS_PATH, exist_ok=True)
    
    part1_results = run_part1_experiments()
    model_comparison = run_model_comparison()
    part2_results = run_part2_experiments()
    
    print("\n" + "="*60)
    print("ALL EXPERIMENTS COMPLETE")
    print(f"Results saved to {RESULTS_PATH}/")
    print("="*60)
