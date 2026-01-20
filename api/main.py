"""
FastAPI Backend for ML Visualization Dashboard
Enhanced with confusion matrix, feature importance, and model comparison endpoints
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import pandas as pd
import json
import os
from typing import Optional

app = FastAPI(title="ML Visualization API", version="2.0.0")

# CORS for Next.js frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://dashboard:3000", "*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Paths
RESULTS_PATH = "/app/results"
DATA_PATH = "/app/data"


@app.get("/")
async def root():
    return {"status": "healthy", "service": "ML Visualization API", "version": "2.0.0"}


@app.get("/api/part1/summary")
async def get_part1_summary():
    """Get Part 1 sampling comparison summary with all models"""
    try:
        df = pd.read_csv(f"{RESULTS_PATH}/part1_summary.csv")
        df = df.fillna(0)
        return df.to_dict(orient="records")
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Part 1 results not found.")


@app.get("/api/confusion-matrices")
async def get_confusion_matrices(
    model_name: Optional[str] = None,
    sampling_strategy: Optional[str] = None,
    sample_size: Optional[int] = None
):
    """Get confusion matrix data for all models and sampling strategies"""
    try:
        df = pd.read_csv(f"{RESULTS_PATH}/confusion_matrices.csv")
        
        if model_name:
            df = df[df['model_name'] == model_name]
        if sampling_strategy:
            df = df[df['sampling_strategy'] == sampling_strategy]
        if sample_size:
            df = df[df['sample_size'] == sample_size]
        
        return df.to_dict(orient="records")
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Confusion matrices not found.")


@app.get("/api/feature-importance")
async def get_feature_importance(
    model_name: Optional[str] = None,
    sampling_strategy: Optional[str] = None
):
    """Get feature importance data from tree-based models as flat array"""
    try:
        with open(f"{RESULTS_PATH}/feature_importance.json", 'r') as f:
            data = json.load(f)
        
        # Convert to flat array format for frontend
        result = []
        for key, value in data.items():
            model = value.get('model_name', '')
            strategy = value.get('sampling_strategy', '')
            
            # Filter if parameters provided
            if model_name and model != model_name:
                continue
            if sampling_strategy and strategy != sampling_strategy:
                continue
            
            # Flatten importance data
            importance_list = value.get('importance', [])
            for feature_name, importance in importance_list:
                result.append({
                    'model_name': model,
                    'sampling_strategy': strategy,
                    'feature_name': feature_name,
                    'importance': importance
                })
        
        return result
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Feature importance data not found.")


@app.get("/api/model-comparison")
async def get_model_comparison():
    """Get comprehensive model comparison results"""
    try:
        df = pd.read_csv(f"{RESULTS_PATH}/model_comparison.csv")
        df = df.fillna(0)
        return df.to_dict(orient="records")
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Model comparison not found.")


@app.get("/api/model-comparison/detailed")
async def get_model_comparison_detailed():
    """Get detailed model comparison with feature importance"""
    try:
        with open(f"{RESULTS_PATH}/model_comparison_detailed.json", 'r') as f:
            return json.load(f)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Detailed comparison not found.")


@app.get("/api/best-models")
async def get_best_models():
    """Get best models by different metrics"""
    try:
        df = pd.read_csv(f"{RESULTS_PATH}/confusion_matrices.csv")
        
        results = {
            "by_lowest_fn_rate": [],
            "by_highest_recall": [],
            "by_highest_f1": [],
            "by_lowest_fp_rate": []
        }
        
        # Best by lowest FN rate (most important for fraud detection)
        for strategy in df['sampling_strategy'].unique():
            strategy_df = df[df['sampling_strategy'] == strategy]
            best = strategy_df.loc[strategy_df['fn_rate'].idxmin()].to_dict()
            results['by_lowest_fn_rate'].append(best)
        
        # Best overall by F1
        best_f1 = df.loc[df['f1_score'].idxmax()].to_dict()
        results['by_highest_f1'].append(best_f1)
        
        # Best by recall
        best_recall = df.loc[df['recall'].idxmax()].to_dict()
        results['by_highest_recall'].append(best_recall)
        
        return results
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Results not found.")


@app.get("/api/part2/results")
async def get_part2_results():
    """Get Part 2 active learning results"""
    try:
        df = pd.read_csv(f"{RESULTS_PATH}/part2_active_learning.csv")
        df = df.fillna(0)
        return df.to_dict(orient="records")
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Part 2 results not found.")


@app.get("/api/part2/uncertainty")
async def get_uncertainty_data(iteration: Optional[int] = None):
    """Get uncertainty visualization data"""
    try:
        df = pd.read_csv(f"{RESULTS_PATH}/part2_uncertainty_data.csv")
        
        if iteration is not None:
            df = df[df['iteration'] == iteration]
        
        if len(df) > 5000:
            df = df.sample(n=5000, random_state=42)
        
        return df.to_dict(orient="records")
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Uncertainty data not found.")


@app.get("/api/data/stats")
async def get_data_stats():
    """Get dataset statistics"""
    try:
        df = pd.read_parquet(f"{DATA_PATH}/transactions.parquet")
        
        stats = {
            "total_records": len(df),
            "features": len(df.columns),
            "class_distribution": {str(k): int(v) for k, v in df['is_laundered'].value_counts().to_dict().items()},
            "fraud_rate": round(df['is_laundered'].mean() * 100, 2),
            "amount_stats": {
                "mean": round(float(df['amount'].mean()), 2),
                "median": round(float(df['amount'].median()), 2),
                "max": round(float(df['amount'].max()), 2),
                "min": round(float(df['amount'].min()), 2)
            },
            "date_range": {
                "start": str(df['timestamp'].min()),
                "end": str(df['timestamp'].max())
            }
        }
        
        return stats
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Dataset not found.")


@app.get("/api/data/sample")
async def get_data_sample(n: int = 100):
    """Get sample of transactions"""
    try:
        df = pd.read_parquet(f"{DATA_PATH}/transactions.parquet")
        sample = df.sample(n=min(n, len(df)), random_state=42)
        sample['timestamp'] = sample['timestamp'].astype(str)
        return sample.to_dict(orient="records")
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Dataset not found.")
