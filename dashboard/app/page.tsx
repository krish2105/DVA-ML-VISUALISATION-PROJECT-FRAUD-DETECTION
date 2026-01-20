'use client';

import { useState, useEffect } from 'react';
import { SamplingComparison } from './components/SamplingComparison';
import { ActiveLearningProgress } from './components/ActiveLearningProgress';
import { UncertaintyHeatmap } from './components/UncertaintyHeatmap';
import { ConfidenceDistribution } from './components/ConfidenceDistribution';
import { ModelPerformanceChart } from './components/ModelPerformanceChart';
import ConfusionMatrixChart from './components/ConfusionMatrixChart';
import FeatureImportanceChart from './components/FeatureImportanceChart';
import ModelComparisonChart from './components/ModelComparisonChart';
import { 
  fetchPart1Summary, 
  fetchPart2Results, 
  fetchUncertaintyData,
  fetchDataStats,
  fetchModelComparison,
  fetchFeatureImportance,
  fetchConfusionMatrices,
  SamplingResult,
  ActiveLearningResult,
  UncertaintyPoint,
  DataStats,
  ModelComparisonData,
  FeatureImportanceData,
  ConfusionMatrixData
} from '@/lib/api';
import { Database, Brain, Target, TrendingUp, BarChart3, GitCompare } from 'lucide-react';

export default function Home() {
  const [activeTab, setActiveTab] = useState<'part1' | 'part2' | 'models'>('part1');
  const [part1Data, setPart1Data] = useState<SamplingResult[]>([]);
  const [part2Data, setPart2Data] = useState<ActiveLearningResult[]>([]);
  const [uncertaintyData, setUncertaintyData] = useState<UncertaintyPoint[]>([]);
  const [dataStats, setDataStats] = useState<DataStats | null>(null);
  const [modelComparison, setModelComparison] = useState<ModelComparisonData[]>([]);
  const [featureImportance, setFeatureImportance] = useState<FeatureImportanceData[]>([]);
  const [confusionMatrices, setConfusionMatrices] = useState<ConfusionMatrixData[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    async function loadData() {
      try {
        setLoading(true);
        const [stats, p1, p2, uncertainty, models, features, matrices] = await Promise.all([
          fetchDataStats(),
          fetchPart1Summary(),
          fetchPart2Results(),
          fetchUncertaintyData(),
          fetchModelComparison(),
          fetchFeatureImportance(),
          fetchConfusionMatrices()
        ]);
        setDataStats(stats);
        setPart1Data(p1);
        setPart2Data(p2);
        setUncertaintyData(uncertainty);
        setModelComparison(models);
        setFeatureImportance(features);
        setConfusionMatrices(matrices);
        setError(null);
      } catch (err) {
        setError('Failed to load data. Make sure experiments have been run.');
        console.error(err);
      } finally {
        setLoading(false);
      }
    }
    loadData();
  }, []);

  if (loading) {
    return (
      <div className="min-h-screen flex items-center justify-center bg-gray-50">
        <div className="text-center">
          <div className="animate-spin rounded-full h-12 w-12 border-b-2 border-primary-600 mx-auto"></div>
          <p className="mt-4 text-gray-600">Loading experiment results...</p>
        </div>
      </div>
    );
  }

  if (error) {
    return (
      <div className="min-h-screen flex items-center justify-center bg-gray-50">
        <div className="card max-w-md text-center">
          <div className="text-red-500 mb-4">
            <svg className="h-12 w-12 mx-auto" fill="none" viewBox="0 0 24 24" stroke="currentColor">
              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M12 9v2m0 4h.01m-6.938 4h13.856c1.54 0 2.502-1.667 1.732-3L13.732 4c-.77-1.333-2.694-1.333-3.464 0L3.34 16c-.77 1.333.192 3 1.732 3z" />
            </svg>
          </div>
          <h2 className="text-xl font-semibold text-gray-800 mb-2">Data Not Available</h2>
          <p className="text-gray-600">{error}</p>
          <p className="text-sm text-gray-500 mt-4">
            Run the experiments first using: <code className="bg-gray-100 px-2 py-1 rounded">docker-compose up</code>
          </p>
        </div>
      </div>
    );
  }

  return (
    <div className="min-h-screen bg-gray-50">
      {/* Header */}
      <header className="bg-white shadow-sm border-b border-gray-200">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-4">
          <div className="flex items-center justify-between">
            <div>
              <h1 className="text-2xl font-bold text-gray-900">
                ML Visualization Workshop
              </h1>
              <p className="text-sm text-gray-500 mt-1">
                Sampling Strategies & Active Learning for Money Laundering Detection
              </p>
            </div>
            
            {/* Stats Pills */}
            {dataStats && (
              <div className="flex gap-4">
                <div className="flex items-center gap-2 bg-gray-100 px-3 py-1.5 rounded-full">
                  <Database className="h-4 w-4 text-gray-500" />
                  <span className="text-sm font-medium">{(dataStats.total_records / 1000000).toFixed(1)}M records</span>
                </div>
                <div className="flex items-center gap-2 bg-red-50 px-3 py-1.5 rounded-full">
                  <Target className="h-4 w-4 text-red-500" />
                  <span className="text-sm font-medium text-red-700">{dataStats.fraud_rate}% fraud</span>
                </div>
              </div>
            )}
          </div>
        </div>
      </header>

      {/* Tab Navigation */}
      <div className="bg-white border-b border-gray-200">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
          <nav className="flex gap-8">
            <button
              onClick={() => setActiveTab('part1')}
              className={`py-4 px-1 border-b-2 font-medium text-sm transition-colors ${
                activeTab === 'part1'
                  ? 'border-primary-500 text-primary-600'
                  : 'border-transparent text-gray-500 hover:text-gray-700 hover:border-gray-300'
              }`}
            >
              <Brain className="h-4 w-4 inline mr-2" />
              Part 1: Sampling Strategies
            </button>
            <button
              onClick={() => setActiveTab('part2')}
              className={`py-4 px-1 border-b-2 font-medium text-sm transition-colors ${
                activeTab === 'part2'
                  ? 'border-primary-500 text-primary-600'
                  : 'border-transparent text-gray-500 hover:text-gray-700 hover:border-gray-300'
              }`}
            >
              <TrendingUp className="h-4 w-4 inline mr-2" />
              Part 2: Active Learning
            </button>
            <button
              onClick={() => setActiveTab('models')}
              className={`py-4 px-1 border-b-2 font-medium text-sm transition-colors ${
                activeTab === 'models'
                  ? 'border-primary-500 text-primary-600'
                  : 'border-transparent text-gray-500 hover:text-gray-700 hover:border-gray-300'
              }`}
            >
              <GitCompare className="h-4 w-4 inline mr-2" />
              Model Comparison
            </button>
          </nav>
        </div>
      </div>

      {/* Main Content */}
      <main className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-8">
        {activeTab === 'part1' ? (
          <div className="space-y-8">
            {/* Part 1 Content */}
            <section>
              <h2 className="text-xl font-semibold text-gray-800 mb-4">
                Sampling Strategy Comparison
              </h2>
              <p className="text-gray-600 mb-6">
                Compare how random, stratified, and cluster-based sampling affect model performance on imbalanced data.
              </p>
              <SamplingComparison data={part1Data} />
            </section>

            <section>
              <h2 className="text-xl font-semibold text-gray-800 mb-4">
                Performance Metrics by Sample Size
              </h2>
              <ModelPerformanceChart data={part1Data} />
            </section>
          </div>
        ) : activeTab === 'part2' ? (
          <div className="space-y-8">
            {/* Part 2 Content */}
            <section>
              <h2 className="text-xl font-semibold text-gray-800 mb-4">
                Active Learning Progress
              </h2>
              <p className="text-gray-600 mb-6">
                See how uncertainty-based sampling improves model performance compared to random sampling.
              </p>
              <ActiveLearningProgress data={part2Data} />
            </section>

            <section>
              <h2 className="text-xl font-semibold text-gray-800 mb-4">
                Uncertainty Distribution
              </h2>
              <p className="text-gray-600 mb-6">
                Visualize where the model is most uncertain — high entropy regions indicate decision boundaries.
              </p>
              <UncertaintyHeatmap data={uncertaintyData} />
            </section>

            <section>
              <h2 className="text-xl font-semibold text-gray-800 mb-4">
                Confidence Distribution Over Iterations
              </h2>
              <ConfidenceDistribution data={part2Data} />
            </section>
          </div>
        ) : activeTab === 'models' ? (
          <div className="space-y-8">
            {/* Model Comparison Content */}
            <section>
              <h2 className="text-xl font-semibold text-gray-800 mb-4">
                🏆 Multi-Model Performance Comparison
              </h2>
              <p className="text-gray-600 mb-6">
                Compare 8 different classification algorithms: Logistic Regression, Random Forest, XGBoost, LightGBM, CatBoost, Gradient Boosting, AdaBoost, and Extra Trees.
              </p>
              <div className="card">
                {modelComparison.length > 0 ? (
                  <ModelComparisonChart data={modelComparison} />
                ) : (
                  <p className="text-gray-500 text-center py-8">No model comparison data available yet.</p>
                )}
              </div>
            </section>

            <section>
              <h2 className="text-xl font-semibold text-gray-800 mb-4">
                📊 Feature Importance Analysis
              </h2>
              <p className="text-gray-600 mb-6">
                Understand which features contribute most to fraud detection across different models.
              </p>
              <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
                {featureImportance.length > 0 ? (
                  // Group by model and show top features for each
                  [...new Set(featureImportance.map(f => f.model_name))].slice(0, 4).map(modelName => {
                    const modelFeatures = featureImportance.filter(f => f.model_name === modelName);
                    return (
                      <div key={modelName} className="card">
                        <h3 className="text-lg font-semibold text-gray-700 mb-3 capitalize">
                          {modelName.replace('_', ' ')}
                        </h3>
                        <FeatureImportanceChart data={modelFeatures} topN={8} />
                      </div>
                    );
                  })
                ) : (
                  <p className="text-gray-500 text-center py-8 col-span-2">No feature importance data available yet.</p>
                )}
              </div>
            </section>

            <section>
              <h2 className="text-xl font-semibold text-gray-800 mb-4">
                ⚠️ Confusion Matrices - False Positive & False Negative Analysis
              </h2>
              <p className="text-gray-600 mb-6">
                Critical for fraud detection: minimize false negatives (missed frauds) while balancing false positives.
              </p>
              <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4">
                {confusionMatrices.length > 0 ? (
                  confusionMatrices.map(matrix => (
                    <div key={matrix.model_name} className="card">
                      <ConfusionMatrixChart data={matrix} />
                    </div>
                  ))
                ) : (
                  <p className="text-gray-500 text-center py-8 col-span-4">No confusion matrix data available yet.</p>
                )}
              </div>
            </section>
          </div>
        ) : (
          <div className="space-y-8" />
        )}
      </main>

      {/* Footer */}
      <footer className="bg-white border-t border-gray-200 mt-12">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-4">
          <p className="text-sm text-gray-500 text-center">
            Workshop: Large-Scale Data Visualization for AI Engineers | SP Jain School of Global Management
          </p>
        </div>
      </footer>
    </div>
  );
}
