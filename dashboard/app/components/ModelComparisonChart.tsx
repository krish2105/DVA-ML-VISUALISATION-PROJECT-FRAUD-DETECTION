'use client';

import { 
  RadarChart, Radar, PolarGrid, PolarAngleAxis, PolarRadiusAxis,
  BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, Legend, 
  ResponsiveContainer, Cell, ComposedChart, Line
} from 'recharts';
import { ModelComparisonData } from '@/lib/api';

interface Props {
  data: ModelComparisonData[];
}

const MODEL_COLORS: Record<string, string> = {
  'xgboost': '#10b981',
  'random_forest': '#3b82f6',
  'gradient_boosting': '#8b5cf6',
  'extra_trees': '#f59e0b',
  'adaboost': '#ec4899',
  'logistic_regression': '#6366f1',
  'knn': '#14b8a6',
  'svm': '#f97316',
};

export default function ModelComparisonChart({ data }: Props) {
  // Sort by F1 score
  const sortedData = [...data].sort((a, b) => b.f1_score - a.f1_score);

  // Prepare data for metrics comparison
  const metricsData = sortedData.map(d => ({
    model: d.model_name.replace('_', ' ').slice(0, 12),
    fullName: d.model_name,
    'F1 Score': d.f1_score * 100,
    'Recall': d.recall * 100,
    'Precision': d.precision * 100,
    'ROC AUC': d.roc_auc * 100,
    'FN Rate': d.fn_rate * 100,
    color: MODEL_COLORS[d.model_name] || '#6b7280'
  }));

  // Prepare radar chart data for top 4 models
  const radarModels = sortedData.slice(0, 4);
  const radarMetrics = ['F1', 'Recall', 'Precision', 'ROC AUC', 'Accuracy'];
  const radarData = radarMetrics.map(metric => {
    const point: any = { metric };
    radarModels.forEach(m => {
      const key = metric.toLowerCase().replace(' ', '_');
      point[m.model_name] = (m as any)[key === 'roc_auc' ? 'roc_auc' : key === 'f1' ? 'f1_score' : key] * 100;
    });
    return point;
  });

  // Find best model for each metric
  const bestByFN = sortedData.reduce((a, b) => a.fn_rate < b.fn_rate ? a : b);
  const bestByF1 = sortedData.reduce((a, b) => a.f1_score > b.f1_score ? a : b);
  const bestByRecall = sortedData.reduce((a, b) => a.recall > b.recall ? a : b);

  return (
    <div className="space-y-6">
      {/* Best Models Summary */}
      <div className="grid grid-cols-3 gap-4">
        <div className="bg-gradient-to-br from-green-50 to-emerald-100 rounded-xl p-4 border border-green-200">
          <div className="flex items-center gap-2 mb-2">
            <span className="text-2xl">🏆</span>
            <span className="text-sm font-medium text-green-700">Best F1 Score</span>
          </div>
          <div className="text-lg font-bold text-green-800">{bestByF1.model_name.replace('_', ' ')}</div>
          <div className="text-2xl font-black text-green-600">{(bestByF1.f1_score * 100).toFixed(2)}%</div>
        </div>
        
        <div className="bg-gradient-to-br from-blue-50 to-indigo-100 rounded-xl p-4 border border-blue-200">
          <div className="flex items-center gap-2 mb-2">
            <span className="text-2xl">🎯</span>
            <span className="text-sm font-medium text-blue-700">Best Recall</span>
          </div>
          <div className="text-lg font-bold text-blue-800">{bestByRecall.model_name.replace('_', ' ')}</div>
          <div className="text-2xl font-black text-blue-600">{(bestByRecall.recall * 100).toFixed(2)}%</div>
        </div>
        
        <div className="bg-gradient-to-br from-red-50 to-rose-100 rounded-xl p-4 border border-red-200">
          <div className="flex items-center gap-2 mb-2">
            <span className="text-2xl">⚠️</span>
            <span className="text-sm font-medium text-red-700">Lowest FN Rate</span>
          </div>
          <div className="text-lg font-bold text-red-800">{bestByFN.model_name.replace('_', ' ')}</div>
          <div className="text-2xl font-black text-red-600">{(bestByFN.fn_rate * 100).toFixed(3)}%</div>
        </div>
      </div>

      {/* Metrics Comparison Bar Chart */}
      <div className="bg-white rounded-xl p-4">
        <h4 className="text-sm font-semibold text-gray-700 mb-4">Model Performance Comparison</h4>
        <ResponsiveContainer width="100%" height={350}>
          <ComposedChart data={metricsData} margin={{ left: 20, right: 30, bottom: 60 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="#e5e7eb" />
            <XAxis 
              dataKey="model" 
              angle={-45} 
              textAnchor="end" 
              interval={0}
              tick={{ fontSize: 11 }}
              height={60}
            />
            <YAxis 
              domain={[90, 100]} 
              tickFormatter={(v) => `${v}%`}
              tick={{ fontSize: 11 }}
            />
            <Tooltip 
              formatter={(value: number, name: string) => [`${value.toFixed(2)}%`, name]}
              contentStyle={{ 
                backgroundColor: 'white', 
                borderRadius: '12px', 
                boxShadow: '0 10px 25px -5px rgba(0,0,0,0.1)',
                border: 'none'
              }}
            />
            <Legend wrapperStyle={{ paddingTop: '20px' }} />
            <Bar dataKey="F1 Score" fill="#10b981" radius={[4, 4, 0, 0]} maxBarSize={40} />
            <Bar dataKey="Recall" fill="#3b82f6" radius={[4, 4, 0, 0]} maxBarSize={40} />
            <Bar dataKey="Precision" fill="#8b5cf6" radius={[4, 4, 0, 0]} maxBarSize={40} />
          </ComposedChart>
        </ResponsiveContainer>
      </div>

      {/* Radar Chart for Top Models */}
      <div className="bg-gradient-to-br from-slate-50 to-gray-100 rounded-xl p-4">
        <h4 className="text-sm font-semibold text-gray-700 mb-4">Top 4 Models - Multi-Metric Comparison</h4>
        <div className="flex items-center justify-center">
          <ResponsiveContainer width="100%" height={350}>
            <RadarChart data={radarData} margin={{ top: 20, right: 40, bottom: 20, left: 40 }}>
              <PolarGrid stroke="#d1d5db" />
              <PolarAngleAxis dataKey="metric" tick={{ fontSize: 12, fill: '#4b5563' }} />
              <PolarRadiusAxis domain={[95, 100]} tick={{ fontSize: 10 }} />
              {radarModels.map((model, index) => (
                <Radar
                  key={model.model_name}
                  name={model.model_name.replace('_', ' ')}
                  dataKey={model.model_name}
                  stroke={MODEL_COLORS[model.model_name] || '#6b7280'}
                  fill={MODEL_COLORS[model.model_name] || '#6b7280'}
                  fillOpacity={0.15}
                  strokeWidth={2}
                />
              ))}
              <Legend />
              <Tooltip formatter={(value: number) => `${value.toFixed(2)}%`} />
            </RadarChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* Training Time Comparison */}
      <div className="bg-white rounded-xl p-4">
        <h4 className="text-sm font-semibold text-gray-700 mb-4">Training Time Comparison</h4>
        <ResponsiveContainer width="100%" height={200}>
          <BarChart data={sortedData.map(d => ({
            model: d.model_name.replace('_', ' '),
            time: d.training_time_seconds,
            color: MODEL_COLORS[d.model_name]
          }))} layout="vertical" margin={{ left: 100, right: 30 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="#e5e7eb" />
            <XAxis type="number" tickFormatter={(v) => `${v.toFixed(2)}s`} />
            <YAxis type="category" dataKey="model" tick={{ fontSize: 11 }} width={95} />
            <Tooltip formatter={(value: number) => [`${value.toFixed(3)}s`, 'Training Time']} />
            <Bar dataKey="time" radius={[0, 4, 4, 0]}>
              {sortedData.map((entry, index) => (
                <Cell key={`cell-${index}`} fill={MODEL_COLORS[entry.model_name] || '#6b7280'} />
              ))}
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}
