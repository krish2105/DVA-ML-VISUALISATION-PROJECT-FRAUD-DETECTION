'use client';

import { ActiveLearningResult } from '@/lib/api';
import { LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer } from 'recharts';

interface Props {
  data: ActiveLearningResult[];
}

export function ActiveLearningProgress({ data }: Props) {
  const uncertaintyData = data.filter(d => d.sampling_method === 'uncertainty' || d.sampling_method === 'initial_stratified');
  const randomData = data.filter(d => d.sampling_method === 'random_baseline');

  // Merge data for chart
  const chartData = uncertaintyData.map((u, idx) => ({
    iteration: u.iteration,
    training_samples: u.training_samples,
    uncertainty_f1: u.f1_score,
    uncertainty_auc: u.roc_auc,
    random_f1: randomData[idx]?.f1_score,
    random_auc: randomData[idx]?.roc_auc,
    entropy: u.avg_entropy_selected
  }));

  return (
    <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
      {/* F1 Score Progression */}
      <div className="card">
        <div className="card-header">F1 Score: Active Learning vs Random Sampling</div>
        <div className="h-72">
          <ResponsiveContainer width="100%" height="100%">
            <LineChart data={chartData}>
              <CartesianGrid strokeDasharray="3 3" stroke="#e5e7eb" />
              <XAxis 
                dataKey="training_samples" 
                tick={{ fill: '#6b7280', fontSize: 11 }}
                tickFormatter={(v) => `${(v/1000).toFixed(0)}K`}
                label={{ value: 'Training Samples', position: 'bottom', offset: -5 }}
              />
              <YAxis tick={{ fill: '#6b7280', fontSize: 11 }} domain={['auto', 'auto']} />
              <Tooltip 
                formatter={(value: number) => value.toFixed(4)}
                labelFormatter={(v) => `${v.toLocaleString()} samples`}
              />
              <Legend />
              <Line 
                type="monotone" 
                dataKey="uncertainty_f1" 
                name="Uncertainty Sampling"
                stroke="#8b5cf6" 
                strokeWidth={2}
                dot={{ fill: '#8b5cf6', r: 4 }}
              />
              <Line 
                type="monotone" 
                dataKey="random_f1" 
                name="Random Sampling"
                stroke="#9ca3af" 
                strokeWidth={2}
                strokeDasharray="5 5"
                dot={{ fill: '#9ca3af', r: 4 }}
              />
            </LineChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* ROC AUC Progression */}
      <div className="card">
        <div className="card-header">ROC AUC: Active Learning vs Random Sampling</div>
        <div className="h-72">
          <ResponsiveContainer width="100%" height="100%">
            <LineChart data={chartData}>
              <CartesianGrid strokeDasharray="3 3" stroke="#e5e7eb" />
              <XAxis 
                dataKey="training_samples" 
                tick={{ fill: '#6b7280', fontSize: 11 }}
                tickFormatter={(v) => `${(v/1000).toFixed(0)}K`}
                label={{ value: 'Training Samples', position: 'bottom', offset: -5 }}
              />
              <YAxis tick={{ fill: '#6b7280', fontSize: 11 }} domain={['auto', 'auto']} />
              <Tooltip 
                formatter={(value: number) => value.toFixed(4)}
                labelFormatter={(v) => `${v.toLocaleString()} samples`}
              />
              <Legend />
              <Line 
                type="monotone" 
                dataKey="uncertainty_auc" 
                name="Uncertainty Sampling"
                stroke="#0ea5e9" 
                strokeWidth={2}
                dot={{ fill: '#0ea5e9', r: 4 }}
              />
              <Line 
                type="monotone" 
                dataKey="random_auc" 
                name="Random Sampling"
                stroke="#9ca3af" 
                strokeWidth={2}
                strokeDasharray="5 5"
                dot={{ fill: '#9ca3af', r: 4 }}
              />
            </LineChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* Key Insight Card */}
      <div className="card lg:col-span-2 bg-gradient-to-r from-violet-50 to-blue-50">
        <div className="flex items-start gap-4">
          <div className="p-3 bg-violet-100 rounded-lg">
            <svg className="h-6 w-6 text-violet-600" fill="none" viewBox="0 0 24 24" stroke="currentColor">
              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M13 10V3L4 14h7v7l9-11h-7z" />
            </svg>
          </div>
          <div>
            <h3 className="font-semibold text-gray-800">Key Insight</h3>
            <p className="text-gray-600 mt-1">
              Active learning with uncertainty sampling achieves higher F1 scores with fewer training samples. 
              By selecting the most informative samples (high entropy), the model learns decision boundaries faster 
              than random sampling — critical for expensive labeling scenarios like fraud detection.
            </p>
          </div>
        </div>
      </div>
    </div>
  );
}
