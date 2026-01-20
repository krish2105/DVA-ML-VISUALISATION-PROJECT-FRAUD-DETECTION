'use client';

import { SamplingResult } from '@/lib/api';
import { LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer } from 'recharts';

interface Props {
  data: SamplingResult[];
}

export function ModelPerformanceChart({ data }: Props) {
  const strategies = ['random', 'stratified', 'cluster_based'];
  
  // Merge data by sample size
  const sampleSizes = [...new Set(data.map(d => d.sample_size))].sort((a, b) => a - b);
  const mergedData = sampleSizes.map(size => {
    const result: Record<string, number> = { sample_size: size };
    strategies.forEach(strategy => {
      const point = data.find(d => d.sample_size === size && d.sampling_strategy === strategy);
      result[strategy] = point?.roc_auc || 0;
    });
    return result;
  });

  const colors: Record<string, string> = {
    random: '#ef4444',
    stratified: '#22c55e', 
    cluster_based: '#3b82f6'
  };

  return (
    <div className="card">
      <div className="card-header">ROC AUC Score by Sample Size</div>
      
      <div className="h-80">
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={mergedData}>
            <CartesianGrid strokeDasharray="3 3" stroke="#e5e7eb" />
            <XAxis 
              dataKey="sample_size" 
              tick={{ fill: '#6b7280', fontSize: 11 }}
              tickFormatter={(v) => `${(v/1000).toFixed(0)}K`}
              label={{ value: 'Training Sample Size', position: 'bottom', offset: -5 }}
            />
            <YAxis 
              tick={{ fill: '#6b7280', fontSize: 11 }} 
              domain={['auto', 'auto']}
              label={{ value: 'ROC AUC', angle: -90, position: 'left' }}
            />
            <Tooltip 
              formatter={(value: number) => value.toFixed(4)}
              labelFormatter={(v) => `${Number(v).toLocaleString()} samples`}
            />
            <Legend />
            <Line 
              type="monotone" 
              dataKey="random" 
              name="Random"
              stroke={colors.random}
              strokeWidth={2}
              dot={{ fill: colors.random, r: 5 }}
            />
            <Line 
              type="monotone" 
              dataKey="stratified" 
              name="Stratified"
              stroke={colors.stratified}
              strokeWidth={2}
              dot={{ fill: colors.stratified, r: 5 }}
            />
            <Line 
              type="monotone" 
              dataKey="cluster_based" 
              name="Cluster-based"
              stroke={colors.cluster_based}
              strokeWidth={2}
              dot={{ fill: colors.cluster_based, r: 5 }}
            />
          </LineChart>
        </ResponsiveContainer>
      </div>

      <div className="mt-4 p-4 bg-blue-50 rounded-lg">
        <p className="text-sm text-blue-800">
          <strong>Observation:</strong> Stratified sampling maintains class balance and typically performs best 
          on imbalanced datasets. Cluster-based sampling ensures feature space coverage, which can help 
          when the data has distinct subpopulations.
        </p>
      </div>
    </div>
  );
}
