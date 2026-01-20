'use client';

import { ActiveLearningResult } from '@/lib/api';
import { AreaChart, Area, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer } from 'recharts';

interface Props {
  data: ActiveLearningResult[];
}

export function ConfidenceDistribution({ data }: Props) {
  const uncertaintyData = data.filter(d => d.sampling_method === 'uncertainty' || d.sampling_method === 'initial_stratified');

  const chartData = uncertaintyData.map(d => ({
    iteration: `Iter ${d.iteration}`,
    precision: d.precision,
    recall: d.recall,
    f1: d.f1_score,
    class_1_ratio: d.class_1_ratio * 100
  }));

  return (
    <div className="card">
      <div className="card-header">Precision vs Recall Over Active Learning Iterations</div>
      
      <div className="h-72">
        <ResponsiveContainer width="100%" height="100%">
          <AreaChart data={chartData}>
            <CartesianGrid strokeDasharray="3 3" stroke="#e5e7eb" />
            <XAxis dataKey="iteration" tick={{ fill: '#6b7280', fontSize: 11 }} />
            <YAxis tick={{ fill: '#6b7280', fontSize: 11 }} domain={[0, 1]} />
            <Tooltip 
              formatter={(value: number, name: string) => [value.toFixed(4), name]}
            />
            <Area 
              type="monotone" 
              dataKey="precision" 
              stackId="1"
              stroke="#0ea5e9" 
              fill="#0ea5e9" 
              fillOpacity={0.3}
              name="Precision"
            />
            <Area 
              type="monotone" 
              dataKey="recall" 
              stackId="2"
              stroke="#8b5cf6" 
              fill="#8b5cf6" 
              fillOpacity={0.3}
              name="Recall"
            />
          </AreaChart>
        </ResponsiveContainer>
      </div>

      {/* Metrics Cards */}
      <div className="grid grid-cols-2 md:grid-cols-4 gap-4 mt-6">
        <div className="text-center p-4 bg-gray-50 rounded-lg">
          <div className="metric-value text-blue-600">
            {((uncertaintyData[uncertaintyData.length - 1]?.precision || 0) * 100).toFixed(1)}%
          </div>
          <div className="metric-label">Final Precision</div>
        </div>
        <div className="text-center p-4 bg-gray-50 rounded-lg">
          <div className="metric-value text-violet-600">
            {((uncertaintyData[uncertaintyData.length - 1]?.recall || 0) * 100).toFixed(1)}%
          </div>
          <div className="metric-label">Final Recall</div>
        </div>
        <div className="text-center p-4 bg-gray-50 rounded-lg">
          <div className="metric-value text-green-600">
            {((uncertaintyData[uncertaintyData.length - 1]?.f1_score || 0) * 100).toFixed(1)}%
          </div>
          <div className="metric-label">Final F1 Score</div>
        </div>
        <div className="text-center p-4 bg-gray-50 rounded-lg">
          <div className="metric-value text-gray-700">
            {uncertaintyData.length}
          </div>
          <div className="metric-label">Total Iterations</div>
        </div>
      </div>
    </div>
  );
}
