'use client';

import { BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, Cell } from 'recharts';
import { FeatureImportanceData } from '@/lib/api';

interface Props {
  data: FeatureImportanceData[];
  topN?: number;
}

const GRADIENT_COLORS = [
  '#8b5cf6', '#7c3aed', '#6d28d9', '#5b21b6', '#4c1d95',
  '#6366f1', '#4f46e5', '#4338ca', '#3730a3', '#312e81',
  '#3b82f6', '#2563eb', '#1d4ed8', '#1e40af', '#1e3a8a'
];

export default function FeatureImportanceChart({ data, topN = 10 }: Props) {
  if (!data || data.length === 0) {
    return (
      <div className="flex items-center justify-center h-48 text-gray-500 text-sm">
        No feature importance data available
      </div>
    );
  }

  // Sort by importance and take top N
  const chartData = [...data]
    .sort((a, b) => b.importance - a.importance)
    .slice(0, topN)
    .map((item, index) => ({
      feature: item.feature_name.replace(/_/g, ' ').slice(0, 15),
      importance: item.importance * 100,
      rank: index + 1
    }));

  return (
    <ResponsiveContainer width="100%" height={220}>
      <BarChart data={chartData} layout="vertical" margin={{ left: 80, right: 20, top: 5, bottom: 5 }}>
        <CartesianGrid strokeDasharray="3 3" stroke="#e5e7eb" horizontal={true} vertical={false} />
        <XAxis 
          type="number" 
          domain={[0, 'auto']} 
          tickFormatter={(v) => `${v.toFixed(0)}%`}
          tick={{ fontSize: 9 }}
        />
        <YAxis 
          type="category" 
          dataKey="feature" 
          tick={{ fontSize: 9, fill: '#4b5563' }} 
          width={75}
        />
        <Tooltip 
          formatter={(value: number) => [`${value.toFixed(2)}%`, 'Importance']}
          contentStyle={{ 
            backgroundColor: 'white', 
            borderRadius: '8px', 
            boxShadow: '0 4px 12px rgba(0,0,0,0.1)',
            border: 'none',
            fontSize: '12px'
          }}
        />
        <Bar 
          dataKey="importance" 
          radius={[0, 6, 6, 0]}
          maxBarSize={18}
        >
          {chartData.map((entry, index) => (
            <Cell key={`cell-${index}`} fill={GRADIENT_COLORS[index % GRADIENT_COLORS.length]} />
          ))}
        </Bar>
      </BarChart>
    </ResponsiveContainer>
  );
}
