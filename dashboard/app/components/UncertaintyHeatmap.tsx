'use client';

import { useState } from 'react';
import { UncertaintyPoint } from '@/lib/api';
import { ScatterChart, Scatter, XAxis, YAxis, ZAxis, CartesianGrid, Tooltip, ResponsiveContainer, Cell } from 'recharts';

interface Props {
  data: UncertaintyPoint[];
}

export function UncertaintyHeatmap({ data }: Props) {
  const iterations = [...new Set(data.map(d => d.iteration))].sort((a, b) => a - b);
  const [selectedIteration, setSelectedIteration] = useState(iterations[0] || 1);
  
  const filteredData = data.filter(d => d.iteration === selectedIteration);

  // Color based on entropy (uncertainty)
  const getColor = (entropy: number) => {
    if (entropy > 0.8) return '#ef4444'; // High uncertainty - red
    if (entropy > 0.5) return '#f97316'; // Medium-high - orange
    if (entropy > 0.3) return '#eab308'; // Medium - yellow
    return '#22c55e'; // Low uncertainty - green
  };

  return (
    <div className="card">
      <div className="flex items-center justify-between mb-4">
        <div className="card-header mb-0">Prediction Uncertainty by Amount & Account Age</div>
        
        {/* Iteration Selector */}
        <div className="flex items-center gap-2">
          <label className="text-sm text-gray-600">Iteration:</label>
          <select 
            value={selectedIteration}
            onChange={(e) => setSelectedIteration(Number(e.target.value))}
            className="px-3 py-1.5 border border-gray-200 rounded-lg text-sm focus:outline-none focus:ring-2 focus:ring-primary-500"
          >
            {iterations.map(i => (
              <option key={i} value={i}>Iteration {i}</option>
            ))}
          </select>
        </div>
      </div>

      {/* Legend */}
      <div className="flex items-center gap-4 mb-4">
        <span className="text-sm text-gray-600">Uncertainty:</span>
        <div className="flex items-center gap-1">
          <div className="w-4 h-4 rounded bg-green-500"></div>
          <span className="text-xs text-gray-500">Low</span>
        </div>
        <div className="flex items-center gap-1">
          <div className="w-4 h-4 rounded bg-yellow-500"></div>
          <span className="text-xs text-gray-500">Medium</span>
        </div>
        <div className="flex items-center gap-1">
          <div className="w-4 h-4 rounded bg-orange-500"></div>
          <span className="text-xs text-gray-500">High</span>
        </div>
        <div className="flex items-center gap-1">
          <div className="w-4 h-4 rounded bg-red-500"></div>
          <span className="text-xs text-gray-500">Very High</span>
        </div>
      </div>

      <div className="h-96">
        <ResponsiveContainer width="100%" height="100%">
          <ScatterChart margin={{ top: 20, right: 20, bottom: 20, left: 20 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="#e5e7eb" />
            <XAxis 
              type="number" 
              dataKey="amount" 
              name="Transaction Amount" 
              tick={{ fill: '#6b7280', fontSize: 11 }}
              tickFormatter={(v) => `$${(v/1000).toFixed(0)}K`}
              label={{ value: 'Transaction Amount', position: 'bottom', offset: -5 }}
              domain={[0, 'auto']}
            />
            <YAxis 
              type="number" 
              dataKey="sender_account_age_days" 
              name="Account Age (days)"
              tick={{ fill: '#6b7280', fontSize: 11 }}
              label={{ value: 'Account Age (days)', angle: -90, position: 'left' }}
            />
            <ZAxis type="number" dataKey="entropy" range={[20, 100]} />
            <Tooltip 
              content={({ active, payload }) => {
                if (active && payload && payload.length) {
                  const pointData = payload[0].payload as UncertaintyPoint;
                  return (
                    <div className="bg-white p-3 rounded-lg shadow-lg border border-gray-200">
                      <p className="text-sm font-medium">Amount: ${pointData.amount.toLocaleString()}</p>
                      <p className="text-sm">Account Age: {pointData.sender_account_age_days} days</p>
                      <p className="text-sm">Entropy: {pointData.entropy.toFixed(4)}</p>
                      <p className="text-sm">High Risk: {pointData.is_high_risk_country ? 'Yes' : 'No'}</p>
                    </div>
                  );
                }
                return null;
              }}
            />
            <Scatter name="Transactions" data={filteredData}>
              {filteredData.map((entry, index) => (
                <Cell key={`cell-${index}`} fill={getColor(entry.entropy)} opacity={0.7} />
              ))}
            </Scatter>
          </ScatterChart>
        </ResponsiveContainer>
      </div>

      <div className="mt-4 p-4 bg-gray-50 rounded-lg">
        <p className="text-sm text-gray-600">
          <strong>Interpretation:</strong> Red points indicate where the model is most uncertain — 
          these are prime candidates for active learning selection. Notice how uncertainty clusters 
          around certain transaction amounts and account ages, revealing the model&apos;s decision boundaries.
        </p>
      </div>
    </div>
  );
}
