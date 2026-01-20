'use client';

import { ConfusionMatrixData } from '@/lib/api';

interface Props {
  data: ConfusionMatrixData;
}

export default function ConfusionMatrixChart({ data }: Props) {
  if (!data) {
    return (
      <div className="flex items-center justify-center h-48 text-gray-500 text-sm">
        No confusion matrix data
      </div>
    );
  }

  const fnRate = data.fn_rate * 100;
  const fpRate = data.fp_rate * 100;
  
  // Determine severity color for FN rate
  const fnSeverity = fnRate < 0.5 ? 'bg-green-100 border-green-400 text-green-700' : 
                     fnRate < 1 ? 'bg-yellow-100 border-yellow-400 text-yellow-700' : 
                     'bg-red-100 border-red-400 text-red-700';

  return (
    <div className="space-y-3">
      {/* Model Name Header */}
      <div className="text-center">
        <span className="text-sm font-semibold text-gray-700 capitalize">
          {data.model_name.replace(/_/g, ' ')}
        </span>
        <span className="text-xs text-gray-500 ml-2">
          ({data.sampling_strategy})
        </span>
      </div>
      
      {/* 2x2 Confusion Matrix */}
      <div className="grid grid-cols-2 gap-1.5">
        {/* True Negative */}
        <div className="bg-blue-50 border border-blue-200 rounded-lg p-2 text-center">
          <div className="text-lg font-bold text-blue-700">{data.true_negatives.toLocaleString()}</div>
          <div className="text-xs text-blue-500">TN</div>
        </div>
        
        {/* False Positive */}
        <div className="bg-amber-50 border border-amber-200 rounded-lg p-2 text-center">
          <div className="text-lg font-bold text-amber-700">{data.false_positives.toLocaleString()}</div>
          <div className="text-xs text-amber-500">FP</div>
        </div>
        
        {/* False Negative - Highlighted */}
        <div className={`${fnSeverity} border-2 rounded-lg p-2 text-center relative`}>
          <div className="text-lg font-bold">{data.false_negatives.toLocaleString()}</div>
          <div className="text-xs">FN ⚠️</div>
        </div>
        
        {/* True Positive */}
        <div className="bg-green-50 border border-green-200 rounded-lg p-2 text-center">
          <div className="text-lg font-bold text-green-700">{data.true_positives.toLocaleString()}</div>
          <div className="text-xs text-green-500">TP</div>
        </div>
      </div>
      
      {/* Key Metrics */}
      <div className="grid grid-cols-2 gap-2 text-center">
        <div className={`rounded-lg p-1.5 ${fnRate < 1 ? 'bg-green-50' : 'bg-red-50'}`}>
          <div className={`text-sm font-bold ${fnRate < 1 ? 'text-green-600' : 'text-red-600'}`}>
            {fnRate.toFixed(2)}%
          </div>
          <div className="text-xs text-gray-500">FN Rate</div>
        </div>
        <div className="bg-gray-50 rounded-lg p-1.5">
          <div className="text-sm font-bold text-gray-700">{(data.recall * 100).toFixed(1)}%</div>
          <div className="text-xs text-gray-500">Recall</div>
        </div>
      </div>
    </div>
  );
}
