const API_BASE = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000';

export interface SamplingResult {
  sampling_strategy: string;
  sample_size: number;
  training_samples: number;
  accuracy: number;
  precision: number;
  recall: number;
  f1_score: number;
  roc_auc: number;
  average_precision: number;
  training_time_seconds: number;
}

export interface ActiveLearningResult {
  iteration: number;
  training_samples: number;
  pool_remaining: number;
  sampling_method: string;
  f1_score: number;
  roc_auc: number;
  precision: number;
  recall: number;
  training_time: number;
  class_1_in_train: number;
  class_1_ratio: number;
  avg_entropy_selected?: number;
}

export interface UncertaintyPoint {
  amount: number;
  entropy: number;
  iteration: number;
  is_high_risk_country: number;
  sender_account_age_days: number;
}

export interface DataStats {
  total_records: number;
  features: number;
  class_distribution: { [key: string]: number };
  fraud_rate: number;
  amount_stats: {
    mean: number;
    median: number;
    max: number;
    min: number;
  };
  date_range: {
    start: string;
    end: string;
  };
}

export async function fetchPart1Summary(): Promise<SamplingResult[]> {
  const res = await fetch(`${API_BASE}/api/part1/summary`);
  if (!res.ok) throw new Error('Failed to fetch Part 1 summary');
  return res.json();
}

export async function fetchPart2Results(): Promise<ActiveLearningResult[]> {
  const res = await fetch(`${API_BASE}/api/part2/results`);
  if (!res.ok) throw new Error('Failed to fetch Part 2 results');
  return res.json();
}

export async function fetchUncertaintyData(iteration?: number): Promise<UncertaintyPoint[]> {
  const url = iteration !== undefined 
    ? `${API_BASE}/api/part2/uncertainty?iteration=${iteration}`
    : `${API_BASE}/api/part2/uncertainty`;
  const res = await fetch(url);
  if (!res.ok) throw new Error('Failed to fetch uncertainty data');
  return res.json();
}

export async function fetchDataStats(): Promise<DataStats> {
  const res = await fetch(`${API_BASE}/api/data/stats`);
  if (!res.ok) throw new Error('Failed to fetch data stats');
  return res.json();
}

export interface ConfusionMatrixData {
  model_name: string;
  sampling_strategy: string;
  sample_size: number;
  true_positives: number;
  true_negatives: number;
  false_positives: number;
  false_negatives: number;
  fn_rate: number;
  fp_rate: number;
  recall: number;
  precision: number;
  f1_score: number;
}

export interface FeatureImportanceData {
  model_name: string;
  feature_name: string;
  importance: number;
  sampling_strategy?: string;
}

export interface ModelComparisonData {
  model_name: string;
  accuracy: number;
  precision: number;
  recall: number;
  f1_score: number;
  roc_auc: number;
  fn_rate: number;
  fp_rate: number;
  training_time_seconds: number;
}

export async function fetchConfusionMatrices(params?: {
  model_name?: string;
  sampling_strategy?: string;
  sample_size?: number;
}): Promise<ConfusionMatrixData[]> {
  const searchParams = new URLSearchParams();
  if (params?.model_name) searchParams.append('model_name', params.model_name);
  if (params?.sampling_strategy) searchParams.append('sampling_strategy', params.sampling_strategy);
  if (params?.sample_size) searchParams.append('sample_size', params.sample_size.toString());
  
  const url = `${API_BASE}/api/confusion-matrices?${searchParams.toString()}`;
  const res = await fetch(url);
  if (!res.ok) throw new Error('Failed to fetch confusion matrices');
  return res.json();
}

export async function fetchFeatureImportance(): Promise<FeatureImportanceData[]> {
  const res = await fetch(`${API_BASE}/api/feature-importance`);
  if (!res.ok) throw new Error('Failed to fetch feature importance');
  return res.json();
}

export async function fetchModelComparison(): Promise<ModelComparisonData[]> {
  const res = await fetch(`${API_BASE}/api/model-comparison`);
  if (!res.ok) throw new Error('Failed to fetch model comparison');
  return res.json();
}
