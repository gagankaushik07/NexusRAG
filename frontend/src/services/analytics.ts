import { api } from './documents'

export interface DailyActivity {
  date: string
  queries: number
}

export interface AnalyticsData {
  document_count: number
  total_chunks: number
  total_size_bytes: number
  total_characters: number
  total_sections: number
  file_type_distribution: Record<string, number>
  status_distribution: Record<string, number>
  graph_entity_count: number
  graph_relationship_count: number
  graph_documents_processed: number
  graph_chunks_processed: number
  query_count: number
  average_latency_ms: number
  retrieval_strategy_distribution: Record<string, number>
  daily_activity: DailyActivity[]
}

export async function getAnalytics(): Promise<AnalyticsData> {
  const response = await api.get<AnalyticsData>('/analytics/')
  return response.data
}
