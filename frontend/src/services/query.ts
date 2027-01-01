import { api } from './documents'

export interface QueryRequest {
  question: string
  top_k: number
  document_id?: string
}

export interface RetrievedSource {
  document_id: string
  filename: string
  chunk_id: string
  page_number: number | null
  chunk_index: number | null
  text: string
  score: number
  retrieval_score: number | null
  original_rank: number | null
}

export interface QueryResponse {
  question: string
  answer: string | null
  provider: string | null
  model: string | null
  generation_latency_ms: number | null
  retrieval_strategy: string
  total_results: number
  sources: RetrievedSource[]
}

export async function askKnowledgeBase(
  request: QueryRequest,
): Promise<QueryResponse> {
  const response = await api.post<QueryResponse>('/query/', request)
  return response.data
}
