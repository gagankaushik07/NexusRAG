import { api } from './documents'

export interface RetrievalInspectRequest {
  question: string
  top_k: number
  document_id?: string
}

export interface RetrievalCandidate {
  document_id: string
  chunk_id: string
  text: string
  hybrid_rrf_score: number
  hybrid_rank: number
  chunk_index: number | null
  page_number: number | null
}

export interface RerankedCandidate {
  document_id: string
  chunk_id: string
  text: string
  hybrid_rrf_score: number
  cross_encoder_score: number
  original_hybrid_rank: number
  final_rank: number
  chunk_index: number | null
  page_number: number | null
}

export interface RetrievalInspectResponse {
  question: string
  document_id: string | null
  retrieval_strategy: string
  candidate_limit: number
  requested_top_k: number
  candidate_count: number
  reranked_count: number
  execution_time_ms: number
  candidates: RetrievalCandidate[]
  results: RerankedCandidate[]
}

export async function inspectRetrieval(
  request: RetrievalInspectRequest,
): Promise<RetrievalInspectResponse> {
  const response = await api.post<RetrievalInspectResponse>(
    '/retrieval/inspect',
    request,
  )

  return response.data
}
