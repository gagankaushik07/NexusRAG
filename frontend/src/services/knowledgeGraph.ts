import { api } from './documents'

export interface GraphMention {
  document_id?: string
  filename?: string
  chunk_id?: string
  page_number?: number | null
  [key: string]: unknown
}

export interface GraphEntity {
  id: string
  name: string
  type: string
  description: string
  mentions: GraphMention[]
}

export interface GraphEvidence {
  document_id?: string
  filename?: string
  chunk_id?: string
  page_number?: number | null
  text?: string
  [key: string]: unknown
}

export interface GraphRelationship {
  id: string
  source: string
  target: string
  relation: string
  evidence: GraphEvidence[]
}

export interface KnowledgeGraphResponse {
  entities: GraphEntity[]
  relationships: GraphRelationship[]
  documents_processed: number
  chunks_processed: number
}

export async function getKnowledgeGraph(): Promise<KnowledgeGraphResponse> {
  const response = await api.get<KnowledgeGraphResponse>('/knowledge-graph/')
  return response.data
}
