import axios from 'axios'

const API_BASE_URL =
  import.meta.env.VITE_API_BASE_URL || 'http://localhost:8000/api/v1'

export const api = axios.create({
  baseURL: API_BASE_URL,
  timeout: 120000,
})

export interface DocumentItem {
  document_id: string
  filename: string
  file_type: string
  file_size_bytes: number
  created_at: string
  section_count: number
  total_characters: number
  status: string
  chunk_count: number
  embedding_status: string | null
  vector_status: string | null
}

export interface DocumentListResponse {
  total: number
  offset: number
  limit: number
  documents: DocumentItem[]
}

export interface DocumentChunk {
  chunk_id: string
  document_id: string
  chunk_index: number
  source_section_index: number
  page_number: number | null
  text: string
  token_count: number
  start_char: number
  end_char: number
}

export interface DocumentChunksResponse {
  document_id: string
  total_chunks: number
  offset: number
  limit: number
  chunks: DocumentChunk[]
}

export interface DocumentDetail {
  document_id: string
  filename: string
  file_type: string
  file_size_bytes: number
  created_at: string
  section_count: number
  total_characters: number
  status: string
  sections: {
    section_index: number
    page_number: number | null
    text: string
  }[]
  chunk_count: number
}

export async function getDocuments(
  offset = 0,
  limit = 100,
): Promise<DocumentListResponse> {
  const response = await api.get<DocumentListResponse>('/documents/', {
    params: { offset, limit },
  })
  return response.data
}

export async function uploadDocument(
  file: File,
  onProgress?: (progress: number) => void,
): Promise<DocumentItem> {
  const data = new FormData()
  data.append('file', file)

  const response = await api.post('/documents/upload', data, {
    onUploadProgress: (event) => {
      if (event.total) {
        onProgress?.(Math.round((event.loaded / event.total) * 100))
      }
    },
  })

  return response.data
}

export async function getDocument(id: string): Promise<DocumentDetail> {
  const response = await api.get<DocumentDetail>(`/documents/${id}`)
  return response.data
}

export async function getDocumentChunks(
  id: string,
  offset = 0,
  limit = 20,
): Promise<DocumentChunksResponse> {
  const response = await api.get<DocumentChunksResponse>(
    `/documents/${id}/chunks`,
    { params: { offset, limit } },
  )
  return response.data
}
