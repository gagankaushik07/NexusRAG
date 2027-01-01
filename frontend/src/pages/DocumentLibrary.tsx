import { useCallback, useEffect, useMemo, useState } from 'react'
import { useDropzone } from 'react-dropzone'
import { AnimatePresence, motion } from 'framer-motion'
import {
  AlertCircle,
  ChevronLeft,
  ChevronRight,
  CloudUpload,
  File,
  FileCode2,
  FileText,
  FileType2,
  LoaderCircle,
  RefreshCw,
  Search,
  X,
  Layers3,
  Database,
  Clock3,
} from 'lucide-react'
import { toast } from 'sonner'
import {
  getDocument,
  getDocumentChunks,
  getDocuments,
  uploadDocument,
  type DocumentChunk,
  type DocumentDetail,
  type DocumentItem,
} from '../services/documents'

const ACCEPTED_TYPES = {
  'application/pdf': ['.pdf'],
  'application/vnd.openxmlformats-officedocument.wordprocessingml.document': ['.docx'],
  'text/plain': ['.txt'],
  'text/markdown': ['.md', '.markdown'],
  'text/x-python': ['.py'],
  'text/javascript': ['.js', '.jsx'],
  'text/typescript': ['.ts', '.tsx'],
  'application/json': ['.json'],
  'text/html': ['.html'],
  'text/css': ['.css'],
}

function formatBytes(bytes: number) {
  if (bytes < 1024) return `${bytes} B`
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`
}

function formatDate(value: string) {
  const date = new Date(value)
  return Number.isNaN(date.getTime())
    ? 'Unknown date'
    : date.toLocaleDateString(undefined, {
        day: 'numeric',
        month: 'short',
        year: 'numeric',
      })
}

function FileIcon({ type }: { type: string }) {
  if (type === 'pdf') return <FileText size={20} />
  if (['py', 'js', 'jsx', 'ts', 'tsx', 'html', 'css'].includes(type)) {
    return <FileCode2 size={20} />
  }
  if (type === 'docx') return <FileType2 size={20} />
  return <File size={20} />
}

function statusLabel(status: string) {
  if (status === 'indexed') return 'Indexed'
  if (status === 'parsed') return 'Parsed'
  return status.replaceAll('_', ' ')
}

export default function DocumentLibrary() {
  const [documents, setDocuments] = useState<DocumentItem[]>([])
  const [total, setTotal] = useState(0)
  const [loading, setLoading] = useState(true)
  const [refreshing, setRefreshing] = useState(false)
  const [search, setSearch] = useState('')
  const [filter, setFilter] = useState('all')
  const [uploading, setUploading] = useState(false)
  const [uploadProgress, setUploadProgress] = useState(0)
  const [selected, setSelected] = useState<DocumentItem | null>(null)
  const [detail, setDetail] = useState<DocumentDetail | null>(null)
  const [chunks, setChunks] = useState<DocumentChunk[]>([])
  const [detailLoading, setDetailLoading] = useState(false)
  const [chunkOffset, setChunkOffset] = useState(0)
  const [chunkTotal, setChunkTotal] = useState(0)

  const loadDocuments = useCallback(async () => {
    try {
      const result = await getDocuments(0, 100)
      setDocuments(result.documents)
      setTotal(result.total)
    } catch {
      toast.error('Unable to load documents. Check the backend connection.')
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => {
    let active = true

    getDocuments(0, 100)
      .then((result) => {
        if (!active) return
        setDocuments(result.documents)
        setTotal(result.total)
      })
      .catch(() => {
        if (active) {
          toast.error('Unable to load documents. Check the backend connection.')
        }
      })
      .finally(() => {
        if (active) setLoading(false)
      })

    return () => {
      active = false
    }
  }, [])

  const handleUpload = useCallback(async (files: File[]) => {
    if (!files.length) return

    setUploading(true)
    setUploadProgress(0)

    try {
      for (const file of files) {
        toast.info(`Uploading ${file.name}`)
        await uploadDocument(file, setUploadProgress)
        toast.success(`${file.name} indexed successfully`)
      }
      await loadDocuments()
    } catch (error: unknown) {
      const message =
        typeof error === 'object' &&
        error !== null &&
        'response' in error &&
        typeof error.response === 'object' &&
        error.response !== null &&
        'data' in error.response &&
        typeof error.response.data === 'object' &&
        error.response.data !== null &&
        'detail' in error.response.data
          ? String(error.response.data.detail)
          : 'Document upload failed. Please check the file and backend.'
      toast.error(message)
    } finally {
      setUploading(false)
      setUploadProgress(0)
    }
  }, [loadDocuments])

  const onDrop = useCallback((acceptedFiles: File[]) => {
    void handleUpload(acceptedFiles)
  }, [handleUpload])

  const { getRootProps, getInputProps, isDragActive, open } = useDropzone({
    onDrop,
    accept: ACCEPTED_TYPES,
    maxSize: 25 * 1024 * 1024,
    multiple: true,
    noClick: true,
    noKeyboard: true,
  })

  const openDocument = async (document: DocumentItem) => {
    setSelected(document)
    setDetail(null)
    setChunks([])
    setChunkOffset(0)
    setDetailLoading(true)

    try {
      const [documentDetail, chunkResult] = await Promise.all([
        getDocument(document.document_id),
        getDocumentChunks(document.document_id, 0, 20),
      ])
      setDetail(documentDetail)
      setChunks(chunkResult.chunks)
      setChunkTotal(chunkResult.total_chunks)
    } catch {
      toast.error('Unable to load document details.')
    } finally {
      setDetailLoading(false)
    }
  }

  const loadMoreChunks = async (nextOffset: number) => {
    if (!selected) return
    try {
      const result = await getDocumentChunks(
        selected.document_id,
        nextOffset,
        20,
      )
      setChunks(result.chunks)
      setChunkOffset(nextOffset)
    } catch {
      toast.error('Unable to load document chunks.')
    }
  }

  const filteredDocuments = useMemo(() => {
    const query = search.trim().toLowerCase()
    return documents.filter((document) => {
      const matchesSearch =
        !query ||
        document.filename.toLowerCase().includes(query) ||
        document.file_type.toLowerCase().includes(query)

      const matchesType =
        filter === 'all' || document.file_type === filter

      return matchesSearch && matchesType
    })
  }, [documents, search, filter])

  const fileTypes = [...new Set(documents.map((item) => item.file_type))]

  return (
    <div className="library-page" {...getRootProps()}>
      <input {...getInputProps()} />

      <div className="library-heading">
        <div>
          <div className="library-eyebrow">KNOWLEDGE MANAGEMENT</div>
          <h1>Document Library</h1>
          <p>
            Your knowledge starts here. Upload, organize and inspect
            the documents powering your AI workspace.
          </p>
        </div>

        <button
          className="library-refresh"
          onClick={async () => {
            setRefreshing(true)
            await loadDocuments()
            setRefreshing(false)
          }}
          disabled={refreshing}
        >
          <RefreshCw size={16} className={refreshing ? 'spin' : ''} />
          Refresh
        </button>
      </div>

      <div className="library-stats">
        <div className="library-stat">
          <span className="library-stat-icon"><FileText size={19} /></span>
          <div><strong>{total}</strong><span>Documents</span></div>
        </div>
        <div className="library-stat">
          <span className="library-stat-icon"><Layers3 size={19} /></span>
          <div>
            <strong>{documents.reduce((sum, item) => sum + item.chunk_count, 0).toLocaleString()}</strong>
            <span>Indexed chunks</span>
          </div>
        </div>
        <div className="library-stat">
          <span className="library-stat-icon"><Database size={19} /></span>
          <div>
            <strong>{documents.filter((item) => item.vector_status === 'persisted').length}</strong>
            <span>Vector indexed</span>
          </div>
        </div>
        <div className="library-stat">
          <span className="library-stat-icon"><Clock3 size={19} /></span>
          <div>
            <strong>{documents.filter((item) => item.status === 'indexed').length}</strong>
            <span>Ready to query</span>
          </div>
        </div>
      </div>

      <motion.div
        className={`library-dropzone${isDragActive ? ' dragging' : ''}`}
        animate={{ scale: isDragActive ? 1.008 : 1 }}
        transition={{ duration: 0.15 }}
      >
        <div className="upload-icon"><CloudUpload size={29} /></div>
        <h2>{isDragActive ? 'Drop your documents here' : 'Add knowledge to NexusRAG'}</h2>
        <p>Drag and drop your files here, or select them from your device.</p>
        <button
          className="library-primary-button"
          onClick={open}
          disabled={uploading}
        >
          <CloudUpload size={17} />
          Choose documents
        </button>
        <span className="upload-formats">
          PDF · DOCX · TXT · Markdown · Source code · Maximum 25 MB per file
        </span>

        {uploading && (
          <div className="upload-progress">
            <div className="upload-progress-label">
              <span>Processing document</span>
              <strong>{uploadProgress}%</strong>
            </div>
            <div className="upload-progress-track">
              <div style={{ width: `${uploadProgress}%` }} />
            </div>
            <small>Uploading, parsing, chunking and indexing may take longer than the file transfer.</small>
          </div>
        )}
      </motion.div>

      <div className="library-list-header">
        <div>
          <h2>All documents</h2>
          <span>{filteredDocuments.length} documents displayed</span>
        </div>
        <div className="library-controls">
          <div className="library-search">
            <Search size={16} />
            <input
              value={search}
              onChange={(event) => setSearch(event.target.value)}
              placeholder="Search documents..."
            />
          </div>
          <select value={filter} onChange={(event) => setFilter(event.target.value)}>
            <option value="all">All file types</option>
            {fileTypes.map((type) => (
              <option key={type} value={type}>{type.toUpperCase()}</option>
            ))}
          </select>
        </div>
      </div>

      {loading ? (
        <div className="library-state">
          <LoaderCircle className="spin" size={25} />
          <span>Loading your knowledge base...</span>
        </div>
      ) : filteredDocuments.length === 0 ? (
        <div className="library-empty">
          <FileText size={30} />
          <h3>{search ? 'No matching documents' : 'Your library is empty'}</h3>
          <p>
            {search
              ? 'Try another search term or file type.'
              : 'Upload your first document to start building your knowledge base.'}
          </p>
        </div>
      ) : (
        <div className="library-table-wrap">
          <table className="library-table">
            <thead>
              <tr>
                <th>DOCUMENT</th>
                <th>SIZE</th>
                <th>CONTENT</th>
                <th>STATUS</th>
                <th>ADDED</th>
                <th />
              </tr>
            </thead>
            <tbody>
              {filteredDocuments.map((document) => (
                <tr
                  key={document.document_id}
                  onClick={() => void openDocument(document)}
                  tabIndex={0}
                  onKeyDown={(event) => {
                    if (event.key === 'Enter') void openDocument(document)
                  }}
                >
                  <td>
                    <div className="library-file-cell">
                      <span className="library-file-icon">
                        <FileIcon type={document.file_type} />
                      </span>
                      <div>
                        <strong>{document.filename}</strong>
                        <small>{document.file_type.toUpperCase()}</small>
                      </div>
                    </div>
                  </td>
                  <td>{formatBytes(document.file_size_bytes)}</td>
                  <td>
                    <strong>{document.section_count}</strong> sections
                    <small className="library-secondary">
                      {document.chunk_count} chunks
                    </small>
                  </td>
                  <td>
                    <span className={`library-status ${document.status === 'indexed' ? 'ready' : 'pending'}`}>
                      <span />
                      {statusLabel(document.status)}
                    </span>
                  </td>
                  <td>{formatDate(document.created_at)}</td>
                  <td><ChevronRight size={17} /></td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      <AnimatePresence>
        {selected && (
          <motion.div
            className="library-modal-backdrop"
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            onMouseDown={(event) => {
              if (event.target === event.currentTarget) setSelected(null)
            }}
          >
            <motion.section
              className="library-detail-panel"
              initial={{ x: 35, opacity: 0 }}
              animate={{ x: 0, opacity: 1 }}
              exit={{ x: 35, opacity: 0 }}
            >
              <div className="library-detail-header">
                <div>
                  <span>DOCUMENT INSPECTOR</span>
                  <h2>Document details</h2>
                </div>
                <button onClick={() => setSelected(null)} aria-label="Close details">
                  <X size={20} />
                </button>
              </div>

              {detailLoading ? (
                <div className="library-state">
                  <LoaderCircle className="spin" size={24} />
                  Loading document...
                </div>
              ) : detail ? (
                <>
                  <div className="library-detail-file">
                    <span className="library-file-icon"><FileIcon type={detail.file_type} /></span>
                    <div><strong>{detail.filename}</strong><small>{formatBytes(detail.file_size_bytes)}</small></div>
                  </div>

                  <div className="library-detail-grid">
                    <div><span>Sections</span><strong>{detail.section_count}</strong></div>
                    <div><span>Chunks</span><strong>{detail.chunk_count}</strong></div>
                    <div><span>Characters</span><strong>{detail.total_characters.toLocaleString()}</strong></div>
                    <div><span>Status</span><strong>{statusLabel(detail.status)}</strong></div>
                  </div>

                  <div className="library-detail-section">
                    <h3>Indexed chunks</h3>
                    <span className="library-secondary">
                      {chunkTotal.toLocaleString()} total chunks · Showing {chunks.length}
                    </span>

                    {chunks.map((chunk) => (
                      <article className="library-chunk" key={chunk.chunk_id}>
                        <div>
                          <strong>Chunk {chunk.chunk_index + 1}</strong>
                          <span>{chunk.token_count} tokens · Section {chunk.source_section_index + 1}</span>
                        </div>
                        <p>{chunk.text}</p>
                      </article>
                    ))}

                    <div className="library-pagination">
                      <button
                        disabled={chunkOffset === 0}
                        onClick={() => void loadMoreChunks(Math.max(0, chunkOffset - 20))}
                      >
                        <ChevronLeft size={15} /> Previous
                      </button>
                      <button
                        disabled={chunkOffset + chunks.length >= chunkTotal}
                        onClick={() => void loadMoreChunks(chunkOffset + 20)}
                      >
                        Next <ChevronRight size={15} />
                      </button>
                    </div>
                  </div>
                </>
              ) : (
                <div className="library-state"><AlertCircle size={20} /> Unable to load document.</div>
              )}
            </motion.section>
          </motion.div>
        )}
      </AnimatePresence>

      {isDragActive && <div className="library-drag-overlay">Drop files to upload</div>}
      <span className="library-screen-reader">
        {detail ? `Opened ${detail.filename}` : ''}
      </span>
    </div>
  )
}
