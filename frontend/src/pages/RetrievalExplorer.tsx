import { useEffect, useState, type FormEvent } from 'react'
import {
  Activity,
  ArrowDown,
  ArrowUp,
  ArrowUpDown,
  CheckCircle2,
  Clock3,
  FileText,
  FlaskConical,
  Layers3,
  LoaderCircle,
  Search,
  ShieldCheck,
  Sparkles,
  Target,
  XCircle,
} from 'lucide-react'
import { getDocuments, type DocumentItem } from '../services/documents'
import {
  inspectRetrieval,
  type RetrievalInspectResponse,
} from '../services/retrieval'
import { getWorkspaceSettings } from '../services/settings'

type ResultTab = 'reranked' | 'candidates'

function formatScore(value: number): string {
  return value.toFixed(6)
}

function RetrievalExplorer() {
  const [documents, setDocuments] = useState<DocumentItem[]>([])
  const [question, setQuestion] = useState('')
  const [documentId, setDocumentId] = useState('')
  const [topK, setTopK] = useState(5)
  const [activeTab, setActiveTab] = useState<ResultTab>('reranked')
  const [result, setResult] = useState<RetrievalInspectResponse | null>(null)
  const [loading, setLoading] = useState(false)
  const [documentsLoading, setDocumentsLoading] = useState(true)
  const [error, setError] = useState('')

  useEffect(() => {
    let active = true

    getWorkspaceSettings()
      .then((response) => {
        if (active) setTopK(response.default_top_k)
      })
      .catch(() => {
        if (active) setError('Unable to load the saved retrieval preference. Using 5 passages.')
      })

    async function loadDocuments() {
      try {
        const response = await getDocuments(0, 100)
        if (active) setDocuments(response.documents)
      } catch {
        if (active) setError('Unable to load the document list.')
      } finally {
        if (active) setDocumentsLoading(false)
      }
    }

    void loadDocuments()

    return () => {
      active = false
    }
  }, [])

  async function handleInspect(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()

    const cleanedQuestion = question.trim()

    if (cleanedQuestion.length < 3) {
      setError('Enter a question containing at least three characters.')
      return
    }

    setLoading(true)
    setError('')
    setResult(null)

    try {
      const response = await inspectRetrieval({
        question: cleanedQuestion,
        top_k: topK,
        ...(documentId ? { document_id: documentId } : {}),
      })

      setResult(response)
    } catch (err) {
      const message =
        typeof err === 'object' &&
        err !== null &&
        'response' in err &&
        typeof err.response === 'object' &&
        err.response !== null &&
        'data' in err.response &&
        typeof err.response.data === 'object' &&
        err.response.data !== null &&
        'detail' in err.response.data &&
        typeof err.response.data.detail === 'string'
          ? err.response.data.detail
          : 'Retrieval inspection failed. Check the backend connection and try again.'

      setError(message)
    } finally {
      setLoading(false)
    }
  }

  const visibleItems =
    activeTab === 'reranked'
      ? result?.results ?? []
      : result?.candidates ?? []

  return (
    <div className="retrieval-page">
      <header className="retrieval-header">
        <div>
          <div className="retrieval-eyebrow">
            <FlaskConical size={14} />
            RETRIEVAL DIAGNOSTICS
          </div>
          <h1>Retrieval Explorer</h1>
          <p>
            Investigate how NexusRAG retrieves evidence and ranks the most
            relevant passages from your knowledge base.
          </p>
        </div>

        <div className="retrieval-live-indicator">
          <span />
          Live pipeline
        </div>
      </header>

      <form className="retrieval-query-panel" onSubmit={handleInspect}>
        <div className="retrieval-panel-heading">
          <div className="retrieval-heading-icon">
            <Search size={19} />
          </div>
          <div>
            <h2>Inspection query</h2>
            <p>Run the actual hybrid retrieval and reranking pipeline.</p>
          </div>
        </div>

        <label className="retrieval-field-label" htmlFor="retrieval-question">
          Your question
        </label>

        <textarea
          id="retrieval-question"
          className="retrieval-question-input"
          value={question}
          onChange={(event) => setQuestion(event.target.value)}
          placeholder="Ask something about the documents in your knowledge base..."
          rows={3}
          maxLength={2000}
        />

        <div className="retrieval-query-controls">
          <div className="retrieval-control-group">
            <label htmlFor="retrieval-document">Document scope</label>
            <select
              id="retrieval-document"
              value={documentId}
              onChange={(event) => setDocumentId(event.target.value)}
              disabled={documentsLoading}
            >
              <option value="">All indexed documents</option>
              {documents.map((document) => (
                <option
                  key={document.document_id}
                  value={document.document_id}
                >
                  {document.filename}
                </option>
              ))}
            </select>
          </div>

          <div className="retrieval-control-group retrieval-topk-control">
            <label htmlFor="retrieval-topk">Final results (top K)</label>
            <select
              id="retrieval-topk"
              value={topK}
              onChange={(event) => setTopK(Number(event.target.value))}
            >
              {Array.from({ length: 20 }, (_, index) => index + 1).map((value) => (
                <option key={value} value={value}>
                  {value} results
                </option>
              ))}
            </select>
          </div>

          <button
            className="retrieval-run-button"
            type="submit"
            disabled={loading || question.trim().length < 3}
          >
            {loading ? (
              <LoaderCircle className="retrieval-spin" size={17} />
            ) : (
              <Search size={17} />
            )}
            {loading ? 'Inspecting...' : 'Run inspection'}
          </button>
        </div>

        {error && (
          <div className="retrieval-error" role="alert">
            <XCircle size={17} />
            {error}
          </div>
        )}
      </form>

      {loading && (
        <div className="retrieval-loading">
          <LoaderCircle className="retrieval-spin" size={25} />
          <div>
            <strong>Inspecting retrieval pipeline</strong>
            <span>Retrieving candidates and applying CrossEncoder reranking.</span>
          </div>
        </div>
      )}

      {!result && !loading && (
        <div className="retrieval-empty">
          <div className="retrieval-empty-icon">
            <Layers3 size={30} />
          </div>
          <h2>Explore your retrieval pipeline</h2>
          <p>
            Submit a question to inspect the actual candidate passages,
            hybrid RRF scores, CrossEncoder scores and ranking changes.
          </p>
        </div>
      )}

      {result && (
        <>
          <section className="retrieval-metrics">
            <article className="retrieval-metric">
              <div className="retrieval-metric-icon">
                <Layers3 size={18} />
              </div>
              <span>Hybrid candidates</span>
              <strong>{result.candidate_count}</strong>
              <small>Retrieved before reranking</small>
            </article>

            <article className="retrieval-metric">
              <div className="retrieval-metric-icon">
                <Target size={18} />
              </div>
              <span>Reranked results</span>
              <strong>{result.reranked_count}</strong>
              <small>Final returned passages</small>
            </article>

            <article className="retrieval-metric">
              <div className="retrieval-metric-icon">
                <Clock3 size={18} />
              </div>
              <span>Execution time</span>
              <strong>{result.execution_time_ms.toFixed(2)}<small> ms</small></strong>
              <small>Measured API execution time</small>
            </article>

            <article className="retrieval-metric">
              <div className="retrieval-metric-icon">
                <Activity size={18} />
              </div>
              <span>Candidate capacity</span>
              <strong>{result.candidate_limit}</strong>
              <small>Configured pipeline limit</small>
            </article>
          </section>

          <section className="retrieval-strategy">
            <div className="retrieval-strategy-title">
              <ShieldCheck size={18} />
              <strong>Active retrieval strategy</strong>
            </div>
            <div className="retrieval-strategy-flow">
              <span>Dense retrieval</span>
              <ArrowDown size={15} />
              <span>BM25</span>
              <ArrowDown size={15} />
              <span>RRF fusion</span>
              <ArrowDown size={15} />
              <span>CrossEncoder</span>
              <ArrowDown size={15} />
              <span className="retrieval-final-stage">Final ranking</span>
            </div>
            <small>{result.retrieval_strategy}</small>
          </section>

          <section className="retrieval-results">
            <div className="retrieval-results-heading">
              <div>
                <div className="retrieval-eyebrow">EVIDENCE INSPECTION</div>
                <h2>Retrieved passages</h2>
                <p>Compare initial hybrid candidates with final reranked evidence.</p>
              </div>
              <div className="retrieval-result-count">
                {visibleItems.length} passages
              </div>
            </div>

            <div className="retrieval-tabs">
              <button
                type="button"
                className={activeTab === 'reranked' ? 'active' : ''}
                onClick={() => setActiveTab('reranked')}
              >
                <Sparkles size={15} />
                Final reranked results
                <span>{result.reranked_count}</span>
              </button>
              <button
                type="button"
                className={activeTab === 'candidates' ? 'active' : ''}
                onClick={() => setActiveTab('candidates')}
              >
                <Layers3 size={15} />
                Original candidates
                <span>{result.candidate_count}</span>
              </button>
            </div>

            {visibleItems.length === 0 ? (
              <div className="retrieval-no-results">
                <FileText size={24} />
                <strong>No relevant passages found</strong>
                <span>
                  The retrieval pipeline returned no evidence for this query.
                </span>
              </div>
            ) : (
              <div className="retrieval-evidence-list">
                {activeTab === 'reranked'
                  ? result.results.map((item) => {
                      const movement =
                        item.original_hybrid_rank - item.final_rank

                      return (
                        <article
                          className="retrieval-evidence-card"
                          key={`${item.document_id}-${item.chunk_id}`}
                        >
                          <div className="retrieval-evidence-top">
                            <div className="retrieval-rank">
                              <span>FINAL RANK</span>
                              <strong>#{item.final_rank}</strong>
                            </div>

                            <div className="retrieval-score-group">
                              <div>
                                <span>Hybrid RRF</span>
                                <strong>{formatScore(item.hybrid_rrf_score)}</strong>
                              </div>
                              <div>
                                <span>CrossEncoder</span>
                                <strong>{item.cross_encoder_score.toFixed(4)}</strong>
                              </div>
                            </div>

                            <div className="retrieval-movement">
                              {movement > 0 ? (
                                <>
                                  <ArrowUp size={16} />
                                  <strong>+{movement}</strong>
                                </>
                              ) : movement < 0 ? (
                                <>
                                  <ArrowDown size={16} />
                                  <strong>{movement}</strong>
                                </>
                              ) : (
                                <>
                                  <ArrowUpDown size={16} />
                                  <strong>0</strong>
                                </>
                              )}
                              <span>Rank change</span>
                            </div>
                          </div>

                          <div className="retrieval-evidence-meta">
                            <span><FileText size={13} /> {item.chunk_id}</span>
                            <span>Original rank #{item.original_hybrid_rank}</span>
                            {item.page_number !== null && (
                              <span>Page {item.page_number}</span>
                            )}
                            {item.chunk_index !== null && (
                              <span>Chunk {item.chunk_index}</span>
                            )}
                          </div>

                          <p className="retrieval-evidence-text">{item.text}</p>
                        </article>
                      )
                    })
                  : result.candidates.map((item) => (
                      <article
                        className="retrieval-evidence-card"
                        key={`${item.document_id}-${item.chunk_id}`}
                      >
                        <div className="retrieval-evidence-top">
                          <div className="retrieval-rank">
                            <span>HYBRID RANK</span>
                            <strong>#{item.hybrid_rank}</strong>
                          </div>
                          <div className="retrieval-score-group">
                            <div>
                              <span>RRF fusion score</span>
                              <strong>{formatScore(item.hybrid_rrf_score)}</strong>
                            </div>
                          </div>
                        </div>

                        <div className="retrieval-evidence-meta">
                          <span><FileText size={13} /> {item.chunk_id}</span>
                          {item.page_number !== null && (
                            <span>Page {item.page_number}</span>
                          )}
                          {item.chunk_index !== null && (
                            <span>Chunk {item.chunk_index}</span>
                          )}
                        </div>

                        <p className="retrieval-evidence-text">{item.text}</p>
                      </article>
                    ))}
              </div>
            )}

            <div className="retrieval-results-footer">
              <CheckCircle2 size={15} />
              Scores are raw model/retrieval scores, not calibrated probabilities.
            </div>
          </section>
        </>
      )}
    </div>
  )
}

export default RetrievalExplorer
