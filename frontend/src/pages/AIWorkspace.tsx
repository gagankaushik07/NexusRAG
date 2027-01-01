import { useEffect, useRef, useState } from 'react'
import { motion } from 'framer-motion'
import {
  BookOpen,
  Bot,
  ChevronDown,
  Clock3,
  FileText,
  LoaderCircle,
  MessageSquare,
  Plus,
  Send,
  Sparkles,
} from 'lucide-react'
import { toast } from 'sonner'
import { getDocuments, type DocumentItem } from '../services/documents'
import {
  askKnowledgeBase,
  type QueryResponse,
  type RetrievedSource,
} from '../services/query'
import { getWorkspaceSettings } from '../services/settings'

interface ChatMessage {
  id: string
  role: 'user' | 'assistant'
  content: string
  result?: QueryResponse
  error?: boolean
}

function SourceCard({ source, index }: {
  source: RetrievedSource
  index: number
}) {
  const [expanded, setExpanded] = useState(false)

  return (
    <div className="ai-source-card">
      <button
        className="ai-source-heading"
        onClick={() => setExpanded((value) => !value)}
        aria-expanded={expanded}
      >
        <span className="ai-source-number">{index + 1}</span>
        <span className="ai-source-name">
          <strong>{source.filename}</strong>
          <small>
            {source.page_number != null
              ? `Page ${source.page_number}`
              : `Chunk ${source.chunk_index ?? '—'}`}
            {' · '}
            Relevance {(source.score * 100).toFixed(1)}%
          </small>
        </span>
        <ChevronDown
          size={17}
          className={expanded ? 'ai-chevron-open' : ''}
        />
      </button>

      {expanded && (
        <div className="ai-source-content">
          <p>{source.text}</p>
          <div className="ai-source-meta">
            <span>Chunk: {source.chunk_id}</span>
            {source.retrieval_score != null && (
              <span>Retrieval score: {source.retrieval_score.toFixed(4)}</span>
            )}
            {source.original_rank != null && (
              <span>Original rank: {source.original_rank}</span>
            )}
          </div>
        </div>
      )}
    </div>
  )
}

function AnswerCard({ result }: { result: QueryResponse }) {
  return (
    <div className="ai-answer">
      <div className="ai-answer-content">
        {result.answer || 'The retrieval pipeline returned no answer.'}
      </div>

      {result.total_results > 0 && (
        <div className="ai-answer-meta">
          <span><BookOpen size={13} /> {result.total_results} sources</span>
          {result.provider && <span>{result.provider}</span>}
          {result.model && <span>{result.model}</span>}
          {result.generation_latency_ms != null && (
            <span><Clock3 size={13} /> {Math.round(result.generation_latency_ms)} ms</span>
          )}
        </div>
      )}

      {result.sources.length > 0 && (
        <div className="ai-sources">
          <div className="ai-sources-title">
            <FileText size={15} />
            Retrieved evidence
            <span>{result.sources.length}</span>
          </div>
          {result.sources.map((source, index) => (
            <SourceCard
              key={source.chunk_id}
              source={source}
              index={index}
            />
          ))}
        </div>
      )}
    </div>
  )
}

export default function AIWorkspace() {
  const [documents, setDocuments] = useState<DocumentItem[]>([])
  const [documentId, setDocumentId] = useState('')
  const [topK, setTopK] = useState(5)
  const [question, setQuestion] = useState('')
  const [messages, setMessages] = useState<ChatMessage[]>([])
  const [loading, setLoading] = useState(false)
  const [documentsLoading, setDocumentsLoading] = useState(true)
  const [showSettings, setShowSettings] = useState(false)
  const textareaRef = useRef<HTMLTextAreaElement>(null)

  useEffect(() => {
    let active = true

    getWorkspaceSettings()
      .then((result) => {
        if (active) setTopK(result.default_top_k)
      })
      .catch(() => {
        if (active) toast.error('Unable to load the saved retrieval preference.')
      })

    getDocuments(0, 100)
      .then((result) => {
        if (active) setDocuments(result.documents)
      })
      .catch(() => {
        if (active) {
          toast.error('Unable to load documents for the workspace.')
        }
      })
      .finally(() => {
        if (active) setDocumentsLoading(false)
      })

    return () => {
      active = false
    }
  }, [])

  async function handleSubmit(event?: React.FormEvent) {
    event?.preventDefault()

    const trimmed = question.trim()

    if (!trimmed || loading) return

    if (trimmed.length < 3) {
      toast.error('Please enter at least 3 characters.')
      return
    }

    const userMessage: ChatMessage = {
      id: crypto.randomUUID(),
      role: 'user',
      content: trimmed,
    }

    setMessages((current) => [...current, userMessage])
    setQuestion('')
    setLoading(true)

    try {
      const result = await askKnowledgeBase({
        question: trimmed,
        top_k: topK,
        ...(documentId ? { document_id: documentId } : {}),
      })

      setMessages((current) => [
        ...current,
        {
          id: crypto.randomUUID(),
          role: 'assistant',
          content: result.answer || 'No answer was generated.',
          result,
        },
      ])
    } catch (error) {
      const detail =
        (error as {
          response?: { data?: { detail?: string } }
        }).response?.data?.detail

      const message = detail || 'Unable to complete the query. Check the backend and try again.'

      setMessages((current) => [
        ...current,
        {
          id: crypto.randomUUID(),
          role: 'assistant',
          content: message,
          error: true,
        },
      ])

      toast.error('Your question could not be processed.')
    } finally {
      setLoading(false)
      textareaRef.current?.focus()
    }
  }

  function startNewChat() {
    if (loading) return
    setMessages([])
    setQuestion('')
    textareaRef.current?.focus()
  }

  const readyDocuments = documents.filter(
    (document) => document.status === 'indexed',
  )

  return (
    <div className="ai-workspace">
      <header className="ai-page-header">
        <div>
          <span className="ai-eyebrow">INTELLIGENT KNOWLEDGE ASSISTANT</span>
          <h1>AI Workspace</h1>
          <p>Ask questions. Explore evidence. Understand your knowledge.</p>
        </div>

        <button
          className="ai-new-chat"
          onClick={startNewChat}
          disabled={loading}
        >
          <Plus size={16} /> New conversation
        </button>
      </header>

      <section className="ai-workspace-layout">
        <div className="ai-chat-panel">
          <div className="ai-chat-toolbar">
            <div className="ai-assistant-identity">
              <div className="ai-assistant-icon">
                <Sparkles size={19} />
              </div>
              <div>
                <strong>NexusRAG Assistant</strong>
                <span>
                  {readyDocuments.length} indexed documents available
                </span>
              </div>
            </div>

            <button
              className="ai-settings-button"
              onClick={() => setShowSettings((value) => !value)}
              aria-expanded={showSettings}
            >
              <span>Retrieval settings</span>
              <ChevronDown size={15} />
            </button>
          </div>

          {showSettings && (
            <div className="ai-settings-panel">
              <label>
                <span>Knowledge source</span>
                <select
                  value={documentId}
                  onChange={(event) => setDocumentId(event.target.value)}
                  disabled={loading || documentsLoading}
                >
                  <option value="">All indexed documents</option>
                  {readyDocuments.map((document) => (
                    <option
                      key={document.document_id}
                      value={document.document_id}
                    >
                      {document.filename}
                    </option>
                  ))}
                </select>
              </label>

              <label>
                <span>Retrieved passages: {topK}</span>
                <input
                  type="range"
                  min="1"
                  max="20"
                  value={topK}
                  onChange={(event) => setTopK(Number(event.target.value))}
                  disabled={loading}
                />
              </label>
            </div>
          )}

          <div className="ai-conversation">
            {messages.length === 0 ? (
              <motion.div
                className="ai-welcome"
                initial={{ opacity: 0, y: 12 }}
                animate={{ opacity: 1, y: 0 }}
              >
                <div className="ai-welcome-icon">
                  <Bot size={31} strokeWidth={1.5} />
                </div>
                <span className="ai-eyebrow">YOUR KNOWLEDGE, CONNECTED</span>
                <h2>What would you like to understand?</h2>
                <p>
                  Ask a question about your uploaded documents.
                  NexusRAG will retrieve relevant passages and generate
                  an evidence-grounded answer.
                </p>

                <div className="ai-suggestion-list">
                  {[
                    'Summarize the main ideas in my documents.',
                    'Explain the key concepts and methods.',
                    'What are the important findings?',
                  ].map((suggestion) => (
                    <button
                      key={suggestion}
                      onClick={() => setQuestion(suggestion)}
                      disabled={loading}
                    >
                      <MessageSquare size={15} />
                      {suggestion}
                    </button>
                  ))}
                </div>

                {readyDocuments.length === 0 && !documentsLoading && (
                  <div className="ai-no-documents">
                    No indexed documents are available. Upload and index a
                    document in the Document Library first.
                  </div>
                )}
              </motion.div>
            ) : (
              <div className="ai-message-list">
                {messages.map((message) => (
                  <motion.div
                    key={message.id}
                    className={`ai-message ai-message-${message.role}`}
                    initial={{ opacity: 0, y: 8 }}
                    animate={{ opacity: 1, y: 0 }}
                  >
                    <div className="ai-message-avatar">
                      {message.role === 'user'
                        ? 'G'
                        : <Sparkles size={17} />}
                    </div>

                    <div className="ai-message-body">
                      <span className="ai-message-label">
                        {message.role === 'user' ? 'You' : 'NexusRAG'}
                      </span>
                      {message.result ? (
                        <AnswerCard result={message.result} />
                      ) : (
                        <div className={message.error ? 'ai-error-answer' : 'ai-user-text'}>
                          {message.content}
                        </div>
                      )}
                    </div>
                  </motion.div>
                ))}

                {loading && (
                  <div className="ai-message ai-message-assistant">
                    <div className="ai-message-avatar">
                      <Sparkles size={17} />
                    </div>
                    <div className="ai-message-body">
                      <span className="ai-message-label">NexusRAG</span>
                      <div className="ai-thinking">
                        <LoaderCircle size={16} className="ai-spin" />
                        Retrieving evidence and generating an answer...
                      </div>
                    </div>
                  </div>
                )}
              </div>
            )}
          </div>

          <form className="ai-composer" onSubmit={handleSubmit}>
            <textarea
              ref={textareaRef}
              value={question}
              onChange={(event) => setQuestion(event.target.value)}
              onKeyDown={(event) => {
                if (
                  event.key === 'Enter' &&
                  !event.shiftKey &&
                  !event.nativeEvent.isComposing
                ) {
                  event.preventDefault()
                  void handleSubmit()
                }
              }}
              placeholder="Ask anything about your documents..."
              rows={2}
              maxLength={2000}
              disabled={loading}
            />
            <div className="ai-composer-footer">
              <span>Enter to send · Shift + Enter for a new line</span>
              <button
                type="submit"
                disabled={loading || question.trim().length < 3}
                aria-label="Send question"
              >
                {loading
                  ? <LoaderCircle size={17} className="ai-spin" />
                  : <Send size={17} />}
                Ask NexusRAG
              </button>
            </div>
          </form>
        </div>

        <aside className="ai-context-panel">
          <div className="ai-context-heading">
            <BookOpen size={18} />
            <h3>Knowledge context</h3>
          </div>

          <div className="ai-context-stat">
            <span>Indexed documents</span>
            <strong>{documentsLoading ? '—' : readyDocuments.length}</strong>
          </div>

          <div className="ai-context-stat">
            <span>Passages per query</span>
            <strong>{topK}</strong>
          </div>

          <div className="ai-context-divider" />

          <span className="ai-context-label">ACTIVE SOURCE</span>
          <div className="ai-active-source">
            <FileText size={17} />
            <span>
              {documentId
                ? documents.find((document) => document.document_id === documentId)?.filename
                : 'All indexed documents'}
            </span>
          </div>

          <div className="ai-context-divider" />

          <span className="ai-context-label">RETRIEVAL PIPELINE</span>
          <div className="ai-pipeline-list">
            {[
              'Dense vector retrieval',
              'BM25 keyword search',
              'Reciprocal Rank Fusion',
              'CrossEncoder reranking',
              'LLM answer generation',
            ].map((step, index) => (
              <div className="ai-pipeline-step" key={step}>
                <span>{index + 1}</span>
                {step}
              </div>
            ))}
          </div>

          <p className="ai-context-note">
            Answers are generated from retrieved document passages.
            Expand the evidence cards to inspect their source content.
          </p>
        </aside>
      </section>
    </div>
  )
}
