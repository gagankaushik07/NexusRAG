import { useEffect, useMemo, useState } from 'react'
import { Link } from 'react-router-dom'
import {
  Activity,
  AlertCircle,
  ArrowUpRight,
  Check,
  ChevronRight,
  CircleHelp,
  Cpu,
  Database,
  Info,
  RotateCcw,
  Save,
  Settings2,
  SlidersHorizontal,
  Sparkles,
  Workflow,
} from 'lucide-react'
import { toast } from 'sonner'
import { getKnowledgeGraph, type KnowledgeGraphResponse } from '../services/knowledgeGraph'
import {
  getWorkspaceSettings,
  updateWorkspaceSettings,
  type WorkspaceSettings,
} from '../services/settings'
import './SettingsPage.css'

const sections = [
  { id: 'general', label: 'General workspace', icon: Settings2 },
  { id: 'retrieval', label: 'Retrieval preferences', icon: SlidersHorizontal },
  { id: 'provider', label: 'AI provider', icon: Cpu },
  { id: 'knowledge-graph', label: 'Knowledge graph', icon: Workflow },
  { id: 'about', label: 'About NexusRAG', icon: Info },
]

const topKOptions = Array.from({ length: 20 }, (_, index) => index + 1)

function getErrorMessage(error: unknown): string {
  if (
    typeof error === 'object' &&
    error !== null &&
    'response' in error &&
    typeof error.response === 'object' &&
    error.response !== null &&
    'data' in error.response &&
    typeof error.response.data === 'object' &&
    error.response.data !== null &&
    'detail' in error.response.data &&
    typeof error.response.data.detail === 'string'
  ) {
    return error.response.data.detail
  }

  return 'Unable to connect to the NexusRAG API. Check the backend and try again.'
}

function SettingsPage() {
  const [settings, setSettings] = useState<WorkspaceSettings | null>(null)
  const [workspaceName, setWorkspaceName] = useState('')
  const [defaultTopK, setDefaultTopK] = useState(5)
  const [graph, setGraph] = useState<KnowledgeGraphResponse | null>(null)
  const [graphError, setGraphError] = useState(false)
  const [loading, setLoading] = useState(true)
  const [saving, setSaving] = useState(false)
  const [loadError, setLoadError] = useState('')

  const hasChanges = useMemo(
    () =>
      settings !== null &&
      (workspaceName !== settings.workspace_name ||
        defaultTopK !== settings.default_top_k),
    [defaultTopK, settings, workspaceName],
  )

  async function loadSettings() {
    setLoading(true)
    setLoadError('')

    try {
      const result = await getWorkspaceSettings()
      setSettings(result)
      setWorkspaceName(result.workspace_name)
      setDefaultTopK(result.default_top_k)
    } catch (error) {
      setLoadError(getErrorMessage(error))
    } finally {
      setLoading(false)
    }
  }

  async function loadGraph() {
    setGraphError(false)
    try {
      setGraph(await getKnowledgeGraph())
    } catch {
      setGraphError(true)
      setGraph(null)
    }
  }

  useEffect(() => {
    let active = true

    getWorkspaceSettings()
      .then((result) => {
        if (active) {
          setSettings(result)
          setWorkspaceName(result.workspace_name)
          setDefaultTopK(result.default_top_k)
        }
      })
      .catch((error: unknown) => {
        if (active) setLoadError(getErrorMessage(error))
      })
      .finally(() => {
        if (active) setLoading(false)
      })

    getKnowledgeGraph()
      .then((result) => {
        if (active) setGraph(result)
      })
      .catch(() => {
        if (active) {
          setGraphError(true)
          setGraph(null)
        }
      })

    return () => {
      active = false
    }
  }, [])

  async function saveChanges() {
    if (!settings || !hasChanges || saving) return

    const trimmedName = workspaceName.trim()
    if (!trimmedName || trimmedName.length > 80) {
      toast.error('Workspace name must contain 1 to 80 characters.')
      return
    }

    setSaving(true)
    try {
      const updated = await updateWorkspaceSettings({
        workspace_name: trimmedName,
        default_top_k: defaultTopK,
      })
      setSettings(updated)
      setWorkspaceName(updated.workspace_name)
      setDefaultTopK(updated.default_top_k)
      toast.success('Workspace settings saved.')
    } catch (error) {
      toast.error(getErrorMessage(error))
    } finally {
      setSaving(false)
    }
  }

  function discardChanges() {
    if (!settings) return
    setWorkspaceName(settings.workspace_name)
    setDefaultTopK(settings.default_top_k)
  }

  return (
    <div className="settings-page">
      <header className="settings-header">
        <div className="settings-title-block">
          <div className="settings-eyebrow">
            <Sparkles size={14} /> WORKSPACE CONTROL CENTER
          </div>
          <div className="settings-title-row">
            <h1>Settings</h1>
            {settings && (
              <span className="settings-workspace-badge">
                <span className="settings-status-dot" />
                {settings.workspace_name}
              </span>
            )}
          </div>
          <p>Manage the preferences that shape your NexusRAG workspace.</p>
        </div>

        <div className="settings-save-actions">
          {hasChanges && (
            <button
              className="settings-discard-button"
              type="button"
              onClick={discardChanges}
              disabled={saving}
            >
              <RotateCcw size={15} /> Discard
            </button>
          )}
          <button
            className="settings-save-button"
            type="button"
            onClick={() => void saveChanges()}
            disabled={!hasChanges || saving || loading}
          >
            {saving ? <Activity className="settings-spin" size={16} /> : <Save size={16} />}
            {saving ? 'Saving…' : 'Save changes'}
          </button>
        </div>
      </header>

      {loadError ? (
        <div className="settings-load-error" role="alert">
          <AlertCircle size={19} />
          <div>
            <strong>Settings could not be loaded</strong>
            <p>{loadError}</p>
          </div>
          <button type="button" onClick={() => void loadSettings()}>Try again</button>
        </div>
      ) : loading ? (
        <div className="settings-loading" role="status">
          <span className="settings-loading-indicator" /> Loading workspace configuration…
        </div>
      ) : (
        <div className="settings-layout">
          <aside className="settings-sidebar" aria-label="Settings sections">
            <span className="settings-sidebar-label">PREFERENCES</span>
            <nav>
              {sections.map(({ id, label, icon: Icon }) => (
                <a href={`#${id}`} key={id}>
                  <Icon size={16} />
                  <span>{label}</span>
                  <ChevronRight size={14} className="settings-nav-chevron" />
                </a>
              ))}
            </nav>
            <div className="settings-sidebar-note">
              <CircleHelp size={16} />
              <p>Preference changes apply to this NexusRAG backend.</p>
            </div>
          </aside>

          <div className="settings-sections">
            <section className="settings-card" id="general">
              <div className="settings-card-heading">
                <div className="settings-card-icon"><Settings2 size={18} /></div>
                <div>
                  <span>GENERAL WORKSPACE</span>
                  <h2>Workspace identity</h2>
                  <p>Set a clear name for this NexusRAG workspace.</p>
                </div>
              </div>
              <div className="settings-card-body">
                <label className="settings-field" htmlFor="workspace-name">
                  <span>Workspace name</span>
                  <input
                    id="workspace-name"
                    type="text"
                    value={workspaceName}
                    maxLength={80}
                    disabled={saving}
                    onChange={(event) => setWorkspaceName(event.target.value)}
                    placeholder="NexusRAG Workspace"
                    aria-describedby="workspace-name-help"
                  />
                  <small id="workspace-name-help">
                    1–80 characters. Saved to the backend workspace settings file.
                  </small>
                </label>
              </div>
            </section>

            <section className="settings-card" id="retrieval">
              <div className="settings-card-heading">
                <div className="settings-card-icon"><SlidersHorizontal size={18} /></div>
                <div>
                  <span>RETRIEVAL PREFERENCES</span>
                  <h2>Default answer context</h2>
                  <p>Choose how many passages retrieval returns when a request does not specify a count.</p>
                </div>
              </div>
              <div className="settings-card-body">
                <label className="settings-field settings-select-field" htmlFor="default-top-k">
                  <span>Default retrieved passages</span>
                  <select
                    id="default-top-k"
                    value={defaultTopK}
                    disabled={saving}
                    onChange={(event) => setDefaultTopK(Number(event.target.value))}
                  >
                    {topKOptions.map((value) => (
                      <option value={value} key={value}>{value} passages</option>
                    ))}
                  </select>
                  <small>Requests can still choose a different count. The supported range is 1–20.</small>
                </label>
                <div className="settings-inline-note">
                  <Info size={15} />
                  <span>Used by AI Workspace and Retrieval Explorer when they load this saved preference.</span>
                </div>
              </div>
            </section>

            <section className="settings-card" id="provider">
              <div className="settings-card-heading">
                <div className="settings-card-icon"><Cpu size={18} /></div>
                <div>
                  <span>AI PROVIDER AND MODEL</span>
                  <h2>Runtime configuration</h2>
                  <p>Read-only details reported by the running backend.</p>
                </div>
              </div>
              <div className="settings-card-body">
                <div className="settings-runtime-grid">
                  <div className="settings-runtime-item">
                    <span>Provider</span>
                    <strong>{settings?.ai_provider || 'Not reported'}</strong>
                  </div>
                  <div className="settings-runtime-item">
                    <span>Model</span>
                    <strong>{settings?.ai_model || 'Not reported'}</strong>
                  </div>
                  <div className="settings-runtime-item">
                    <span>Generation temperature</span>
                    <strong>{settings?.ai_temperature.toFixed(2) ?? '—'}</strong>
                  </div>
                  <div className="settings-runtime-item">
                    <span>Credential status</span>
                    <strong className={settings?.ai_configured ? 'settings-ready' : 'settings-needs-config'}>
                      <span className="settings-runtime-dot" />
                      {settings?.ai_configured ? 'Present' : 'Not configured'}
                    </strong>
                  </div>
                </div>
                <p className="settings-security-note">
                  Provider credentials and model configuration are managed by the backend environment. Secret values are never returned to this page. Credential presence does not verify provider connectivity.
                </p>
              </div>
            </section>

            <section className="settings-card" id="knowledge-graph">
              <div className="settings-card-heading">
                <div className="settings-card-icon"><Workflow size={18} /></div>
                <div>
                  <span>KNOWLEDGE GRAPH</span>
                  <h2>Graph status</h2>
                  <p>Live counts from the graph currently stored by NexusRAG.</p>
                </div>
                <button
                  className="settings-refresh-button"
                  type="button"
                  onClick={() => void loadGraph()}
                  aria-label="Refresh knowledge graph status"
                >
                  <RotateCcw size={15} /> Refresh
                </button>
              </div>
              <div className="settings-card-body">
                {graphError ? (
                  <div className="settings-graph-unavailable" role="status">
                    <AlertCircle size={17} />
                    <span>Graph status is unavailable from the backend right now.</span>
                    <button type="button" onClick={() => void loadGraph()}>Retry</button>
                  </div>
                ) : graph ? (
                  <>
                    <div className="settings-graph-stats">
                      <div><span>Entities</span><strong>{graph.entities.length.toLocaleString()}</strong></div>
                      <div><span>Relationships</span><strong>{graph.relationships.length.toLocaleString()}</strong></div>
                      <div><span>Documents processed</span><strong>{graph.documents_processed.toLocaleString()}</strong></div>
                      <div><span>Chunks processed</span><strong>{graph.chunks_processed.toLocaleString()}</strong></div>
                    </div>
                    <Link className="settings-text-link" to="/universe">
                      Open Knowledge Universe <ArrowUpRight size={14} />
                    </Link>
                  </>
                ) : (
                  <div className="settings-graph-loading" role="status">Loading live graph status…</div>
                )}
              </div>
            </section>

            <section className="settings-card settings-about-card" id="about">
              <div className="settings-card-heading">
                <div className="settings-card-icon"><Database size={18} /></div>
                <div>
                  <span>ABOUT</span>
                  <h2>NexusRAG</h2>
                  <p>Enterprise knowledge intelligence for evidence-grounded answers.</p>
                </div>
              </div>
              <div className="settings-card-body settings-about-body">
                <p>
                  NexusRAG connects document ingestion, hybrid retrieval, reranking, AI generation, and a knowledge graph in one workspace.
                </p>
                <div className="settings-about-meta">
                  <span>Backend API version</span>
                  <strong>{settings?.app_version || 'Not reported'}</strong>
                </div>
                <a
                  className="settings-text-link"
                  href="https://github.com/gagankaushik07/NexusRAG"
                  target="_blank"
                  rel="noreferrer"
                >
                  NexusRAG on GitHub <ArrowUpRight size={14} />
                </a>
              </div>
            </section>

            <div className={`settings-change-status${hasChanges ? ' is-dirty' : ''}`} aria-live="polite">
              {hasChanges ? <><span className="settings-unsaved-dot" /> Unsaved changes</> : <><Check size={14} /> All settings saved</>}
            </div>
          </div>
        </div>
      )}
    </div>
  )
}

export default SettingsPage
