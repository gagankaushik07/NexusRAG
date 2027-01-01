import { useEffect, useState } from 'react'
import { motion } from 'framer-motion'
import {
  Activity, BarChart3, Boxes, BrainCircuit, Clock3,
  Database, FileText, Network, RefreshCw, HardDrive,
} from 'lucide-react'
import {
  Area, AreaChart, CartesianGrid, ResponsiveContainer,
  Tooltip, XAxis, YAxis, PieChart, Pie, Cell,
} from 'recharts'
import { getAnalytics, type AnalyticsData } from '../services/analytics'
import './Analytics.css'

const chartColors = ['#292929', '#77736d', '#b5afa5', '#ded9d0', '#a18d75']

function formatBytes(bytes: number) {
  if (bytes < 1024) return `${bytes} B`
  return `${(bytes / 1024 / 1024).toFixed(2)} MB`
}

function formatNumber(value: number) {
  return new Intl.NumberFormat('en-IN').format(value)
}

export default function Analytics() {
  const [data, setData] = useState<AnalyticsData | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')

  async function load() {
    setLoading(true)
    setError('')
    try {
      setData(await getAnalytics())
    } catch {
      setError('Unable to load analytics. Check that the backend is running.')
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => { void load() }, [])

  if (loading) return <div className="analytics-state">Loading workspace analytics...</div>
  if (error || !data) return (
    <div className="analytics-state">
      <p>{error || 'Analytics unavailable.'}</p>
      <button className="analytics-refresh" onClick={() => void load()}>
        <RefreshCw size={15} /> Retry
      </button>
    </div>
  )

  const metrics = [
    { label: 'Indexed documents', value: formatNumber(data.document_count), detail: 'Documents in your workspace', icon: FileText },
    { label: 'Knowledge chunks', value: formatNumber(data.total_chunks), detail: 'Indexed content segments', icon: Boxes },
    { label: 'Knowledge entities', value: formatNumber(data.graph_entity_count), detail: 'Extracted graph entities', icon: BrainCircuit },
    { label: 'Relationships', value: formatNumber(data.graph_relationship_count), detail: 'Evidence-backed connections', icon: Network },
  ]

  const fileTypes = Object.entries(data.file_type_distribution).map(([name, value]) => ({ name: name.toUpperCase(), value }))
  const activity = data.daily_activity.map(item => ({
    ...item,
    label: new Date(`${item.date}T00:00:00`).toLocaleDateString('en-IN', { day: 'numeric', month: 'short' }),
  }))

  return (
    <motion.section className="analytics-page" initial={{ opacity: 0, y: 12 }} animate={{ opacity: 1, y: 0 }}>
      <header className="analytics-header">
        <div>
          <span className="analytics-eyebrow">WORKSPACE INTELLIGENCE</span>
          <h1>Evaluation & Analytics</h1>
          <p>Operational visibility across your documents, knowledge graph and retrieval pipeline.</p>
        </div>
        <button className="analytics-refresh" onClick={() => void load()}>
          <RefreshCw size={15} /> Refresh data
        </button>
      </header>

      <div className="analytics-metrics">
        {metrics.map((metric, index) => {
          const Icon = metric.icon
          return (
            <motion.article className="analytics-card" key={metric.label} initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: index * 0.06 }}>
              <div className="analytics-card-top"><span>{metric.label}</span><Icon size={18} /></div>
              <strong>{metric.value}</strong>
              <small>{metric.detail}</small>
            </motion.article>
          )
        })}
      </div>

      <div className="analytics-section-heading">
        <div><span className="analytics-eyebrow">SYSTEM OVERVIEW</span><h2>Knowledge base health</h2></div>
      </div>

      <div className="analytics-overview">
        <article className="analytics-panel">
          <div className="analytics-panel-heading"><Database size={18} /><h3>Content statistics</h3></div>
          <div className="analytics-stat-row"><span><HardDrive size={15} /> Storage used</span><strong>{formatBytes(data.total_size_bytes)}</strong></div>
          <div className="analytics-stat-row"><span><FileText size={15} /> Characters processed</span><strong>{formatNumber(data.total_characters)}</strong></div>
          <div className="analytics-stat-row"><span><Boxes size={15} /> Document sections</span><strong>{formatNumber(data.total_sections)}</strong></div>
          <div className="analytics-stat-row"><span><Activity size={15} /> Graph chunks processed</span><strong>{formatNumber(data.graph_chunks_processed)}</strong></div>
          <div className="analytics-stat-row"><span><Network size={15} /> Graph documents processed</span><strong>{formatNumber(data.graph_documents_processed)}</strong></div>
        </article>

        <article className="analytics-panel">
          <div className="analytics-panel-heading"><BarChart3 size={18} /><h3>File composition</h3></div>
          {fileTypes.length ? (
            <>
              <div className="analytics-donut">
                <ResponsiveContainer width="100%" height="100%">
                  <PieChart><Pie data={fileTypes} dataKey="value" nameKey="name" innerRadius={54} outerRadius={78} paddingAngle={3}>
                    {fileTypes.map((item, index) => <Cell key={item.name} fill={chartColors[index % chartColors.length]} />)}
                  </Pie><Tooltip /></PieChart>
                </ResponsiveContainer>
              </div>
              <div className="analytics-legend">
                {fileTypes.map((item, index) => <span key={item.name}><i style={{ background: chartColors[index % chartColors.length] }} />{item.name}<strong>{item.value}</strong></span>)}
              </div>
            </>
          ) : <p className="analytics-empty">No documents indexed yet.</p>}
        </article>
      </div>

      <div className="analytics-section-heading">
        <div><span className="analytics-eyebrow">RAG OPERATIONS</span><h2>Retrieval activity</h2></div>
      </div>

      <div className="analytics-overview">
        <article className="analytics-panel analytics-activity-panel">
          <div className="analytics-panel-heading"><Activity size={18} /><h3>Query activity</h3></div>
          <div className="analytics-query-total">{formatNumber(data.query_count)} <span>successful queries recorded</span></div>
          {activity.length ? (
            <div className="analytics-chart">
              <ResponsiveContainer width="100%" height="100%">
                <AreaChart data={activity}>
                  <defs><linearGradient id="queryFill" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stopColor="#77736d" stopOpacity={0.25} /><stop offset="95%" stopColor="#77736d" stopOpacity={0} /></linearGradient></defs>
                  <CartesianGrid stroke="#eae7e1" strokeDasharray="3 3" vertical={false} />
                  <XAxis dataKey="label" tick={{ fontSize: 11 }} axisLine={false} tickLine={false} />
                  <YAxis allowDecimals={false} tick={{ fontSize: 11 }} axisLine={false} tickLine={false} />
                  <Tooltip />
                  <Area type="monotone" dataKey="queries" stroke="#514d47" fill="url(#queryFill)" strokeWidth={2} />
                </AreaChart>
              </ResponsiveContainer>
            </div>
          ) : <p className="analytics-empty">Activity trends will appear after successful AI Workspace queries are recorded.</p>}
        </article>

        <article className="analytics-panel">
          <div className="analytics-panel-heading"><Clock3 size={18} /><h3>Response performance</h3></div>
          <div className="analytics-latency">{data.average_latency_ms.toFixed(1)} <span>ms average generation latency</span></div>
          <div className="analytics-stat-row"><span>Total queries</span><strong>{formatNumber(data.query_count)}</strong></div>
          <div className="analytics-stat-row"><span>Retrieval strategy</span><strong>{Object.keys(data.retrieval_strategy_distribution).length ? 'Hybrid RAG' : 'Awaiting activity'}</strong></div>
          <p className="analytics-footnote">Latency is calculated from recorded successful query events that include a generation latency.</p>
        </article>
      </div>

      <footer className="analytics-footer">NexusRAG · Workspace analytics · Created and developed by Gagan S.</footer>
    </motion.section>
  )
}
