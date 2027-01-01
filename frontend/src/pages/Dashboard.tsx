import { motion } from 'framer-motion'
import {
  ArrowRight,
  Boxes,
  BrainCircuit,
  FileText,
  Network,
  Search,
  Sparkles,
} from 'lucide-react'
import { Link } from 'react-router-dom'

const features = [
  {
    icon: FileText,
    title: 'Document Intelligence',
    description:
      'Ingest and process PDFs, DOCX files, Markdown and source code in one knowledge workspace.',
    path: '/documents',
    action: 'Explore documents',
  },
  {
    icon: Boxes,
    title: 'Knowledge Universe',
    description:
      'Discover relationships between concepts and explore connected information across your documents.',
    path: '/universe',
    action: 'Explore universe',
  },
  {
    icon: BrainCircuit,
    title: 'Intelligent Retrieval',
    description:
      'Find relevant evidence using semantic retrieval, hybrid search and intelligent reranking.',
    path: '/retrieval',
    action: 'Explore retrieval',
  },
]

export default function Dashboard() {
  return (
    <div className="dashboard">
      <section className="hero-section">
        <motion.div
          className="hero-content"
          initial={{ opacity: 0, y: 20 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.6 }}
        >
          <div className="eyebrow">
            <Sparkles size={14} />
            <span>ENTERPRISE KNOWLEDGE INTELLIGENCE</span>
          </div>

          <h1>
            Knowledge is more
            <br />
            powerful when <span>connected.</span>
          </h1>

          <p className="hero-description">
            Transform your documents into an intelligent knowledge system.
            Search, understand and connect information with AI-powered
            retrieval.
          </p>

          <div className="hero-actions">
            <Link to="/documents" className="primary-button">
              Explore documents <ArrowRight size={17} />
            </Link>

            <Link to="/chat" className="secondary-button">
              Open AI workspace
            </Link>
          </div>
        </motion.div>

        <motion.div
          className="hero-visual"
          initial={{ opacity: 0, scale: 0.92 }}
          animate={{ opacity: 1, scale: 1 }}
          transition={{ duration: 0.8, delay: 0.15 }}
        >
          <div className="visual-orbit orbit-one" />
          <div className="visual-orbit orbit-two" />
          <div className="visual-orbit orbit-three" />

          <div className="visual-center">
            <Network size={38} strokeWidth={1.4} />
          </div>

          <div className="visual-node node-one">
            <FileText size={19} />
          </div>
          <div className="visual-node node-two">
            <BrainCircuit size={19} />
          </div>
          <div className="visual-node node-three">
            <Search size={19} />
          </div>
          <div className="visual-node node-four">
            <Boxes size={19} />
          </div>

          <span className="visual-caption">CONNECTED KNOWLEDGE</span>
        </motion.div>
      </section>

      <section className="feature-section">
        <div className="section-heading">
          <div>
            <span className="section-eyebrow">PLATFORM CAPABILITIES</span>
            <h2>One workspace. Connected intelligence.</h2>
            <p>
              Everything you need to turn unstructured information into
              useful knowledge.
            </p>
          </div>
        </div>

        <div className="feature-grid">
          {features.map((feature, index) => {
            const Icon = feature.icon

            return (
              <motion.div
                key={feature.path}
                initial={{ opacity: 0, y: 18 }}
                animate={{ opacity: 1, y: 0 }}
                transition={{ duration: 0.45, delay: index * 0.12 }}
              >
                <Link to={feature.path} className="feature-card">
                  <div className="feature-icon">
                    <Icon size={22} strokeWidth={1.7} />
                  </div>

                  <h3>{feature.title}</h3>
                  <p>{feature.description}</p>

                  <span className="feature-action">
                    {feature.action} <ArrowRight size={15} />
                  </span>
                </Link>
              </motion.div>
            )
          })}
        </div>
      </section>

      <footer className="dashboard-footer">
        <span>NexusRAG · Knowledge Intelligence Platform</span>
        <Link to="/about">About the project <ArrowRight size={14} /></Link>
      </footer>
    </div>
  )
}
