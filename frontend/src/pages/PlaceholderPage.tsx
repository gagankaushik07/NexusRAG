import { motion } from 'framer-motion'
import { ArrowLeft, Construction, Network } from 'lucide-react'
import { Link } from 'react-router-dom'

interface PlaceholderPageProps {
  title: string
  description: string
}

export default function PlaceholderPage({
  title,
  description,
}: PlaceholderPageProps) {
  return (
    <motion.section
      className="placeholder-page"
      initial={{ opacity: 0, y: 16 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.35 }}
    >
      <Link to="/" className="back-link">
        <ArrowLeft size={16} /> Back to overview
      </Link>

      <div className="placeholder-content">
        <div className="placeholder-icon">
          <Network size={30} strokeWidth={1.5} />
        </div>

        <span className="section-eyebrow">NEXUSRAG WORKSPACE</span>

        <h1>{title}</h1>
        <p>{description}</p>

        <div className="implementation-status">
          <Construction size={16} />
          <span>Implementation in progress</span>
        </div>

        <p className="placeholder-note">
          This workspace will be connected to the NexusRAG backend as its
          implementation milestone is completed.
        </p>
      </div>
    </motion.section>
  )
}
