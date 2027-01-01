import { lazy, Suspense } from 'react'
import { AnimatePresence, motion } from 'framer-motion'
import { Route, Routes, useLocation } from 'react-router-dom'
import TopNavigation from './components/layout/TopNavigation'
import Dashboard from './pages/Dashboard'
import DocumentLibrary from './pages/DocumentLibrary'
import AIWorkspace from './pages/AIWorkspace'
import RetrievalExplorer from './pages/RetrievalExplorer'
const KnowledgeUniverse = lazy(() => import('./pages/KnowledgeUniverse'))
const Analytics = lazy(() => import('./pages/Analytics'))
import PlaceholderPage from './pages/PlaceholderPage'
import SettingsPage from './pages/SettingsPage'
import './App.css'

const pages = [
  {
    path: '/documents',
    title: 'Document Library',
    description:
      'Upload, organize and manage the documents that power your knowledge workspace.',
  },
  {
    path: '/universe',
    title: 'Knowledge Universe',
    description:
      'Explore connected concepts, entities and relationships across your documents.',
  },
  {
    path: '/chat',
    title: 'AI Workspace',
    description:
      'Ask questions and discover grounded answers from your own knowledge base.',
  },
  {
    path: '/retrieval',
    title: 'Retrieval Explorer',
    description:
      'Inspect relevant chunks, retrieval scores, reranking and supporting evidence.',
  },
  {
    path: '/analytics',
    title: 'Evaluation & Analytics',
    description:
      'Understand retrieval performance and evaluate the quality of your RAG pipeline.',
  },
  {
    path: '/settings',
    title: 'Settings',
    description:
      'Configure your NexusRAG workspace and application preferences.',
  },
  {
    path: '/about',
    title: 'About NexusRAG',
    description:
      'An enterprise knowledge intelligence platform created and developed by Gagan S.',
  },
]

function App() {
  const location = useLocation()

  return (
    <div className="app-shell">
      <TopNavigation />

      <AnimatePresence mode="wait">
        <motion.main
          key={location.pathname}
          className="page-content"
          initial={{ opacity: 0, y: 12 }}
          animate={{ opacity: 1, y: 0 }}
          exit={{ opacity: 0, y: -8 }}
          transition={{ duration: 0.22, ease: 'easeOut' }}
        >
          <Routes location={location}>
            <Route path="/" element={<Dashboard />} />

            {pages.map((page) => (
              <Route
                key={page.path}
                path={page.path}
                element={
                  page.path === '/documents' ? (
                    <DocumentLibrary />
                  ) : page.path === '/chat' ? (
                    <AIWorkspace />
                  ) : page.path === '/retrieval' ? (
                    <RetrievalExplorer />
                  ) : page.path === '/analytics' ? (
                    <Suspense fallback={<div className="page-loading">Loading Analytics...</div>}>
                      <Analytics />
                    </Suspense>
                  ) : page.path === '/universe' ? (
                    <Suspense fallback={<div className="page-loading">Loading Knowledge Universe...</div>}>
                      <KnowledgeUniverse />
                    </Suspense>
                  ) : page.path === '/settings' ? (
                    <SettingsPage />
                  ) : (
                    <PlaceholderPage
                      title={page.title}
                      description={page.description}
                    />
                  )
                }
              />
            ))}

            <Route
              path="*"
              element={
                <PlaceholderPage
                  title="Page not found"
                  description="The page you are looking for does not exist."
                />
              }
            />
          </Routes>
        </motion.main>
      </AnimatePresence>
    </div>
  )
}

export default App
