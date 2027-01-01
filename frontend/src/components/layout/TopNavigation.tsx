import { NavLink } from 'react-router-dom'
import {
  Activity,
  ArrowUpRight,
  BookOpen,
  Boxes,
  ChartNoAxesCombined,
  Command,
  FileText,
  MessageSquare,
  Settings,
} from 'lucide-react'

const navigation = [
  { label: 'Overview', path: '/', icon: Activity },
  { label: 'Documents', path: '/documents', icon: FileText },
  { label: 'Knowledge Universe', path: '/universe', icon: Boxes },
  { label: 'AI Workspace', path: '/chat', icon: MessageSquare },
  { label: 'Retrieval', path: '/retrieval', icon: BookOpen },
  { label: 'Analytics', path: '/analytics', icon: ChartNoAxesCombined },
]

export default function TopNavigation() {
  return (
    <header className="top-navigation">
      <NavLink to="/" className="brand">
        <span className="brand-icon">
          <Command size={21} strokeWidth={2} />
        </span>
        <span className="brand-name">NexusRAG</span>
      </NavLink>

      <nav className="navigation-links" aria-label="Main navigation">
        {navigation.map(({ label, path, icon: Icon }) => (
          <NavLink
            key={path}
            to={path}
            end={path === '/'}
            className={({ isActive }) =>
              `navigation-link${isActive ? ' active' : ''}`
            }
          >
            <Icon size={16} />
            <span>{label}</span>
          </NavLink>
        ))}
      </nav>

      <div className="navigation-actions">
        <NavLink
          to="/settings"
          className={({ isActive }) =>
            `settings-link${isActive ? ' active' : ''}`
          }
          aria-label="Settings"
        >
          <Settings size={18} />
        </NavLink>

        <a
          className="github-link"
          href="https://github.com/gagankaushik07/NexusRAG"
          target="_blank"
          rel="noreferrer"
        >
          GitHub <ArrowUpRight size={15} />
        </a>
      </div>
    </header>
  )
}
