import './KnowledgeUniverse.css'
import { Suspense, useCallback, useEffect, useMemo, useState } from 'react'
import { Canvas } from '@react-three/fiber'
import { Html, Line, OrbitControls } from '@react-three/drei'
import {
  Activity,
  AlertCircle,
  ArrowUpRight,
  Box,
  ChevronRight,
  CircleDot,
  Database,
  FileText,
  Filter,
  Focus,
  Network,
  RefreshCw,
  Search,
  Sparkles,
  X,
} from 'lucide-react'
import {
  getKnowledgeGraph,
  type GraphEntity,
  type GraphRelationship,
  type KnowledgeGraphResponse,
} from '../services/knowledgeGraph'

type PositionedEntity = GraphEntity & {
  position: [number, number, number]
  degree: number
}

const PALETTE = [
  '#77766d',
  '#a18b72',
  '#697c79',
  '#8b7894',
  '#9a806b',
  '#71849a',
]

function colorForType(type: string) {
  const value = type.toLowerCase()
  if (value.includes('person') || value.includes('author')) return PALETTE[1]
  if (value.includes('organization') || value.includes('institution')) return PALETTE[2]
  if (value.includes('technology') || value.includes('tool')) return PALETTE[3]
  if (value.includes('topic') || value.includes('concept')) return PALETTE[4]
  return PALETTE[0]
}

function sphericalPosition(index: number, total: number): [number, number, number] {
  const goldenAngle = Math.PI * (3 - Math.sqrt(5))
  const y = 1 - (index / Math.max(total - 1, 1)) * 2
  const radius = Math.sqrt(Math.max(0, 1 - y * y))
  const theta = goldenAngle * index

  return [
    Math.cos(theta) * radius * 5.2,
    y * 4.4,
    Math.sin(theta) * radius * 5.2,
  ]
}

function GraphNode({
  entity,
  selected,
  onSelect,
}: {
  entity: PositionedEntity
  selected: boolean
  onSelect: (id: string) => void
}) {
  const color = colorForType(entity.type)
  const radius = Math.min(0.24 + entity.degree * 0.025, 0.43)

  return (
    <group position={entity.position}>
      <mesh
        onClick={(event) => {
          event.stopPropagation()
          onSelect(entity.id)
        }}
      >
        <sphereGeometry args={[radius + (selected ? 0.12 : 0), 24, 24]} />
        <meshStandardMaterial
          color={selected ? '#292925' : color}
          emissive={selected ? color : '#000000'}
          emissiveIntensity={selected ? 0.35 : 0}
          roughness={0.32}
          metalness={0.12}
        />
      </mesh>

      {selected && (
        <mesh>
          <sphereGeometry args={[radius + 0.2, 24, 24]} />
          <meshBasicMaterial color={color} transparent opacity={0.16} />
        </mesh>
      )}

      <Html distanceFactor={12} position={[0, radius + 0.2, 0]} center>
        <button
          className={`universe-node-label ${selected ? 'selected' : ''}`}
          onClick={(event) => {
            event.stopPropagation()
            onSelect(entity.id)
          }}
          title={entity.name}
        >
          {entity.name.length > 25 ? `${entity.name.slice(0, 23)}…` : entity.name}
        </button>
      </Html>
    </group>
  )
}

function GraphScene({
  entities,
  relationships,
  selectedId,
  onSelect,
}: {
  entities: PositionedEntity[]
  relationships: GraphRelationship[]
  selectedId: string | null
  onSelect: (id: string) => void
}) {
  const positions = useMemo(
    () => new Map(entities.map((entity) => [entity.id, entity.position])),
    [entities],
  )

  return (
    <>
      <ambientLight intensity={1.35} />
      <pointLight position={[8, 8, 8]} intensity={1.4} />
      <pointLight position={[-8, -5, -8]} intensity={0.7} />

      {relationships.map((relationship) => {
        const start = positions.get(relationship.source)
        const end = positions.get(relationship.target)
        if (!start || !end) return null

        return (
          <Line
            key={relationship.id}
            points={[start, end]}
            color="#aaa99e"
            transparent
            opacity={selectedId &&
              relationship.source !== selectedId &&
              relationship.target !== selectedId ? 0.16 : 0.55}
            lineWidth={
              relationship.source === selectedId ||
              relationship.target === selectedId ? 1.8 : 0.8
            }
          />
        )
      })}

      {entities.map((entity) => (
        <GraphNode
          key={entity.id}
          entity={entity}
          selected={selectedId === entity.id}
          onSelect={onSelect}
        />
      ))}

      <OrbitControls
        enableDamping
        dampingFactor={0.075}
        rotateSpeed={0.55}
        minDistance={5}
        maxDistance={24}
      />
    </>
  )
}

function EvidenceCard({ evidence }: { evidence: GraphRelationship['evidence'][number] }) {
  return (
    <div className="universe-evidence">
      <div className="universe-evidence-heading">
        <FileText size={14} />
        <span>{evidence.filename || 'Source document'}</span>
      </div>
      {evidence.page_number != null && (
        <span className="universe-evidence-meta">Page {evidence.page_number}</span>
      )}
      {evidence.text && <p>{evidence.text}</p>}
      {evidence.chunk_id && (
        <span className="universe-evidence-meta">
          Chunk {evidence.chunk_id}
        </span>
      )}
    </div>
  )
}

export default function KnowledgeUniverse() {
  const [graph, setGraph] = useState<KnowledgeGraphResponse | null>(null)
  const [loading, setLoading] = useState(true)
  const [refreshing, setRefreshing] = useState(false)
  const [error, setError] = useState('')
  const [search, setSearch] = useState('')
  const [typeFilter, setTypeFilter] = useState('all')
  const [selectedId, setSelectedId] = useState<string | null>(null)

  const loadGraph = useCallback(async (manual = false) => {
    if (manual) setRefreshing(true)
    else setLoading(true)

    setError('')

    try {
      const result = await getKnowledgeGraph()
      setGraph(result)
      setSelectedId((current) =>
        current && result.entities.some((entity) => entity.id === current)
          ? current
          : null,
      )
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : 'Unable to load the knowledge graph.',
      )
    } finally {
      setLoading(false)
      setRefreshing(false)
    }
  }, [])

  useEffect(() => {
    void loadGraph()
  }, [loadGraph])

  const types = useMemo(
    () => [...new Set((graph?.entities || []).map((entity) => entity.type))].sort(),
    [graph],
  )

  const positionedEntities = useMemo<PositionedEntity[]>(() => {
    if (!graph) return []

    const degrees = new Map<string, number>()
    for (const relationship of graph.relationships) {
      degrees.set(relationship.source, (degrees.get(relationship.source) || 0) + 1)
      degrees.set(relationship.target, (degrees.get(relationship.target) || 0) + 1)
    }

    const filtered = graph.entities.filter((entity) => {
      const matchesSearch =
        !search ||
        entity.name.toLowerCase().includes(search.toLowerCase()) ||
        entity.description.toLowerCase().includes(search.toLowerCase())

      return matchesSearch && (typeFilter === 'all' || entity.type === typeFilter)
    })

    return filtered.map((entity, index) => ({
      ...entity,
      position: sphericalPosition(index, filtered.length),
      degree: degrees.get(entity.id) || 0,
    }))
  }, [graph, search, typeFilter])

  const visibleIds = useMemo(
    () => new Set(positionedEntities.map((entity) => entity.id)),
    [positionedEntities],
  )

  const visibleRelationships = useMemo(
    () =>
      (graph?.relationships || []).filter(
        (relationship) =>
          visibleIds.has(relationship.source) &&
          visibleIds.has(relationship.target),
      ),
    [graph, visibleIds],
  )

  const selectedEntity = graph?.entities.find((entity) => entity.id === selectedId)

  const selectedRelationships = useMemo(
    () =>
      (graph?.relationships || []).filter(
        (relationship) =>
          relationship.source === selectedId ||
          relationship.target === selectedId,
      ),
    [graph, selectedId],
  )

  const relatedEntity = (id: string) =>
    graph?.entities.find((entity) => entity.id === id)

  const clearFilters = () => {
    setSearch('')
    setTypeFilter('all')
  }

  return (
    <div className="universe-page">
      <header className="universe-header">
        <div>
          <div className="universe-eyebrow">
            <Sparkles size={13} />
            KNOWLEDGE INTELLIGENCE
          </div>
          <h1>Knowledge Universe</h1>
          <p>
            Explore the entities, concepts and relationships discovered across
            your document collection.
          </p>
        </div>

        <button
          className="universe-refresh"
          onClick={() => void loadGraph(true)}
          disabled={loading || refreshing}
        >
          <RefreshCw size={15} className={refreshing ? 'universe-spin' : ''} />
          {refreshing ? 'Refreshing' : 'Refresh graph'}
        </button>
      </header>

      <section className="universe-stats">
        <div className="universe-stat">
          <span><CircleDot size={15} /> ENTITIES</span>
          <strong>{graph?.entities.length ?? '—'}</strong>
        </div>
        <div className="universe-stat">
          <span><Network size={15} /> RELATIONSHIPS</span>
          <strong>{graph?.relationships.length ?? '—'}</strong>
        </div>
        <div className="universe-stat">
          <span><Database size={15} /> DOCUMENTS PROCESSED</span>
          <strong>{graph?.documents_processed ?? '—'}</strong>
        </div>
        <div className="universe-stat">
          <span><Activity size={15} /> CHUNKS PROCESSED</span>
          <strong>{graph?.chunks_processed ?? '—'}</strong>
        </div>
      </section>

      {error ? (
        <div className="universe-message universe-error">
          <AlertCircle size={19} />
          <div>
            <strong>Knowledge graph unavailable</strong>
            <p>{error}</p>
            <button onClick={() => void loadGraph()}>Try again</button>
          </div>
        </div>
      ) : loading ? (
        <div className="universe-message">
          <RefreshCw size={19} className="universe-spin" />
          Loading your knowledge graph…
        </div>
      ) : !graph || graph.entities.length === 0 ? (
        <div className="universe-message">
          <Network size={24} />
          <div>
            <strong>Your knowledge universe is waiting.</strong>
            <p>Upload documents and run graph extraction to discover entities and relationships.</p>
          </div>
        </div>
      ) : (
        <>
          <section className="universe-workspace">
            <div className="universe-explorer">
              <div className="universe-toolbar">
                <div className="universe-search">
                  <Search size={16} />
                  <input
                    value={search}
                    onChange={(event) => setSearch(event.target.value)}
                    placeholder="Search entities and concepts..."
                    aria-label="Search graph entities"
                  />
                  {search && (
                    <button onClick={() => setSearch('')} aria-label="Clear search">
                      <X size={14} />
                    </button>
                  )}
                </div>

                <label className="universe-filter">
                  <Filter size={15} />
                  <select
                    value={typeFilter}
                    onChange={(event) => setTypeFilter(event.target.value)}
                    aria-label="Filter entity type"
                  >
                    <option value="all">All entity types</option>
                    {types.map((type) => (
                      <option key={type} value={type}>{type}</option>
                    ))}
                  </select>
                </label>

                <span className="universe-visible-count">
                  {positionedEntities.length} / {graph.entities.length} nodes
                </span>
              </div>

              <div className="universe-canvas">
                {positionedEntities.length === 0 ? (
                  <div className="universe-canvas-empty">
                    <Search size={24} />
                    <strong>No matching entities</strong>
                    <button onClick={clearFilters}>Clear filters</button>
                  </div>
                ) : (
                  <Canvas
                    camera={{ position: [0, 0, 13], fov: 48 }}
                    dpr={[1, 1.5]}
                    gl={{ antialias: true, alpha: true }}
                  >
                    <Suspense fallback={null}>
                      <GraphScene
                        entities={positionedEntities}
                        relationships={visibleRelationships}
                        selectedId={selectedId}
                        onSelect={setSelectedId}
                      />
                    </Suspense>
                  </Canvas>
                )}

                <div className="universe-canvas-hint">
                  <Focus size={13} />
                  Drag to rotate · Scroll to zoom · Select a node to inspect
                </div>
              </div>

              <div className="universe-legend">
                <span><i style={{ background: PALETTE[1] }} /> People / authors</span>
                <span><i style={{ background: PALETTE[2] }} /> Organizations</span>
                <span><i style={{ background: PALETTE[3] }} /> Technologies</span>
                <span><i style={{ background: PALETTE[4] }} /> Concepts / topics</span>
              </div>
            </div>

            <aside className="universe-inspector">
              {selectedEntity ? (
                <>
                  <div className="universe-inspector-top">
                    <div>
                      <span className="universe-inspector-eyebrow">ENTITY DETAILS</span>
                      <h2>{selectedEntity.name}</h2>
                    </div>
                    <button
                      className="universe-close"
                      onClick={() => setSelectedId(null)}
                      aria-label="Close entity details"
                    >
                      <X size={17} />
                    </button>
                  </div>

                  <span className="universe-type-pill">
                    {selectedEntity.type}
                  </span>

                  {selectedEntity.description && (
                    <p className="universe-description">
                      {selectedEntity.description}
                    </p>
                  )}

                  <div className="universe-inspector-section">
                    <h3>Connected relationships</h3>
                    {selectedRelationships.length ? (
                      selectedRelationships.map((relationship) => {
                        const outgoing = relationship.source === selectedEntity.id
                        const other = relatedEntity(
                          outgoing ? relationship.target : relationship.source,
                        )

                        return (
                          <button
                            className="universe-relationship"
                            key={relationship.id}
                            onClick={() => other && setSelectedId(other.id)}
                          >
                            <span className="universe-relation-name">
                              {outgoing ? 'OUTGOING' : 'INCOMING'} · {relationship.relation}
                            </span>
                            <strong>{other?.name || 'Unknown entity'}</strong>
                            <ChevronRight size={15} />
                          </button>
                        )
                      })
                    ) : (
                      <p className="universe-muted">No connected relationships.</p>
                    )}
                  </div>

                  <div className="universe-inspector-section">
                    <h3>Source mentions</h3>
                    {selectedEntity.mentions.length ? (
                      selectedEntity.mentions.slice(0, 8).map((mention, index) => (
                        <div className="universe-mention" key={`${mention.chunk_id || index}-${index}`}>
                          <FileText size={14} />
                          <div>
                            <strong>{mention.filename || 'Source document'}</strong>
                            <span>
                              {mention.page_number != null
                                ? `Page ${mention.page_number}`
                                : 'Document mention'}
                              {mention.chunk_id ? ` · ${mention.chunk_id}` : ''}
                            </span>
                          </div>
                          <ArrowUpRight size={13} />
                        </div>
                      ))
                    ) : (
                      <p className="universe-muted">No source mentions available.</p>
                    )}
                  </div>

                  <div className="universe-inspector-section">
                    <h3>Relationship evidence</h3>
                    {selectedRelationships.flatMap((relationship) =>
                      relationship.evidence.map((evidence, index) => (
                        <EvidenceCard
                          key={`${relationship.id}-${index}`}
                          evidence={evidence}
                        />
                      )),
                    ).slice(0, 8)}
                    {selectedRelationships.every((relationship) => !relationship.evidence.length) && (
                      <p className="universe-muted">No evidence records available.</p>
                    )}
                  </div>
                </>
              ) : (
                <div className="universe-inspector-empty">
                  <div className="universe-inspector-icon"><Box size={22} /></div>
                  <h3>Explore an entity</h3>
                  <p>Select any node in the 3D graph to inspect its details, connected relationships and supporting document evidence.</p>
                  <div className="universe-inspector-tip">
                    <Network size={15} />
                    {graph.entities.length} entities available to explore
                  </div>
                </div>
              )}
            </aside>
          </section>

          <footer className="universe-footer">
            <span>Graph data supplied by your NexusRAG knowledge extraction pipeline.</span>
            <span>Created and developed by Gagan S.</span>
          </footer>
        </>
      )}
    </div>
  )
}
