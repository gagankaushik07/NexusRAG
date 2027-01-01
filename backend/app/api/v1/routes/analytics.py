"""Workspace analytics API."""

import json
import logging
from collections import Counter
from datetime import date
from fastapi import APIRouter

from app.core.config import settings
from app.schemas.analytics import AnalyticsResponse, DailyActivity

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/analytics", tags=["Analytics"])


@router.get("/", response_model=AnalyticsResponse)
def get_analytics() -> AnalyticsResponse:
    processed_dir = settings.processed_dir
    documents = []

    for path in processed_dir.glob("*.json"):
        if path.name == "knowledge_graph.json":
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and data.get("document_id"):
                documents.append(data)
        except (OSError, json.JSONDecodeError):
            logger.warning("Skipping unreadable metadata file: %s", path.name)

    file_types = Counter(
        str(item.get("file_type", "unknown")).lower()
        for item in documents
    )
    statuses = Counter(
        str(item.get("status", "unknown")).lower()
        for item in documents
    )

    graph = {}
    graph_path = processed_dir / "knowledge_graph.json"
    if graph_path.is_file():
        try:
            graph = json.loads(graph_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            logger.warning("Knowledge graph file could not be read.")

    entities = graph.get("entities", {})
    relationships = graph.get("relationships", {})
    processed_chunks = graph.get("processed_chunks", {})

    events = []
    event_path = processed_dir / "query_events.jsonl"
    if event_path.is_file():
        try:
            with event_path.open(encoding="utf-8") as stream:
                for line in stream:
                    try:
                        event = json.loads(line)
                        if isinstance(event, dict):
                            events.append(event)
                    except json.JSONDecodeError:
                        continue
        except OSError:
            logger.warning("Query event log could not be read.")

    latency_values = [
        float(event["generation_latency_ms"])
        for event in events
        if isinstance(event.get("generation_latency_ms"), (int, float))
        and event["generation_latency_ms"] >= 0
    ]
    strategies = Counter(
        str(event.get("retrieval_strategy", "unknown"))
        for event in events
    )

    daily = Counter()
    for event in events:
        timestamp = event.get("timestamp", "")
        if isinstance(timestamp, str) and len(timestamp) >= 10:
            daily[timestamp[:10]] += 1

    daily_activity = [
        DailyActivity(date=day, queries=daily[day])
        for day in sorted(daily)[-30:]
    ]

    return AnalyticsResponse(
        document_count=len(documents),
        total_chunks=sum(int(item.get("chunk_count", 0) or 0) for item in documents),
        total_size_bytes=sum(int(item.get("file_size_bytes", 0) or 0) for item in documents),
        total_characters=sum(int(item.get("total_characters", 0) or 0) for item in documents),
        total_sections=sum(int(item.get("section_count", 0) or 0) for item in documents),
        file_type_distribution=dict(file_types),
        status_distribution=dict(statuses),
        graph_entity_count=len(entities) if isinstance(entities, dict) else 0,
        graph_relationship_count=len(relationships) if isinstance(relationships, dict) else 0,
        graph_documents_processed=len({
            str(item.get("document_id"))
            for item in processed_chunks.values()
            if isinstance(item, dict) and item.get("document_id")
        }) if isinstance(processed_chunks, dict) else 0,
        graph_chunks_processed=len(processed_chunks) if isinstance(processed_chunks, dict) else 0,
        query_count=len(events),
        average_latency_ms=round(sum(latency_values) / len(latency_values), 2) if latency_values else 0,
        retrieval_strategy_distribution=dict(strategies),
        daily_activity=daily_activity,
    )
