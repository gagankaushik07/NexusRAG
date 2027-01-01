"""Research-paper benchmark dataset for NexusRAG retrieval evaluation.

Grounded in:
Retrieval-Augmented Generation for Large Language Models: A Survey
arXiv:2312.10997

Relevance grades:
3 = Directly answers the query
2 = Strong supporting information
1 = Partially relevant information
0 = Not relevant
"""

from app.services.evaluation.dataset import EvaluationQuery

RESEARCH_DOCUMENT_ID = "4181f58f-6ba0-428b-8f9f-cf244b6e9e6c"


def get_research_rag_benchmark() -> tuple[EvaluationQuery, ...]:
    """Return five human-labelled queries for the RAG research paper."""

    return (
        EvaluationQuery(
            query_id="Q001",
            query="What is retrieval augmented generation and how does its architecture work?",
            relevance={
                "f6dec6f4-2cff-5855-9896-b5b9f9e97ede": 2,
                "c48c9650-a933-5d8c-a74f-99add5caa3f5": 3,
                "be4ea971-64d7-5bce-a377-be7545483a57": 2,
                "eda1093e-76c3-5f58-af7a-5129e703d6e1": 3,
            },
        ),
        EvaluationQuery(
            query_id="Q002",
            query="What are the different paradigms and types of retrieval augmented generation?",
            relevance={
                "9413b74e-0e3d-508f-bebb-307199791045": 3,
                "be4ea971-64d7-5bce-a377-be7545483a57": 2,
                "f4857dd2-fbbc-5acb-88dd-c1549df0ac03": 2,
            },
        ),
        EvaluationQuery(
            query_id="Q003",
            query="How do iterative, recursive, and adaptive retrieval augmentation work?",
            relevance={
                "d59a7f13-296a-5460-8a6b-a11761006e5c": 3,
                "28e69e7b-d1fd-5bec-b630-2a56e5a1b2fe": 3,
                "4455a681-be02-5b3a-89a3-c7600d932f81": 2,
            },
        ),
        EvaluationQuery(
            query_id="Q004",
            query="What are the main challenges and limitations of retrieval augmented generation?",
            relevance={
                "42cefa04-6844-51db-a446-958f9dba565c": 3,
                "f0d1da73-da7f-5abf-a71d-6115a8e17d7f": 2,
                "e9ee66b3-7cba-5ec7-9cda-55edcb4d4c56": 2,
            },
        ),
        EvaluationQuery(
            query_id="Q005",
            query="How are retrieval augmented generation systems evaluated?",
            relevance={
                "df2c4095-0f5f-510a-8e18-058275c70614": 3,
                "367645a9-e810-5db7-b954-793ee0e28a83": 3,
            },
        ),
    )
