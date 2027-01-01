import resource
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.ingestion.chunking.pipeline import process_document_chunks
from app.services.ingestion.parser import parse_document

PDF_PATH = Path("../data/test_documents/rag_survey_2312.10997.pdf")
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def main():
    print("=" * 60)
    print("NexusRAG - REAL DOCUMENT EMBEDDING BENCHMARK")
    print("=" * 60)

    if not PDF_PATH.exists():
        raise FileNotFoundError(PDF_PATH.resolve())

    torch.set_num_threads(4)

    print("\n[1/4] Parsing research paper...")
    sections = parse_document(PDF_PATH)
    print("Sections:", len(sections))

    print("\n[2/4] Generating chunks...")
    document_id = "nexusrag-real-embedding-benchmark"
    chunks, quality_report = process_document_chunks(
        document_id=document_id,
        sections=sections,
    )

    if not chunks:
        raise RuntimeError("No chunks generated.")

    print("Chunks:", len(chunks))
    print("Quality issues:", quality_report.issues)

    print("\n[3/4] Loading model on CPU...")
    model = SentenceTransformer(MODEL_NAME, device="cpu")
    model.max_seq_length = 256

    print("Model:", MODEL_NAME)
    print("Device:", model.device)

    print("\n[4/4] Generating embeddings...")
    start = time.perf_counter()

    vectors = model.encode(
        [chunk.text for chunk in chunks],
        batch_size=32,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=True,
    )

    elapsed = time.perf_counter() - start
    vectors = np.asarray(vectors)

    dimensions = model.get_embedding_dimension()
    norms = np.linalg.norm(vectors, axis=1)

    assert vectors.shape == (len(chunks), dimensions)
    assert np.isfinite(vectors).all()
    assert np.allclose(norms, 1.0, atol=1e-5)
    assert len({chunk.chunk_id for chunk in chunks}) == len(chunks)

    print("\n" + "=" * 60)
    print("BENCHMARK RESULTS")
    print("=" * 60)
    print("Document:", PDF_PATH.name)
    print("Total chunks:", len(chunks))
    print("Embedding shape:", vectors.shape)
    print("Dimensions:", dimensions)
    print("All values finite:", bool(np.isfinite(vectors).all()))
    print("Average vector norm:", round(float(norms.mean()), 6))
    print("Elapsed seconds:", round(elapsed, 2))
    print("Chunks per second:", round(len(chunks) / elapsed, 2))
    print("Peak RSS memory (MB):", round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 2))
    print("Device:", model.device)
    print("\nRESULT: PASS")


if __name__ == "__main__":
    main()
