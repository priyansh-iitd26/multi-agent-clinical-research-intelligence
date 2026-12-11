# this file takes every TextChunk produced by chunker.py and
# converts it into a vector embedding
# that mathematically capture the meaning of that chunk
#
# when our Missing Results agent asks "find studies where sponsor
# never posted results", we convert that query into a vector
# then pgvector finds the chunks whose numbers are closest
# to the query's numbers -> semantic search
#
# batching -> why we don't embed one chunk at a time:
# local embedding is fast, but batching still helps with efficiency
#
# Local embedding runs on your CPU using sentence-transformers,
# meaning it's 100% free and works offline.

import asyncio
from dataclasses import dataclass
from sentence_transformers import SentenceTransformer
from processing.chunker import TextChunk
from config.settings import settings
from config.logging_config import setup_logging

logger = setup_logging(__name__)

# configuration
BATCH_SIZE = 50
RETRY_ATTEMPTS = 3
RETRY_SLEEP_SECONDS = 2

@dataclass
class EmbeddedChunk:
    """
    a TextChunk that has been enriched with its vector embedding
    """
    chunk_id : str
    unique_id : str
    chunk_text : str
    chunk_index : int
    source : str
    word_count : int
    embedding: list[float]

class Embedder:
    """
    converts TextChunks into EmbeddedChunks using a local SentenceTransformer model.
    This removes the dependency on external APIs and is completely free.
    """
    def __init__(self):
        # Load the model locally.
        # 'all-MiniLM-L6-v2' is a fast, lightweight model that produces 384-dim vectors.
        # It will be downloaded once and cached on your machine.
        try:
            self._model = SentenceTransformer(settings.embedding_model)
            logger.info(
                f"Local Embedder initialized! | model=all-MiniLM-L6-v2 | dims=384"
            )
        except Exception as e:
            logger.error(f"Failed to load local embedding model: {e}")
            raise

    async def embed_chunks(self, chunks: list[TextChunk]) -> list[EmbeddedChunk]:
        if not chunks:
            logger.warning("embed_chunks called with empty list -> nothing to do")
            return []

        logger.info(
            f"Starting local embedding | "
            f"total_chunks={len(chunks)} | "
            f"batch_size={BATCH_SIZE}"
        )

        all_embedded: list[EmbeddedChunk] = []
        batches = self._create_batches(chunks)

        for batch_num, batch in enumerate(batches):
            logger.info(
                f"Embedding batch {batch_num + 1} / {len(batches)} | "
                f"chunks_in_batch = {len(batch)}"
            )

            # Local embedding is synchronous, so we run it in a thread to keep the app responsive
            embedded_batch = await asyncio.to_thread(self._embed_batch, batch)
            all_embedded.extend(embedded_batch)

            if batch_num < len(batches) - 1:
                await asyncio.sleep(0.1)

        logger.info(
            f"Embedding completed! | "
            f"total_embedded = {len(all_embedded)} | "
            f"total_input = {len(chunks)} | "
            f"skipped = {len(chunks) - len(all_embedded)}"
        )

        return all_embedded

    def _create_batches(self, chunks: list[TextChunk]) -> list[list[TextChunk]]:
        return [
            chunks[i : i + BATCH_SIZE]
            for i in range(0, len(chunks), BATCH_SIZE)
        ]

    def _embed_batch(self, batch: list[TextChunk]) -> list[EmbeddedChunk]:
        """
        Performs the actual embedding using the local SentenceTransformer model.
        """
        try:
            texts = [chunk.chunk_text for chunk in batch]
            # .encode() generates the embeddings for the list of texts
            embeddings = self._model.encode(texts)

            embedded_chunks: list[EmbeddedChunk] = []
            for i, chunk in enumerate(batch):
                # Convert numpy array to a python list for pgvector compatibility
                embedding_vector = embeddings[i].tolist()

                embedded_chunk = EmbeddedChunk(
                    chunk_id = chunk.chunk_id,
                    unique_id = chunk.unique_id,
                    chunk_text = chunk.chunk_text,
                    chunk_index = chunk.chunk_index,
                    source = chunk.source,
                    word_count = chunk.word_count,
                    embedding = embedding_vector,
                )
                embedded_chunks.append(embedded_chunk)

            logger.info(
                f"Batch embedded successfully! | "
                f"chunks = {len(embedded_chunks)} | "
                f"embedding_dims = {len(embedded_chunks[0].embedding) if embedded_chunks else 0}"
            )
            return embedded_chunks

        except Exception as e:
            logger.error(f"Local embedding failed: {e}")
            return []

    def embed_query(self, text: str) -> list[float]:
        """
        generate an embedding for search query using same local
        SentenceTransformer model as used for chunks embeddings
        """

        if not text or not text.strip():
            raise ValueError("Query text cannot be empty!")

        try:
            embedding = self._model.encode(
                text,
                convert_to_numpy=True,
                normalize_embeddings=False
            )

            return embedding.tolist()

        except Exception:
            logger.exception("Query embedding generation failed!")
            raise


from functools import lru_cache

@lru_cache(maxsize=1)
def get_embedder() -> Embedder:
    """
    caches the instance Embedder(), so subsequent calls use the same instance
    """
    return Embedder()