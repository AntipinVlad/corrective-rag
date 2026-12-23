from pathlib import Path

import pytest
from langchain_chroma import Chroma
from langchain_classic.indexes import SQLRecordManager
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding, Embeddings

from indexer import open_record_manager, open_store, sync_index

COLLECTION_NAME = "test_docs"
MODEL = "test-model"
SOURCE = "https://docs.langchain.com/oss/python/langgraph/persistence"
CHUNK_METADATA = {"title": "Persistence", "source": SOURCE, "h2": "Quickstart"}


class CountingEmbedding(DeterministicFakeEmbedding):
    embedded_texts: int = 0

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.embedded_texts += len(texts)
        return super().embed_documents(texts)


@pytest.fixture
def embeddings() -> CountingEmbedding:
    return CountingEmbedding(size=8)


@pytest.fixture
def persist_dir(tmp_path: Path) -> Path:
    return tmp_path / "chroma_db"


@pytest.fixture
def db_path(tmp_path: Path) -> Path:
    return tmp_path / "record_manager.sqlite"


@pytest.fixture
def store(persist_dir, embeddings) -> Chroma:
    return open_store(persist_dir, COLLECTION_NAME, embeddings)


@pytest.fixture
def record_manager(db_path) -> SQLRecordManager:
    return open_record_manager(db_path, COLLECTION_NAME)


def make_chunk(text: str, source: str = SOURCE) -> Document:
    return Document(page_content=text, metadata={**CHUNK_METADATA, "source": source})


def stored_texts(store: Chroma) -> list[str]:
    return sorted(store.get()["documents"])


def test_sync_adds_all_chunks(store, record_manager):
    result = sync_index([make_chunk("first"), make_chunk("second")], store, record_manager, MODEL)

    assert result["num_added"] == 2
    assert stored_texts(store) == ["first", "second"]


def test_sync_adds_all_chunks_when_batch_is_smaller_than_input(store, record_manager):
    chunks = [make_chunk(f"chunk {number}") for number in range(5)]

    sync_index(chunks, store, record_manager, MODEL, batch_size=2)

    assert len(stored_texts(store)) == 5


def test_sync_prints_progress_for_each_batch(store, record_manager, capsys):
    chunks = [make_chunk(f"chunk {number}") for number in range(5)]

    sync_index(chunks, store, record_manager, MODEL, batch_size=2)

    assert capsys.readouterr().out.splitlines() == ["2/5", "4/5", "5/5"]


def test_stored_chunk_keeps_metadata_and_embedding_model(store, record_manager):
    sync_index([make_chunk("first")], store, record_manager, MODEL)

    assert store.get()["metadatas"] == [{**CHUNK_METADATA, "embedding_model": MODEL}]


def test_sync_does_not_modify_input_chunks(store, record_manager):
    chunk = make_chunk("first")

    sync_index([chunk], store, record_manager, MODEL)

    assert chunk.metadata == CHUNK_METADATA


def test_second_sync_with_same_chunks_embeds_nothing(store, record_manager, embeddings):
    chunks = [make_chunk("first"), make_chunk("second")]
    sync_index(chunks, store, record_manager, MODEL)
    embeddings.embedded_texts = 0

    result = sync_index(chunks, store, record_manager, MODEL)

    assert result["num_skipped"] == 2
    assert embeddings.embedded_texts == 0
    assert stored_texts(store) == ["first", "second"]


def test_sync_replaces_changed_chunk_and_embeds_only_it(store, record_manager, embeddings):
    sync_index([make_chunk("first"), make_chunk("second")], store, record_manager, MODEL)
    embeddings.embedded_texts = 0

    result = sync_index([make_chunk("first"), make_chunk("second, updated")], store, record_manager, MODEL)

    assert (result["num_added"], result["num_deleted"]) == (1, 1)
    assert embeddings.embedded_texts == 1
    assert stored_texts(store) == ["first", "second, updated"]


def test_sync_deletes_chunks_missing_from_input(store, record_manager):
    sync_index([make_chunk("first"), make_chunk("second")], store, record_manager, MODEL)

    result = sync_index([make_chunk("first")], store, record_manager, MODEL)

    assert result["num_deleted"] == 1
    assert stored_texts(store) == ["first"]


def test_sync_with_no_chunks_raises_and_keeps_index(store, record_manager):
    sync_index([make_chunk("first")], store, record_manager, MODEL)

    with pytest.raises(ValueError, match="No chunks"):
        sync_index([], store, record_manager, MODEL)

    assert stored_texts(store) == ["first"]


def test_same_text_from_different_pages_is_stored_twice(store, record_manager):
    sync_index([make_chunk("first"), make_chunk("first", source=f"{SOURCE}-other")], store, record_manager, MODEL)

    assert stored_texts(store) == ["first", "first"]


def test_duplicate_chunks_are_stored_once(store, record_manager):
    result = sync_index([make_chunk("first"), make_chunk("first")], store, record_manager, MODEL)

    assert result["num_added"] == 1
    assert stored_texts(store) == ["first"]


def test_model_change_embeds_all_chunks_again(store, record_manager, embeddings):
    chunks = [make_chunk("first"), make_chunk("second")]
    sync_index(chunks, store, record_manager, MODEL)
    embeddings.embedded_texts = 0

    result = sync_index(chunks, store, record_manager, "other-model")

    assert (result["num_added"], result["num_deleted"]) == (2, 2)
    assert embeddings.embedded_texts == 2
    assert {metadata["embedding_model"] for metadata in store.get()["metadatas"]} == {"other-model"}


def test_rebuild_embeds_all_chunks_again(store, record_manager, embeddings):
    chunks = [make_chunk("first"), make_chunk("second")]
    sync_index(chunks, store, record_manager, MODEL)
    embeddings.embedded_texts = 0

    result = sync_index(chunks, store, record_manager, MODEL, rebuild=True)

    assert result["num_updated"] == 2
    assert embeddings.embedded_texts == 2
    assert stored_texts(store) == ["first", "second"]


def test_sync_after_reopening_embeds_nothing(persist_dir, db_path, embeddings):
    chunks = [make_chunk("first")]
    sync_index(chunks, open_store(persist_dir, COLLECTION_NAME, embeddings), open_record_manager(db_path, COLLECTION_NAME), MODEL)
    embeddings.embedded_texts = 0
    reopened_store = open_store(persist_dir, COLLECTION_NAME, embeddings)

    sync_index(chunks, reopened_store, open_record_manager(db_path, COLLECTION_NAME), MODEL)

    assert embeddings.embedded_texts == 0
    assert stored_texts(reopened_store) == ["first"]


def test_search_by_exact_text_returns_chunk_with_full_cosine_relevance(store, record_manager):
    sync_index([make_chunk("first"), make_chunk("second")], store, record_manager, MODEL)

    [(document, relevance)] = store.similarity_search_with_relevance_scores("second", k=1)

    assert document.page_content == "second"
    assert relevance == pytest.approx(1.0)


class DirectionEmbedding(Embeddings):
    VECTORS = {"short": [1.0, 0.0], "long": [3.0, 0.0], "other": [0.0, 1.0]}

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.VECTORS[text] for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self.VECTORS[text]


def test_search_ranks_by_direction_not_vector_length(persist_dir, record_manager):
    store = open_store(persist_dir, COLLECTION_NAME, DirectionEmbedding())
    sync_index([make_chunk("long"), make_chunk("other")], store, record_manager, MODEL)

    [(document, relevance)] = store.similarity_search_with_relevance_scores("short", k=1)

    assert document.page_content == "long"
    assert relevance == pytest.approx(1.0)
