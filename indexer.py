import argparse
import os
from collections.abc import Iterator
from pathlib import Path

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_classic.indexes import SQLRecordManager
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.indexing import IndexingResult, index
from langchain_ollama import OllamaEmbeddings

from loader import load_docs
from splitter import DOCS_DIR, split_documents

PERSIST_DIR = Path("chroma_db")
RECORD_MANAGER_DB = PERSIST_DIR / "record_manager.sqlite"
COLLECTION_NAME = "langgraph_docs"
BATCH_SIZE = 32


def open_store(persist_dir: Path, collection_name: str, embeddings: Embeddings) -> Chroma:
    return Chroma(
        collection_name=collection_name,
        embedding_function=embeddings,
        persist_directory=str(persist_dir),
        collection_configuration={"hnsw": {"space": "cosine"}},
    )


def open_record_manager(db_path: Path, namespace: str) -> SQLRecordManager:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    record_manager = SQLRecordManager(namespace, db_url=f"sqlite:///{db_path.as_posix()}")
    record_manager.create_schema()
    return record_manager


def _with_progress(chunks: list[Document], batch_size: int) -> Iterator[Document]:
    # index() pulls the next batch only after the previous one is stored,
    # so reaching a batch boundary means everything before it is done.
    for number, chunk in enumerate(chunks):
        if number and number % batch_size == 0:
            print(f"{number}/{len(chunks)}")
        yield chunk


def sync_index(
    chunks: list[Document],
    store: Chroma,
    record_manager: SQLRecordManager,
    embedding_model: str,
    batch_size: int = BATCH_SIZE,
    rebuild: bool = False,
) -> IndexingResult:
    if not chunks:
        # cleanup="full" would treat an empty input as "everything was removed" and wipe the index.
        raise ValueError("No chunks to index: refusing to wipe the existing index")
    versioned = [
        Document(page_content=chunk.page_content, metadata={**chunk.metadata, "embedding_model": embedding_model})
        for chunk in chunks
    ]
    result = index(
        _with_progress(versioned, batch_size),
        record_manager,
        store,
        batch_size=batch_size,
        cleanup="full",
        force_update=rebuild,
        key_encoder="sha256",
    )
    print(f"{len(chunks)}/{len(chunks)}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Sync LangGraph docs into the Chroma index.")
    parser.add_argument("--rebuild", action="store_true", help="re-embed all chunks, even unchanged ones")
    args = parser.parse_args()

    load_dotenv()
    embedding_model = os.environ["EMBEDDING_MODEL"]
    store = open_store(PERSIST_DIR, COLLECTION_NAME, OllamaEmbeddings(model=embedding_model))
    record_manager = open_record_manager(RECORD_MANAGER_DB, f"chroma/{COLLECTION_NAME}")
    chunks = split_documents(load_docs(DOCS_DIR))

    result = sync_index(chunks, store, record_manager, embedding_model, rebuild=args.rebuild)
    print(result)


if __name__ == "__main__":
    main()
