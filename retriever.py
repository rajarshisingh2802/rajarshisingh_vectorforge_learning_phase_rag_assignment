import re
from pathlib import Path
from typing import List, Dict

import chromadb
from langchain_text_splitters import RecursiveCharacterTextSplitter
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_CHROMA_DIR = "./chroma_db"
DEFAULT_COLLECTION_NAME = "campus_handbook"

def tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", text.lower())

def load_handbook(file_path : str) -> str:
    """loads text from both .txt and .pdf"""
    path = Path(file_path)
    if not path.exists() :
        raise FileNotFoundError(f"handbook file was not found")

    #for pdf
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n\n".join(pages).strip()

    #for text
    return path.read_text(encoding="utf-8").strip()

class CampusRetriever:
    def __init__(
            self,
            handbook_path: str = "campus_handbook.pdf",
            chunk_size: int = 500,
            chunk_overlap: int = 50,
            chroma_dir: str = DEFAULT_CHROMA_DIR,
            collection_name: str = DEFAULT_COLLECTION_NAME,
            rebuild_index: bool = False,
    ):
        self.handbook_path = handbook_path
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.chroma_dir = chroma_dir
        self.collection_name = collection_name 

        #chuncking the document file
        raw_text = load_handbook(self.handbook_path)
        self.chunks: List[Dict[str,str]] = self._chunk_text(raw_text)

        """loading the embedding model for chromadb (semantic) index"""
        self.embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)
        #initialize a persistant cliet that reads and write to the folder
        self.chroma_client = chromadb.PersistentClient(path=self.chroma_dir)
        self.collection = self._build_chroma_index(rebuild = rebuild_index)

        """BM25 keyword index"""
        self.tokenized_corpus = [tokenize(c["text"]) for c in self.chunks]
        self.bm25 = BM25Okapi(self.tokenized_corpus)

    def _chunk_text(self, text: str) -> List[Dict[str,str]]:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size = self.chunk_size,
            chunk_overlap = self.chunk_overlap,
            separators = ["\n\n",". "," ",""],
            keep_separator="end",
        )
        raw_chunks = splitter.split_text(text)
        return [
            {"id" : f"chunk_{idx}","text": chunk.strip()} for idx, chunk in enumerate(raw_chunks) if chunk.strip()
        ]

    def _build_chroma_index(self, rebuild: bool = False):
        existing_names = [c.name for c in self.chroma_client.list_collections()]

        #rebuilding indices if given rebuild = true by first deleting the current indexes
        if rebuild and self.collection_name in existing_names:
            self.chroma_client.delete_collection(name=self.collection_name)

        collection = self.chroma_client.get_or_create_collection(
            name = self.collection_name,
            metadata={"hnsw:space" : 'cosine'}
        )

        if collection.count() != len(self.chunks):
            if collection.count() > 0:
                """rebuilding the indexes if they are out of sink"""
                self.chroma_client.delete_collection(name=self.collection_name)
                collection = self.chroma_client.create_collection(
                    name=self.collection_name,
                    metadata={"hnsw:space": "cosine"},
                )

            ids = [c["id"] for c in self.chunks]
            texts = [c["text"] for c in self.chunks]
            embeddings = self.embedding_model.encode(
                texts, show_progress_bar=False
            ).tolist()

            collection.add(
                ids = ids,
                documents = texts,
                embeddings = embeddings,
            )

        return collection

if __name__ == "__main__":

    retriever = CampusRetriever(
        handbook_path="campus_handbook.pdf",
        chunk_size = 500,
        chunk_overlap=50,
        rebuild_index=True,
    )

    print(f"Total chunks created: {len(retriever.chunks)}")
    print(f"ChromaDB collection count: {retriever.collection.count()}")
    print(f"BM25 corpus size: {retriever.bm25.corpus_size}")
    print("\n Sample Chunks :")
    for sample in retriever.chunks[3:6]:
        print(f"\n[{sample['id']}] ({len(sample['text'])} chars)")
        print(sample["text"])

