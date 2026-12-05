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

        #flat dictionary or map for stage 2
        self.chunk_map: Dict[str,str] = { c["id"] : c["text"] for c in self.chunks}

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

    """ stage 2 searching methods"""
    def keyword_search(self, query: str, k: int = 3) -> List[Dict]:
        #return the top 3 searches using BM25
        query_tokens = tokenize(query)
        if not query_tokens:
            return []

        scores = self.bm25.get_scores(query_tokens)
        ranked_indices = sorted(
            range(len(scores)),
            key = lambda idx: scores[idx],
            reverse = True
        )

        results = []
        for idx in ranked_indices:
            score = float(scores[idx])
            if score <= 0:
                break
            results.append(
                {
                    "id": self.chunks[idx]["id"],
                    "text": self.chunks[idx]["text"],
                    "score": round(score, 4),
                }
            )
            if len(results) == k:
                break
        return results

    def semantic_search(self, query: str,k: int = 3) -> List[Dict]:
        #returns top 3 searches using semantic search 
        n_results = min(k , len(self.chunks))
        query_embedding = self.embedding_model.encode(
            [query], show_progress_bar=False
        ).tolist()

        raw = self.collection.query(
            query_embeddings = query_embedding,
            n_results = n_results,
            include = ["documents",'distances'],
        )

        ids = raw["ids"][0]
        docs = raw["documents"][0]
        distances = raw["distances"][0]

        results = []
        for cid, doc ,dist in zip(ids,docs,distances):
            #chorma returns cosine distance
            #we convert it to similarity as in the oops assignment
            similarity = 1.0 - float(dist)
            results.append(
                {
                    "id": cid,
                    "text": doc,
                    "score": round(similarity,4)
                }
            )
        return results

    def hybrid_search(
            self,
            query: str,
            k: int = 3,
            rrf_k: int = 60,
            candidate_k: int = 10,
    ) -> List[Dict]:
        #gives the best ranking search of both the previos ones
        pool_size = min(max(candidate_k, k), len(self.chunks))
        kw_results = self.keyword_search(query, k = pool_size)
        sem_results = self.semantic_search(query, k = pool_size)

        rrf_scores: Dict[str ,float] = {}

        for rank,item in enumerate(kw_results, start = 1):
            cid = item["id"]
            rrf_scores[cid] = rrf_scores.get(cid,0.0) + 1.0/(rrf_k + rank)

        for rank, item in enumerate(sem_results, start = 1):
            cid = item["id"]
            rrf_scores[cid] = rrf_scores.get(cid,0.0) + 1.0/(rrf_k + rank)


        ranked_ids = sorted(
            rrf_scores.keys(),
            key = lambda cid : rrf_scores[cid],
            reverse = True,
        )[:k]

        return [
            {
                "id": cid,
                "text": self.chunk_map[cid],
                "score": round(rrf_scores[cid], 4),
            } for cid in ranked_ids
        ]

#a formatting function
def print_results(label: str, results: List[Dict]) -> None:
    print(f"\n  [{label}]")
    if not results:
        print("    (no matching chunks)")
        return
    for rank, item in enumerate(results, start=1):
        snippet = item["text"]
        print(f"    {rank}. {item['id']} (score={item['score']}): {snippet}")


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

    print("\nTESTING..........\n")
    test_queries = {
        "Q1 (Exact-match)": "what does form f0.4 does",
        "Q2 (Conceptual/Paraphrased)": "what happens if somebody fights in a classroom",
        "Q3 (Mixed)": "what happens if i fail in a test that is i get FF as mentioned in section 5.3",
        "Q4 (Standard factual)": "what is the motto of the institute",
    }

    for label, query in test_queries.items():
        print("\n" + "=" * 70)
        print(f"{label}: {query}")
        print("=" * 70)
        print_results("Keyword (BM25)", retriever.keyword_search(query, k=3))
        print_results("Semantic (ChromaDB)", retriever.semantic_search(query, k=3))
        print_results("Hybrid (RRF)", retriever.hybrid_search(query, k=3))

