from pathlib import Path
import chromadb
from sentence_transformers import SentenceTransformer

DATA_DIR = Path("data")
DB_DIR = "chroma_db"
COLLECTION = "space_docs"
CHUNK_SIZE = 1000   # characters per chunk
OVERLAP = 200       # characters shared between neighbouring chunks


def load_documents():
    """Stage 1: read every .txt file in the data folder."""
    docs = []
    for path in sorted(DATA_DIR.glob("*.txt")):
        docs.append({"name": path.name, "text": path.read_text(encoding="utf-8")})
    return docs


def chunk_text(text, size=CHUNK_SIZE, overlap=OVERLAP):
    """Stage 2: cut a long text into overlapping pieces."""
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            # try to finish the chunk at a line break or sentence end
            cut = max(text.rfind("\n", start, end), text.rfind(". ", start, end))
            if cut > start + size // 2:
                end = cut + 1
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(text):
            break
        start = end - overlap
    return chunks


def main():
    docs = load_documents()
    print(f"Loaded {len(docs)} documents")

    ids, texts, metadatas = [], [], []
    for doc in docs:
        pieces = chunk_text(doc["text"])
        print(f"  {doc['name']}: {len(pieces)} chunks")
        for i, piece in enumerate(pieces):
            ids.append(f"{doc['name']}-{i}")
            texts.append(piece)
            metadatas.append({"source": doc["name"], "chunk": i})
    print(f"\nTotal chunks: {len(texts)}")
    print("\nExample chunk:\n" + "-" * 40)
    print(texts[5])
    print("-" * 40)

    print("\nLoading embedding model (first run downloads it)...")
    model = SentenceTransformer("all-MiniLM-L6-v2")

    print("Creating embeddings...")
    embeddings = model.encode(texts, show_progress_bar=True)
    print(f"Each chunk became a list of {len(embeddings[0])} numbers")

    print("\nStoring in the vector database...")
    client = chromadb.PersistentClient(path=DB_DIR)
    try:
        client.delete_collection(COLLECTION)   # start fresh each run
    except Exception:
        pass
    collection = client.create_collection(
        COLLECTION, metadata={"hnsw:space": "cosine"}
    )
    for i in range(0, len(texts), 500):        # add in batches
        collection.add(
            ids=ids[i:i + 500],
            documents=texts[i:i + 500],
            embeddings=embeddings[i:i + 500].tolist(),
            metadatas=metadatas[i:i + 500],
        )
    print(f"Done. {collection.count()} chunks stored in '{DB_DIR}/'")


if __name__ == "__main__":
    main()