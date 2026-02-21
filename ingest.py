"""
Ingest review chunks into Actian VectorAI DB.

Reads data_reviews.json, embeds each chunk with sentence-transformers,
and batch-upserts into the 'review_chunks' collection.
"""

import json
import time
from pathlib import Path

from sentence_transformers import SentenceTransformer
from cortex import CortexClient, DistanceMetric

ACTIAN_ADDRESS = "127.0.0.1:50051"
COLLECTION = "review_chunks"
DIMENSION = 384
DATA_FILE = Path(__file__).parent.parent / "t25_critic_reviews.json"

def main():
    print("Loading embedding model (first run downloads ~80 MB)...")
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

    with open(DATA_FILE) as f:
        chunks = json.load(f)

    print(f"Loaded {len(chunks)} chunks from {DATA_FILE}")

    texts = [c["text"] for c in chunks]
    print("Embedding chunks...")
    t0 = time.time()
    embeddings = model.encode(texts, normalize_embeddings=True)
    print(f"Embedded {len(texts)} chunks in {time.time() - t0:.2f}s")

    print(f"Connecting to Actian VectorAI DB at {ACTIAN_ADDRESS}...")
    with CortexClient(ACTIAN_ADDRESS) as client:
        version, uptime = client.health_check()
        print(f"Connected — server version: {version}, uptime: {uptime}s")

        created = client.get_or_create_collection(
            name=COLLECTION,
            dimension=DIMENSION,
            distance_metric=DistanceMetric.COSINE,
        )
        if created:
            print(f"Created collection '{COLLECTION}' (dim={DIMENSION}, cosine)")
        else:
            print(f"Collection '{COLLECTION}' already exists — reusing it")

        ids = [c["chunk_id"] for c in chunks]
        vectors = embeddings.tolist()
        payloads = [{"movie_id": c["movie_id"], "text": c["text"]} for c in chunks]

        print(f"Upserting {len(ids)} vectors...")
        client.batch_upsert(COLLECTION, ids=ids, vectors=vectors, payloads=payloads)
        client.flush(COLLECTION)

        count = client.count(COLLECTION)
        print(f"Done — collection '{COLLECTION}' now has {count} vectors")

if __name__ == "__main__":
    main()
