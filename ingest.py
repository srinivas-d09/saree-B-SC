"""Run once (and again whenever sarees.csv or faq.csv changes):  python ingest.py"""
from pathlib import Path

import chromadb
import pandas as pd
from chromadb.utils import embedding_functions

BASE = Path(__file__).parent
EMBED_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"  # small, English + Hindi


def main():
    ef = embedding_functions.SentenceTransformerEmbeddingFunction(model_name=EMBED_MODEL)
    client = chromadb.PersistentClient(path=str(BASE / "chroma_db"))

    # start fresh so removed products do not linger
    try:
        client.delete_collection("saree_shop")
    except Exception:
        pass
    col = client.create_collection(
        "saree_shop", embedding_function=ef, metadata={"hnsw:space": "cosine"}
    )

    sarees = pd.read_csv(BASE / "data" / "sarees.csv", encoding="utf-8-sig").fillna("")
    ids, docs, metas = [], [], []
    for r in sarees.to_dict("records"):
        text = (
            f"{r['name']}. Fabric: {r['fabric']}. Colour: {r['color']}. "
            f"Work: {r['work']}. Occasion: {r['occasion']}. Care: {r['care']}."
        )
        ids.append(f"saree-{r['id']}")
        docs.append(text)
        metas.append({"type": "saree", "id": str(r["id"]), "price": int(r["price"])})

    faq = pd.read_csv(BASE / "data" / "faq.csv", encoding="utf-8-sig").fillna("")
    for i, r in enumerate(faq.to_dict("records")):
        ids.append(f"faq-{i}")
        docs.append(f"Q: {r['question']}\nA: {r['answer']}")
        metas.append({"type": "faq", "id": str(i)})

    col.add(ids=ids, documents=docs, metadatas=metas)
    print(f"Indexed {len(sarees)} sarees and {len(faq)} FAQs.")


if __name__ == "__main__":
    main()
