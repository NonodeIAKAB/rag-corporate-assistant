"""
Experience : nettoyage des titres courants et taille des chunks.

Constats de depart (evaluation/eval_recherche.py) :
  - le modele d'embeddings ne lit que 128 tokens : un chunk de 1 000 caracteres
    (environ 200 a 250 tokens) n'est lu qu'a moitie par la recherche vectorielle ;
  - chaque page commence par un titre courant ("SUSTAINABILITY STATEMENT AND
    SUMMARY DUTY OF CARE PLAN"...) qui occupe une partie de ces 128 tokens.

Trois configurations, une seule variable changee a chaque fois :
  A. brut_1000     : pages brutes, chunks de 1 000 caracteres, 6 chunks au LLM
                     (= l'application actuelle : sert de controle)
  B. nettoye_1000  : titres courants retires, chunks de 1 000, 6 chunks
  C. nettoye_500   : titres courants retires, chunks de 500, 12 chunks
Le LLM recoit toujours environ 6 000 caracteres : on compare la qualite de la
recherche a volume de texte egal.

Questions : traduites automatiquement (evaluation/traductions.csv), comme dans
l'application. Les index sont construits en memoire : l'index de l'application
(data/index/) n'est pas modifie.

Usage (depuis la racine du projet) :
    python -m evaluation.eval_chunks
Resultats : evaluation/resultats_chunks.csv
"""

import csv
import time
from pathlib import Path

from langchain.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_community.vectorstores import FAISS

from evaluation.eval_recherche import ajouter_traductions, charger_questions, pages_de
from rag.index import get_embeddings
from rag.ingest import load_raw_documents, retirer_titres_courants, split_documents
from rag.retriever import _get_cross_encoder

RESULTATS_PATH = Path(__file__).resolve().parent / "resultats_chunks.csv"
BUDGET_CARACTERES = 6000  # texte envoye au LLM, identique pour toutes les configurations

CONFIGURATIONS = [
    # (nom, nettoyage, taille de chunk)
    ("brut_1000", False, 1000),
    ("nettoye_1000", True, 1000),
    ("nettoye_500", True, 500),
]


def construire(nettoyage: bool, taille: int):
    """Decoupe le document et construit les index FAISS et BM25 en memoire."""
    pages = load_raw_documents()
    if nettoyage:
        pages = retirer_titres_courants(pages)
    chunks = split_documents(pages, chunk_size=taille, chunk_overlap=int(taille * 0.15))
    final_k = BUDGET_CARACTERES // taille        # 6 chunks de 1 000, 12 chunks de 500
    fetch_k = round(20 * final_k / 6)            # meme proportion de candidats pour le reranking
    faiss = FAISS.from_documents(chunks, get_embeddings())
    bm25 = BM25Retriever.from_documents(chunks)
    bm25.k = fetch_k
    return chunks, faiss, bm25, final_k, fetch_k


def rechercher(reglage, question, faiss, bm25, final_k, fetch_k):
    if reglage == "vectoriel":
        return faiss.similarity_search(question, k=final_k)
    ensemble = EnsembleRetriever(
        retrievers=[bm25, faiss.as_retriever(search_kwargs={"k": fetch_k})],
        weights=[0.4, 0.6],
    )
    candidats = ensemble.invoke(question)
    if reglage == "hybride":
        return candidats[:final_k]
    scores = _get_cross_encoder().predict([(question, d.page_content) for d in candidats])
    classes = sorted(zip(candidats, scores), key=lambda paire: paire[1], reverse=True)
    return [doc for doc, _score in classes[:final_k]]


def evaluer() -> list[dict]:
    questions = charger_questions()
    ajouter_traductions(questions)
    resultats = []
    for nom, nettoyage, taille in CONFIGURATIONS:
        debut = time.perf_counter()
        chunks, faiss, bm25, final_k, fetch_k = construire(nettoyage, taille)
        print(f"[{nom}] {len(chunks)} chunks, index construit en {time.perf_counter() - debut:.0f} s")
        for reglage in ("vectoriel", "hybride", "hybride_rerank"):
            for q in questions:
                debut = time.perf_counter()
                extraits = rechercher(reglage, q["question_traduite"], faiss, bm25, final_k, fetch_k)
                duree = time.perf_counter() - debut
                pages = [d.metadata.get("page") for d in extraits]
                acceptees = pages_de(q["pages_acceptees"])
                rang = next((i + 1 for i, p in enumerate(pages) if p in acceptees), None)
                resultats.append({
                    "configuration": nom,
                    "nb_chunks": len(chunks),
                    "chunks_envoyes": final_k,
                    "reglage": reglage,
                    "id": q["id"],
                    "type": q["type"],
                    "pages_retrouvees": ",".join(str(p) for p in pages),
                    "page_acceptee_trouvee": int(rang is not None),
                    "rang_premiere_page_acceptee": rang or "",
                    "duree_s": round(duree, 2),
                })
    return resultats


def resumer(resultats: list[dict]) -> None:
    print(f"\n{'configuration':<15}{'chunks':>8}{'reglage':>16}{'page accept.':>14}{'MRR':>7}{'duree moy.':>12}")
    for nom, _n, _t in CONFIGURATIONS:
        for reglage in ("vectoriel", "hybride", "hybride_rerank"):
            lignes = [r for r in resultats if r["configuration"] == nom and r["reglage"] == reglage]
            n = len(lignes)
            accept = sum(r["page_acceptee_trouvee"] for r in lignes) / n
            # MRR : rang compte en chunks ; avec 12 chunks, une page en 7e position compte 1/7
            mrr = sum(1 / r["rang_premiere_page_acceptee"] for r in lignes if r["rang_premiere_page_acceptee"]) / n
            duree = sum(r["duree_s"] for r in lignes) / n
            print(f"{nom:<15}{lignes[0]['chunks_envoyes']:>8}{reglage:>16}{accept:>13.0%}{mrr:>8.2f}{duree:>10.2f} s")
    print(f"\nDetail par question : {RESULTATS_PATH}")


if __name__ == "__main__":
    res = evaluer()
    with open(RESULTATS_PATH, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(res[0].keys()), delimiter=";")
        w.writeheader()
        w.writerows(res)
    resumer(res)
