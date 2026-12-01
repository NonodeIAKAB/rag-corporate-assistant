"""
Evaluation de la recherche (retrieval), sans LLM ni cle Groq.

Question : la bonne page du document fait-elle partie des extraits
envoyes au LLM ? On compare trois reglages de recherche sur les
questions dont la reponse est dans le document (16 questions) :

  1. vectoriel        : FAISS seul, 6 meilleurs extraits
  2. hybride          : BM25 + FAISS (EnsembleRetriever), 6 premiers extraits
  3. hybride_rerank   : BM25 + FAISS, 20 candidats reclasses par le
                        cross-encoder, 6 meilleurs extraits (reglage de l'app)

Chaque question est posee :
  - fr          : en francais (colonne question) ;
  - en          : en anglais, traduction manuelle avec le vocabulaire du document
                  (colonne question_en) : le meilleur cas possible ;
  - fr_traduit  : en francais traduit automatiquement par le LLM (rag/query.py),
                  comme dans l'application. Traductions enregistrees dans
                  evaluation/traductions.csv (necessite la cle Groq au 1er lancement,
                  puis reutilisees telles quelles : resultats reproductibles).

Indicateurs, par langue et par reglage :
  - taux_page_principale : part des questions ou la page principale est retrouvee
  - taux_page_acceptee   : part des questions ou au moins une page acceptee est retrouvee
  - mrr                  : rang moyen reciproque de la premiere page acceptee
                           (1 = trouvee en 1re position, 0,5 = en 2e, 0 = absente)

Pages : numerotation du PDF (1re page du fichier = 1), comme dans
rag/ingest.py, et non les numeros imprimes en bas de page (voir questions.csv).

Usage (depuis la racine du projet, index deja construit) :
    python -m evaluation.eval_recherche                    # questions de mise au point
    python -m evaluation.eval_recherche validation.csv     # questions de validation
Resultats : evaluation/resultats_<nom du fichier>.csv (resultats_recherche.csv par defaut).
Si le fichier n'a pas de colonne question_en, la langue "en" est ignoree.
"""

import csv
import sys
import time
from pathlib import Path

from langchain.retrievers import EnsembleRetriever
from langchain_core.documents import Document

from rag.retriever import (
    FETCH_K,
    FINAL_K,
    _get_bm25_retriever,
    _get_cross_encoder,
    _get_vectorstore,
)

EVAL_DIR = Path(__file__).resolve().parent
QUESTIONS_PATH = EVAL_DIR / "questions.csv"
RESULTATS_PATH = EVAL_DIR / "resultats_recherche.csv"
TRADUCTIONS_PATH = EVAL_DIR / "traductions.csv"


def choisir_fichier(nom: str) -> None:
    """Evalue un autre fichier de questions, avec ses propres resultats et traductions."""
    global QUESTIONS_PATH, RESULTATS_PATH, TRADUCTIONS_PATH
    QUESTIONS_PATH = EVAL_DIR / nom
    base = QUESTIONS_PATH.stem
    RESULTATS_PATH = EVAL_DIR / f"resultats_{base}.csv"
    TRADUCTIONS_PATH = EVAL_DIR / f"traductions_{base}.csv"


def charger_questions() -> list[dict]:
    """Questions dont la reponse est dans le document (notation != refus)."""
    with open(QUESTIONS_PATH, encoding="utf-8-sig", newline="") as f:
        lignes = list(csv.DictReader(f, delimiter=";"))
    return [q for q in lignes if q["notation"] != "refus"]


def pages_de(texte: str) -> set[int]:
    """'5,16,68' -> {5, 16, 68}"""
    return {int(p) for p in texte.split(",") if p.strip()}


# --- Les trois reglages de recherche -------------------------------------

def recherche_vectorielle(question: str) -> list[Document]:
    return _get_vectorstore().similarity_search(question, k=FINAL_K)


def _candidats_hybrides(question: str, k: int) -> list[Document]:
    vector_retriever = _get_vectorstore().as_retriever(search_kwargs={"k": k})
    bm25 = _get_bm25_retriever()
    ensemble = EnsembleRetriever(retrievers=[bm25, vector_retriever], weights=[0.4, 0.6])
    return ensemble.invoke(question)


def recherche_hybride(question: str) -> list[Document]:
    return _candidats_hybrides(question, FETCH_K)[:FINAL_K]


def recherche_hybride_rerank(question: str) -> list[Document]:
    candidats = _candidats_hybrides(question, FETCH_K)
    if not candidats:
        return []
    scores = _get_cross_encoder().predict([(question, d.page_content) for d in candidats])
    classes = sorted(zip(candidats, scores), key=lambda paire: paire[1], reverse=True)
    return [doc for doc, _score in classes[:FINAL_K]]


REGLAGES = {
    "vectoriel": recherche_vectorielle,
    "hybride": recherche_hybride,
    "hybride_rerank": recherche_hybride_rerank,
}


# --- Evaluation -------------------------------------------------------------

LANGUES = {"fr": "question", "en": "question_en", "fr_traduit": "question_traduite"}


def ajouter_traductions(questions: list[dict]) -> None:
    """Ajoute la colonne question_traduite. Les traductions sont faites une
    seule fois par le LLM, puis relues dans traductions.csv."""
    if TRADUCTIONS_PATH.exists():
        with open(TRADUCTIONS_PATH, encoding="utf-8-sig", newline="") as f:
            cache = {r["id"]: r["question_traduite"] for r in csv.DictReader(f, delimiter=";")}
    else:
        cache = {}
    manquantes = [q for q in questions if q["id"] not in cache]
    if manquantes:
        from dotenv import load_dotenv
        from rag.query import traduire_question

        load_dotenv()
        for q in manquantes:
            cache[q["id"]] = traduire_question(q["question"])
        with open(TRADUCTIONS_PATH, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f, delimiter=";")
            w.writerow(["id", "question", "question_traduite"])
            for q in questions:
                w.writerow([q["id"], q["question"], cache[q["id"]]])
    for q in questions:
        q["question_traduite"] = cache[q["id"]]


def langues_disponibles(questions: list[dict]) -> dict:
    return {l: c for l, c in LANGUES.items() if c in questions[0]}


def evaluer() -> list[dict]:
    questions = charger_questions()
    ajouter_traductions(questions)
    resultats = []
    for nom, rechercher in REGLAGES.items():
        rechercher(questions[0]["question"])  # chauffe : charge les modeles hors chronometre
        for langue, colonne in langues_disponibles(questions).items():
            for q in questions:
                debut = time.perf_counter()
                extraits = rechercher(q[colonne])
                duree = time.perf_counter() - debut

                pages = [d.metadata.get("page") for d in extraits]
                acceptees = pages_de(q["pages_acceptees"])
                principale = int(q["page_principale"])
                rang = next((i + 1 for i, p in enumerate(pages) if p in acceptees), None)

                resultats.append({
                    "langue": langue,
                    "reglage": nom,
                    "id": q["id"],
                    "type": q["type"],
                    "notation": q["notation"],
                    "pages_retrouvees": ",".join(str(p) for p in pages),
                    "page_principale_trouvee": int(principale in pages),
                    "page_acceptee_trouvee": int(rang is not None),
                    "rang_premiere_page_acceptee": rang or "",
                    "duree_s": round(duree, 2),
                })
    return resultats


def ecrire(resultats: list[dict]) -> None:
    with open(RESULTATS_PATH, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(resultats[0].keys()), delimiter=";")
        w.writeheader()
        w.writerows(resultats)


def resumer(resultats: list[dict]) -> None:
    print(f"\n{'langue':<12}{'reglage':<16}{'n':>4}{'page princ.':>13}{'page accept.':>14}{'MRR':>7}{'duree moy.':>12}")
    for langue in dict.fromkeys(r["langue"] for r in resultats):
        for nom in REGLAGES:
            lignes = [r for r in resultats if r["reglage"] == nom and r["langue"] == langue]
            n = len(lignes)
            princ = sum(r["page_principale_trouvee"] for r in lignes) / n
            accept = sum(r["page_acceptee_trouvee"] for r in lignes) / n
            mrr = sum(1 / r["rang_premiere_page_acceptee"] for r in lignes if r["rang_premiere_page_acceptee"]) / n
            duree = sum(r["duree_s"] for r in lignes) / n
            print(f"{langue:<12}{nom:<16}{n:>4}{princ:>12.0%}{accept:>14.0%}{mrr:>8.2f}{duree:>10.2f} s")
    print(f"\nDetail par question : {RESULTATS_PATH}")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        choisir_fichier(sys.argv[1])
    res = evaluer()
    ecrire(res)
    resumer(res)
