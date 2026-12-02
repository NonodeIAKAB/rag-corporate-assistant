"""
Evaluation des REPONSES : l'application complete (traduction de la question,
recherche hybride + reranking, generation par le LLM) repond aux 30 questions
(20 de mise au point + 10 de validation).

Le script ne note pas les reponses : il prepare la grille de notation.
  - evaluation/reponses.csv          : une ligne par question, colonnes de notation vides
  - evaluation/reponses_contexte.json: les 6 extraits envoyes au LLM pour chaque question,
                                       pour verifier si une affirmation vient du document
                                       (sinon : hallucination)

Deux aides automatiques, a verifier a la main :
  - refus_detecte     : la reponse contient la formule de refus du prompt ;
  - elements_detectes : nombre d'elements cles retrouves tels quels dans la reponse
                        (comparaison simple : un 0 ne prouve pas que la reponse est fausse).

Notes possibles (colonne note) :
  juste | partielle | fausse | hallucination | refus_correct | refus_a_tort

Usage (depuis la racine du projet, cle Groq dans .env) :
    python -m evaluation.eval_reponses            # 30 questions de developpement
    python -m evaluation.eval_reponses test.csv   # jeu de test (a lancer une seule fois)
Avec un fichier en argument, les sorties s'appellent reponses_<nom>.csv et
reponses_<nom>_contexte.json.

Mode "extraits figes" (pour comparer deux prompts) :
    python -m evaluation.eval_reponses --fige evaluation/contexte_fige.json --nom v3
Le script ne traduit pas la question et ne fait pas de recherche : il reutilise
les extraits enregistres et n'appelle que le LLM. Seul le prompt change d'une
execution a l'autre, ce qui rend la comparaison equitable.
Sorties : reponses_<nom>.csv (le contexte est deja dans le fichier fige).
Environ 60 appels a Groq (traduction + reponse) : le script fait une pause entre
deux questions pour respecter les limites de l'offre gratuite.
"""

import argparse
import csv
import json
import re
import time
from pathlib import Path

from dotenv import load_dotenv

EVAL_DIR = Path(__file__).resolve().parent
JEUX = {"mise_au_point": "questions.csv", "validation": "validation.csv"}
SORTIE_CSV = EVAL_DIR / "reponses.csv"
SORTIE_CONTEXTE = EVAL_DIR / "reponses_contexte.json"
FORMULE_REFUS = "je ne trouve pas cette information"
PAUSE_S = 3


def charger(jeu: str, fichier: str) -> list[dict]:
    with open(EVAL_DIR / fichier, encoding="utf-8-sig", newline="") as f:
        lignes = list(csv.DictReader(f, delimiter=";"))
    for q in lignes:
        q["jeu"] = jeu
    return lignes


def _simplifier(texte: str) -> str:
    """Minuscules, sans espaces ni separateurs : '31 329 M€' et '31,329' -> '31329'."""
    texte = texte.lower().replace(" ", "").replace("\xa0", "")
    texte = re.sub(r"(?<=\d)[\s.,](?=\d{3}\b)", "", texte)   # separateurs de milliers
    return re.sub(r"\s+", " ", texte)


def elements_detectes(reponse: str, elements: str) -> str:
    """Compte les elements cles dont le premier nombre (ou, a defaut, le premier mot
    significatif) apparait dans la reponse. Aide a la notation, pas une note."""
    liste = [e.strip() for e in elements.split(";") if e.strip()]
    rep = _simplifier(reponse)
    trouves = 0
    for e in liste:
        e_simple = _simplifier(e)
        nombre = re.search(r"\d+(?:[.,]\d+)?", e_simple)
        if nombre:
            cible = nombre.group().replace(",", ".")
            if cible in rep.replace(",", "."):
                trouves += 1
        else:
            mots = [m for m in re.findall(r"[a-zà-ÿ&'-]{4,}", e_simple)]
            if mots and mots[0] in rep:
                trouves += 1
    return f"{trouves}/{len(liste)}"


def interroger(question: str, essais: int = 3) -> dict:
    from rag.chain import answer_question

    for essai in range(1, essais + 1):
        try:
            return answer_question(question)
        except Exception as erreur:  # limite de debit Groq, coupure reseau...
            if essai == essais:
                raise
            print(f"   erreur ({erreur.__class__.__name__}), nouvel essai dans 30 s")
            time.sleep(30)


def interroger_fige(question: str, extraits: list[dict], essais: int = 3) -> dict:
    """Meme sortie que answer_question, mais avec des extraits deja enregistres."""
    from langchain_core.documents import Document

    from rag.chain import generer_reponse

    docs = [
        Document(page_content=e["texte"], metadata={"page": e["page"], "source": e.get("source", "inconnu")})
        for e in extraits
    ]
    for essai in range(1, essais + 1):
        try:
            reponse = generer_reponse(question, docs)
            return {"answer": reponse, "sources": docs, "question_recherche": "(extraits figes)"}
        except Exception as erreur:
            if essai == essais:
                raise
            print(f"   erreur ({erreur.__class__.__name__}), nouvel essai dans 30 s")
            time.sleep(30)


def lire_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluation des reponses du RAG")
    parser.add_argument("fichier", nargs="?", help="jeu de questions (ex. test.csv) ; par defaut les 30 questions de developpement")
    parser.add_argument("--fige", help="fichier JSON d'extraits figes : pas de traduction ni de recherche")
    parser.add_argument("--nom", help="suffixe des fichiers de sortie (ex. v3)")
    return parser.parse_args()


def main() -> None:
    global JEUX, SORTIE_CSV, SORTIE_CONTEXTE
    args = lire_arguments()
    if args.fichier:
        JEUX = {Path(args.fichier).stem: args.fichier}
    nom = args.nom or (Path(args.fichier).stem if args.fichier else None)
    if nom:
        SORTIE_CSV = EVAL_DIR / f"reponses_{nom}.csv"
        SORTIE_CONTEXTE = EVAL_DIR / f"reponses_{nom}_contexte.json"
    extraits_figes = None
    if args.fige:
        extraits_figes = json.loads(Path(args.fige).read_text(encoding="utf-8"))
    load_dotenv()
    questions = [q for jeu, fichier in JEUX.items() for q in charger(jeu, fichier)]
    lignes, contextes = [], {}
    for i, q in enumerate(questions, 1):
        print(f"[{i}/{len(questions)}] {q['id']} {q['question']}")
        if extraits_figes is not None:
            resultat = interroger_fige(q["question"], extraits_figes[q["id"]])
        else:
            resultat = interroger(q["question"])
        pages = [d.metadata.get("page") for d in resultat["sources"]]
        acceptees = {int(p) for p in q["pages_acceptees"].split(",") if p.strip()}
        reponse = resultat["answer"].strip()
        lignes.append({
            "jeu": q["jeu"],
            "id": q["id"],
            "type": q["type"],
            "notation": q["notation"],
            "question": q["question"],
            "question_recherche": resultat["question_recherche"],
            "elements_cles": q["elements_cles"],
            "reponse_attendue": q["reponse_attendue"],
            "pages_sources": ",".join(str(p) for p in pages),
            "page_acceptee_trouvee": int(bool(acceptees & set(pages))) if acceptees else "",
            "reponse": reponse,
            "refus_detecte": int(FORMULE_REFUS in reponse.lower()),
            "elements_detectes": "" if q["notation"] == "refus" else elements_detectes(reponse, q["elements_cles"]),
            "note": "",
            "elements_couverts": "",
            "commentaire": "",
        })
        contextes[q["id"]] = [
            {"page": d.metadata.get("page"), "texte": d.page_content} for d in resultat["sources"]
        ]
        time.sleep(PAUSE_S)

    with open(SORTIE_CSV, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(lignes[0].keys()), delimiter=";")
        w.writeheader()
        w.writerows(lignes)
    if extraits_figes is None:  # en mode fige, le contexte est deja dans le fichier fige
        SORTIE_CONTEXTE.write_text(json.dumps(contextes, ensure_ascii=False, indent=1), encoding="utf-8")

    refus = sum(l["refus_detecte"] for l in lignes if l["notation"] == "refus")
    faux_refus = sum(l["refus_detecte"] for l in lignes if l["notation"] != "refus")
    print(f"\nQuestions hors document refusees : {refus}/{sum(l['notation'] == 'refus' for l in lignes)}")
    print(f"Refus sur des questions dont la reponse est dans le document : {faux_refus}")
    print(f"Grille a remplir : {SORTIE_CSV}")


if __name__ == "__main__":
    main()
