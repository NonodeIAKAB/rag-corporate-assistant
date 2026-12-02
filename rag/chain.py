"""
Phase C - Recherche + generation
Assemble : retriever FAISS (top-k) -> prompt strict -> LLM Groq.

Le prompt impose deux garde-fous :
  1. Ne repondre qu'a partir du contexte fourni (pas de connaissances generales).
  2. Dire explicitement "information absente du document" si ce n'est pas dedans.
C'est ce qui evite les reponses inventees ("hallucinations").
"""

import os

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.documents import Document
from langchain_groq import ChatGroq

from rag.retriever import retrieve

TOP_K = 6

# Modele Groq configurable via .env (GROQ_MODEL) : le catalogue Groq evolue souvent.
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")

SYSTEM_PROMPT = """Tu es l'assistant documentaire d'une entreprise industrielle.
Tu reponds UNIQUEMENT a partir des extraits de document fournis dans le contexte
ci-dessous. Tu ne dois jamais utiliser de connaissances generales ni inventer
une information absente du contexte. Les extraits peuvent etre en anglais :
traduis-les fidelement.

Regles :
- Si la reponse n'est pas dans le contexte, dis clairement :
  "Je ne trouve pas cette information dans le document fourni."
- Chiffres : un rapport annuel donne souvent plusieurs valeurs pour un meme
  indicateur (groupe ou division, donnees ajustees ou consolidees, perimetres
  differents). Donne en priorite la valeur pour l'ensemble du groupe, precise
  toujours de quelle valeur il s'agit, et mentionne l'autre valeur si elle
  figure dans le contexte. Ne presente jamais le chiffre d'une division ou d'un
  segment comme un total du groupe.
- Noms propres : recopie les noms de personnes, de societes et de programmes
  exactement comme dans le contexte, sans les traduire ni les decouper.
- Listes : si la question demande une liste (risques, priorites, activites...),
  cite tous les elements presents dans le contexte. Si la liste semble
  incomplete (extrait coupe, numerotation interrompue), dis-le explicitement
  au lieu de la presenter comme complete.
- Ne retiens que les informations qui repondent directement a la question ;
  ignore les extraits hors sujet.
- Cite systematiquement la source (nom de fichier, et page si disponible)
  entre parentheses a la fin de chaque affirmation.
- Reponds en francais, de maniere concise et factuelle.

Contexte :
{context}
"""

def format_context(docs: list[Document]) -> str:
    parts = []
    for d in docs:
        page = d.metadata.get("page")
        ref = f"{d.metadata.get('source', 'inconnu')}" + (f", page {page}" if page else "")
        parts.append(f"[Source: {ref}]\n{d.page_content}")
    return "\n\n---\n\n".join(parts)


def get_llm() -> ChatGroq:
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GROQ_API_KEY manquante. Cree un fichier .env a la racine du projet "
            "(voir le README, etape 3) et colle ta cle (https://console.groq.com/keys)."
        )
    return ChatGroq(model=GROQ_MODEL, temperature=0, api_key=api_key)


def generer_reponse(question: str, docs: list[Document]) -> str:
    """Appelle le LLM avec le prompt et des extraits donnes. Separee de la recherche
    pour pouvoir comparer des prompts sur des extraits figes (evaluation)."""
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_PROMPT),
            ("human", "{question}"),
        ]
    )
    chain = prompt | get_llm()
    response = chain.invoke({"context": format_context(docs), "question": question})
    return response.content


def answer_question(question: str, top_k: int = TOP_K) -> dict:
    """Retourne {"answer": str, "sources": list[Document], "question_recherche": str}"""
    # La recherche se fait dans la langue du corpus (voir rag/query.py) ;
    # le LLM recoit la question d'origine et repond en francais.
    from rag.query import traduire_question  # import local : evite un import circulaire

    question_recherche = traduire_question(question)
    # Recherche hybride (BM25 + FAISS) + reranking : voir rag/retriever.py
    retrieved_docs = retrieve(question_recherche, final_k=top_k)
    return {
        "answer": generer_reponse(question, retrieved_docs),
        "sources": retrieved_docs,
        "question_recherche": question_recherche,
    }
