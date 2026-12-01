"""
Traduction de la question avant la recherche.

Pourquoi : le corpus de test (DEU 2025 de Safran) est en anglais, alors que les
questions sont posees en francais. L'evaluation (evaluation/eval_recherche.py)
a montre que la recherche trouve la bonne page pour 81 % des questions posees
en francais, contre 94 % en anglais : la recherche par mots-cles (BM25) ne peut
pas relier "chiffre d'affaires" a "revenue", et les embeddings comme le
reranker fonctionnent mieux quand question et document partagent la meme langue.

La question est donc traduite en anglais pour la RECHERCHE uniquement : le LLM
recoit la question d'origine et repond en francais.
"""

import os

from langchain_core.prompts import ChatPromptTemplate

from rag.chain import get_llm

# Langue du corpus indexe. Mettre "" dans .env pour desactiver la traduction
# (corpus dans la meme langue que les questions).
LANGUE_CORPUS = os.getenv("LANGUE_CORPUS", "English")

PROMPT_TRADUCTION = """Translate the user's question into {langue} so that it can be used
to search an annual report (Universal Registration Document).
Use the standard terminology of corporate annual reports (for example "revenue",
"recurring operating income", "Chairman of the Board of Directors", "registered office").
Do not answer the question, do not add information, keep names and numbers unchanged.
Return only the translated question."""


def traduire_question(question: str) -> str:
    """Retourne la question traduite dans la langue du corpus (ou inchangee
    si LANGUE_CORPUS est vide)."""
    if not LANGUE_CORPUS:
        return question
    prompt = ChatPromptTemplate.from_messages(
        [("system", PROMPT_TRADUCTION), ("human", "{question}")]
    )
    reponse = (prompt | get_llm()).invoke({"langue": LANGUE_CORPUS, "question": question})
    return reponse.content.strip().strip('"')
