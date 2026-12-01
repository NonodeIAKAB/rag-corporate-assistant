# Assistant documentaire RAG

![Python](https://img.shields.io/badge/Python-3.11%20%2F%203.12-1999D4?style=flat-square)
![License](https://img.shields.io/badge/Licence-MIT-1999D4?style=flat-square)
![LLM](https://img.shields.io/badge/LLM-Groq%20%C2%B7%20gpt--oss--120b-1999D4?style=flat-square)
![Status](https://img.shields.io/badge/Statut-Portfolio%20v1-4F5468?style=flat-square)

Assistant conversationnel qui répond à des questions sur un document
d'entreprise (rapport, manuel, procédure...) en citant ses sources —
architecture Retrieval-Augmented Generation, inspirée des cas d'usage
qu'on trouve chez un industriel (finance, conformité, sécurité).

> Pourquoi ce projet : pouvoir interroger un document de 100+ pages en
> langage naturel, avec des réponses **sourcées et traçables**, plutôt que
> de dérouler le PDF à la main.

> **Note** : ce projet est une démonstration personnelle, non affiliée à
> Safran. Il utilise le Document d'Enregistrement Universel 2025 de
> Safran (public, librement téléchargeable) comme corpus de test.

## Architecture

![Anatomie du RAG — architecture de l'assistant documentaire](docs/architecture.png)

Deux temps : l'**indexation** (en haut) ne tourne qu'une fois — le document
est découpé, vectorisé et rangé dans FAISS. L'**interrogation** (en bas)
tourne à chaque question — recherche hybride (mots-clés + sémantique),
reranking, puis génération par le LLM à partir des seuls extraits retenus.

- **Embeddings** : `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`,
  local et gratuit (pas de clé API pour cette étape).
- **Vector store** : FAISS, local, persisté dans `data/index/`.
- **Recherche hybride** : BM25 (mots-clés, via `rank_bm25`) + FAISS
  (sémantique) combinés avec `EnsembleRetriever`, puis reclassés par un
  cross-encoder multilingue (`cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`)
  — voir `rag/retriever.py`. Nécessaire sur un document dense où plusieurs
  passages se ressemblent lexicalement (ex. plusieurs fiches biographiques
  avec la même structure).
- **LLM** : Groq — `openai/gpt-oss-120b` par défaut, configurable via `.env`
  (`GROQ_MODEL`), gratuit en usage modéré, très rapide — idéal pour une
  démo réactive.
- **Interface** : Streamlit, chat avec affichage des sources par réponse.

## Stack technique

![LangChain](https://img.shields.io/badge/-LangChain-1999D4?style=flat-square)
![Groq](https://img.shields.io/badge/-langchain--groq-1999D4?style=flat-square)
![HuggingFace](https://img.shields.io/badge/-langchain--huggingface-1999D4?style=flat-square)
![FAISS](https://img.shields.io/badge/-faiss--cpu-4F5468?style=flat-square)
![Sentence Transformers](https://img.shields.io/badge/-sentence--transformers-4F5468?style=flat-square)
![BM25](https://img.shields.io/badge/-rank__bm25-4F5468?style=flat-square)
![Streamlit](https://img.shields.io/badge/-Streamlit-4F5468?style=flat-square)

## Lancer en local (VSCode)

> **Prérequis : Python 3.11 ou 3.12.** Les dépendances ML (numpy, torch,
> sentence-transformers, faiss-cpu) n'ont pas toujours de wheel précompilée
> pour les versions de Python très récentes (3.13+) — pip tente alors de
> compiler depuis les sources et échoue sans Visual Studio Build Tools.
> Vérifie tes versions installées avec `py -0` avant de créer le venv.

1. Ouvre ce dossier dans VSCode.
2. Terminal VSCode :
   ```bash
   py -3.11 -m venv .venv
   # Windows : .venv\Scripts\activate
   # macOS/Linux : source .venv/bin/activate
   pip install --upgrade pip
   pip install -r requirements.txt
   ```
3. Crée à la racine du projet un fichier `.env` avec le contenu ci-dessous,
   puis remplace `colle_ta_cle_ici` par ta clé Groq gratuite
   (https://console.groq.com/keys). Ce fichier est exclu du dépôt par le
   `.gitignore` : ta clé ne part jamais sur GitHub.
   ```
   GROQ_API_KEY=colle_ta_cle_ici
   GROQ_MODEL=openai/gpt-oss-120b
   # Langue du document indexé : la question est traduite dans cette langue
   # avant la recherche (rag/query.py). Laisser vide si le document est dans
   # la langue des questions.
   LANGUE_CORPUS=English
   ```
4. Télécharge le corpus de test, le
   [Document d'Enregistrement Universel 2025 de Safran](https://www.safran-group.com/fr/espace-presse/modalites-mise-disposition-du-document-enregistrement-universel-deu-2025-safran-2026-03-31)
   (PDF public), et place-le dans `data/raw/`. Pour reproduire l'évaluation
   (`evaluation/`), prends la **version anglaise** : les numéros de page de
   `evaluation/questions.csv` correspondent à ce fichier (540 pages).
   Tout autre document PDF, DOCX ou TXT fonctionne aussi.
5. Construis l'index :
   ```bash
   python -m rag.ingest_and_index
   ```
6. Lance l'app :
   ```bash
   streamlit run app.py
   ```

## Limites & pistes d'amélioration

- Pas d'évaluation chiffrée automatisée (RAGAS) — à ajouter dans
  `evaluation/` avant la version portfolio finale.
- En environnement d'entreprise (Safran/Renault/TotalEnergies), ce pipeline
  s'appuierait plutôt sur Azure AI Search / OpenSearch et un LLM hébergé
  dans le tenant du groupe, pour des raisons de résidence des données.
