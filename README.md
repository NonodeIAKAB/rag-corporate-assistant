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

## Démonstration

![Question posée en français, recherche dans le document anglais, réponse sourcée](docs/demo.png)

La question est traduite pour la recherche (ligne « Recherche effectuée
avec »), la réponse cite ses pages, et les extraits utilisés restent
consultables sous la réponse.

## Architecture

![Anatomie du RAG — architecture de l'assistant documentaire](docs/architecture.png)

Deux temps. L'**indexation** (en haut) ne tourne qu'une fois : le document
est nettoyé, découpé en extraits de 1 000 caractères, vectorisé et rangé
dans FAISS. L'**interrogation** (en bas) tourne à chaque question : la
question est traduite dans la langue du document, la recherche hybride
remonte 20 extraits, le reranker en garde 6, et le LLM répond à partir de
ces seuls extraits.

- **Nettoyage** : les titres courants (lignes répétées en haut et en bas
  des pages) sont retirés avant le découpage, pour qu'ils ne polluent pas
  la recherche — voir `rag/ingest.py`.
- **Découpage** : extraits de 1 000 caractères avec un recouvrement de 150,
  chacun garde son numéro de page pour la citation.
- **Embeddings** : `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`,
  local et gratuit (pas de clé API pour cette étape).
- **Vector store** : FAISS, local, persisté dans `data/index/`.
- **Traduction de la question** : le document est en anglais, les questions
  en français. La question est traduite par le LLM avant la recherche
  (`rag/query.py`, langue réglée par `LANGUE_CORPUS` dans `.env`). Le prompt
  final reçoit la question d'origine, pour que la réponse reste en français.
- **Recherche hybride** : BM25 (mots-clés, via `rank_bm25`, poids 0,4) +
  FAISS (sémantique, poids 0,6) combinés avec `EnsembleRetriever`, puis
  reclassés par un cross-encoder multilingue
  (`cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`) — voir `rag/retriever.py`.
  Nécessaire sur un document dense où plusieurs passages se ressemblent
  (ex. plusieurs fiches biographiques avec la même structure).
- **Prompt** : réponse uniquement à partir des extraits, source citée pour
  chaque affirmation, refus explicite si l'information est absente, et
  règles sur les chiffres (valeur du groupe ou d'une division, données
  consolidées ou ajustées) — voir `rag/chain.py` et la section Évaluation.
- **LLM** : Groq — `openai/gpt-oss-120b` par défaut, configurable via `.env`
  (`GROQ_MODEL`), gratuit en usage modéré, très rapide.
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

## Évaluation

Un RAG peut sembler convaincant sur trois questions de démo et se tromper
sur la quatrième. J'ai donc évalué séparément les deux étapes : la
**recherche** (le bon passage est-il retrouvé ?) et la **réponse** (est-elle
juste, et sans invention ?).

### Méthode

Trois jeux de questions, écrits à partir du document, avec pour chacune la
réponse attendue et les pages qui la contiennent :

| Jeu | Questions | Rôle |
|---|---|---|
| Développement (`questions.csv`) | 20, dont 4 hors document | réglage de la recherche et du prompt |
| Validation (`validation.csv`) | 10, dont 2 hors document | contrôle des réglages |
| Test (`test.csv`) | 12, dont 2 hors document | exécuté **une seule fois**, avec la configuration finale |

Le fichier de test a été commité avant sa première exécution : l'historique
Git montre qu'il n'a pas été ajusté après coup.

- **Vérité terrain** : une page est acceptée si elle contient explicitement
  tous les éléments clés de la réponse. Cette règle a été écrite après les
  premiers essais, quand des pages valides étaient comptées en échec
  (exemple : le nom du président figure sur plusieurs pages) ; elle a ensuite
  été appliquée à toutes les questions.
- **Notation des réponses** : à la main, en vérifiant chaque affirmation dans
  les extraits réellement envoyés au LLM. Six notes possibles : juste,
  partielle, fausse, hallucination (affirmation absente des extraits),
  refus correct, refus à tort.

### Recherche

Configuration retenue : question traduite en anglais (langue du document),
nettoyage des titres courants, BM25 + FAISS, reranking, 6 extraits envoyés
au LLM.

| Jeu | Bonne page parmi les 6 extraits | MRR |
|---|---|---|
| Développement (16 questions) | 94 % | 0,66 |
| Validation (8 questions) | 100 % | 0,90 |
| Test (10 questions) | 90 % (9/10) | non calculé |

Le MRR mesure le rang de la première bonne page : 1 si elle arrive toujours
en tête, 0,5 si elle arrive en moyenne en deuxième position.

### Réponses : choix du prompt

Première difficulté : deux exécutions ne sont pas comparables. La question
est retraduite à chaque fois (« share repurchase » devient « share
buyback »), les extraits changent, et on ne sait plus si une différence vient
du prompt ou de la recherche. Les prompts ont donc été comparés sur des
**extraits figés** (`--fige`) : seul le prompt varie.

| Mêmes extraits, 30 questions | v1 | v2 (retenu) | v3 |
|---|---|---|---|
| Justes | 14 | **16** | 14 |
| Partielles | 7 | 6 | 8 |
| Fausses | 3 | **1** | 2 |
| Refus à tort | 0 | 1 | 0 |
| Hallucinations | 0 | 0 | 0 |
| Refus corrects | 6/6 | 6/6 | 6/6 |

- La v2 ajoute des règles sur les chiffres (un rapport annuel donne souvent
  plusieurs valeurs : groupe ou division, consolidé ou ajusté). Elle corrige
  les erreurs du type « 718 M€ d'investissements » (le chiffre d'une
  division présenté comme celui du groupe, au lieu de 1 238 M€).
- La v3 tentait de corriger le refus à tort de la v2 ; elle a cassé deux
  autres questions. J'ai arrêté là : continuer à retoucher le prompt sur les
  mêmes 24 questions revenait à l'ajuster à ces questions plutôt qu'à
  l'améliorer.
- Critère de choix : pour un assistant documentaire, **une réponse fausse
  est plus grave qu'un refus**. Un refus pousse à vérifier dans le
  document, un mauvais chiffre est cru.
- Même avec le même prompt, les mêmes extraits et une température à 0, une
  réponse peut changer d'une exécution à l'autre. Un écart d'une ou deux
  questions entre deux prompts est donc dans le bruit.

### Test final

Prompt v2, application complète (traduction, recherche, génération),
exécution unique :

| 12 questions | Résultat |
|---|---|
| Justes | 9 / 10 |
| Fausses | 0 |
| Hallucinations | 0 |
| Refus à tort | 1 (le tableau de la rémunération totale n'a pas été retrouvé) |
| Refus corrects | 2 / 2 |

Ce 9/10 est meilleur que les 16/24 du développement, mais ce n'est pas un
progrès du système : le jeu de test contient surtout des questions
factuelles qui tiennent sur une page. Avec 10 questions, l'intervalle de
confiance à 95 % va d'environ 60 % à 98 %.

### Ce que je retiens

- **Aucune hallucination** sur l'ensemble des exécutions, et tous les refus
  attendus sont obtenus : le système préfère dire qu'il ne sait pas.
- **Point faible : les questions de synthèse** (principaux risques, priorités
  stratégiques, politique de développement durable). La réponse complète
  compte 8 à 15 éléments dispersés sur plusieurs pages ; 6 extraits de
  1 000 caractères ne peuvent pas tout contenir, et le modèle présente
  parfois une liste partielle comme complète. Aucune version du prompt n'a
  corrigé ce point : c'est une limite de la recherche.

### Reproduire

```bash
python -m evaluation.eval_recherche                 # recherche : questions de développement
python -m evaluation.eval_recherche validation.csv  # recherche : questions de validation
python -m evaluation.eval_reponses                  # réponses : 30 questions de développement
python -m evaluation.eval_reponses --fige evaluation/contexte_fige.json --nom v2
python -m evaluation.eval_reponses test.csv         # jeu de test
```

Les réponses notées sont dans `evaluation/reponses_notees*.csv`. Les extraits
du document (`*contexte*.json`) ne sont pas publiés. Pour comparer des
prompts sur extraits figés, lancer d'abord une exécution normale, puis
copier `evaluation/reponses_contexte.json` sous le nom
`evaluation/contexte_fige.json`. Si Groq limite le débit (offre gratuite),
relancer la même commande avec `--reprendre`.

## Limites & pistes d'amélioration

- **Questions de synthèse** : pistes à tester, en priorité augmenter le
  nombre d'extraits pour ce type de question, ou découper le document par
  section plutôt que par blocs de 1 000 caractères.
- **Sensibilité à la formulation** : « Qui est le directeur général ? »
  trouve la bonne page, « Qui est le CEO de Safran ? » est refusée. La
  traduction est correcte, mais le découpage a séparé le nom
  d'Olivier Andriès de son titre dans l'organigramme (page 22) : aucun
  des 6 extraits retrouvés ne contient le nom, et le modèle refuse au
  lieu d'inventer. L'évaluation n'utilisait qu'une formulation par
  question ; la prochaine version ajoutera des variantes (sigles,
  reformulations).
- **Taille de l'évaluation** : un seul document, une quarantaine de
  questions, notées par une seule personne. Les tendances sont nettes, les
  pourcentages restent indicatifs. Une notation automatique (RAGAS, ou un
  LLM juge validé sur mes notes manuelles) permettrait d'élargir le jeu.
- **Modèle d'embeddings** : il ne lit que les 128 premiers tokens de chaque
  extrait, alors qu'un extrait de 1 000 caractères en compte davantage. Un
  modèle acceptant des textes plus longs est une piste.
- En environnement d'entreprise, ce pipeline s'appuierait plutôt sur un
  service de recherche managé (Azure AI Search, OpenSearch) et un LLM
  hébergé dans le tenant du groupe, pour des raisons de résidence des
  données.
  ```
  
**Arnaud Kamguia**, Data Analyst · [LinkedIn](https://www.linkedin.com/in/a-kamguia)
