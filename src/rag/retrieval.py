"""Query path — Retrieval: BM25, dense (bge-m3) or hybrid (reciprocal rank fusion), top k.

Hybrid (served): dense and BM25 candidates, each filtered by the metadata, fused by RRF
(k = 60) in Qdrant; in SQL / numpy for the SQL store. Optionally reranked (reranking.py).
"""

from __future__ import annotations

import argparse
import asyncio
import math
import re
import threading
import time
from collections import Counter
from dataclasses import dataclass, replace
from functools import cached_property
from typing import Literal

import numpy as np

from app.config import Settings
from src.rag.chunking import Catalog, fold
from src.rag.embedder import Embedder, FastEmbedBM25, OllamaEmbedder, SparseEncoder
from src.rag.reranking import CrossEncoderReranker, Reranker
from src.rag.vector_store import Chunk, Filters, VectorStore, open_store

# --- Rôle : les réglages de la recherche ---
# Mode : les 3 façons de chercher (mots exacts, sens, ou les deux fusionnés).
# RRF_K : constante de la fusion RRF, score = 1 / (60 + position).
# CANDIDATES : nombre de chunks récupérés par chaque recherche avant la fusion.
# FETCH_K : nombre de chunks relus par le reranker quand il est activé.
Mode = Literal["bm25", "dense", "hybrid"]
RRF_K = 60
CANDIDATES = 50
FETCH_K = 20  # candidates read by the reranker

# --- Rôle : les mots vides (anglais + français) ---
# Mots trop courants pour aider à trouver un chunk ("the", "de", "avec"…) :
# BM25 les ignore. frozenset = ensemble figé, test d'appartenance instantané.
STOP_WORDS = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "been",
        "but",
        "by",
        "can",
        "could",
        "do",
        "does",
        "for",
        "from",
        "had",
        "has",
        "have",
        "how",
        "i",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "may",
        "might",
        "more",
        "most",
        "no",
        "not",
        "of",
        "on",
        "or",
        "should",
        "so",
        "such",
        "than",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "to",
        "was",
        "were",
        "what",
        "when",
        "which",
        "while",
        "who",
        "why",
        "will",
        "with",
        "would",
        "you",
        "your",
        "about",
        "any",
        "between",
        "both",
        "each",
        "other",
        "also",
        "only",
        "same",
        "use",
        "used",
        "au",
        "aux",
        "avec",
        "ce",
        "ces",
        "dans",
        "de",
        "des",
        "du",
        "elle",
        "en",
        "est",
        "et",
        "eux",
        "il",
        "ils",
        "je",
        "la",
        "le",
        "les",
        "leur",
        "lui",
        "ma",
        "mais",
        "me",
        "meme",
        "mes",
        "moi",
        "mon",
        "ne",
        "nos",
        "notre",
        "nous",
        "ou",
        "par",
        "pas",
        "pour",
        "qu",
        "que",
        "qui",
        "sa",
        "se",
        "ses",
        "son",
        "sur",
        "ta",
        "te",
        "tes",
        "toi",
        "ton",
        "tu",
        "un",
        "une",
        "vos",
        "votre",
        "vous",
        "c",
        "d",
        "j",
        "l",
        "m",
        "n",
        "s",
        "t",
        "y",
        "est",
        "sont",
        "peut",
        "quel",
        "quelle",
        "quels",
        "quelles",
        "quoi",
        "comment",
        "entre",
        "avec",
        "sans",
        "plus",
        "tres",
        "faut",
        "dois",
        "puis",
    ]
)
# --- Rôle : découper un texte en mots pour BM25 ---
# Exemple : "Les interactions de la Warfarine" -> ["interaction", "warfarine"]
_TOKEN = re.compile(r"[a-z0-9]+")  # un mot = une suite de lettres ou de chiffres


def tokenize(text: str) -> list[str]:
    tokens = []
    # fold() : minuscules + accents enlevés, puis découpage en mots.
    for token in _TOKEN.findall(fold(text)):
        # On saute les mots vides et les mots d'une seule lettre.
        if token in STOP_WORDS or len(token) < 2:
            continue
        # Pluriel simple : "interactions" -> "interaction" (mais "class" reste "class").
        if len(token) > 4 and token.endswith("s") and not token.endswith("ss"):
            token = token[:-1]
        tokens.append(token)
    return tokens


# --- Rôle : BM25 "fait maison", calculé en mémoire ---
# Sert seulement quand Qdrant n'a pas les vecteurs BM25 (base SQL, ligne de commande).
# Dans l'application, c'est Qdrant qui fait BM25.
class BM25:
    # Construit l'index inversé : pour chaque mot, la liste des chunks qui le contiennent
    # et combien de fois.
    # k1 = plafond de l'effet des répétitions, b = pénalité des chunks longs.
    def __init__(self, documents: list[str], k1: float = 1.2, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self.n = len(documents)
        lengths = np.zeros(self.n, dtype=np.float32)
        postings: dict[str, tuple[list[int], list[int]]] = {}
        for index, document in enumerate(documents):
            counts = Counter(tokenize(document))
            lengths[index] = sum(counts.values())
            for term, tf in counts.items():
                docs, tfs = postings.setdefault(term, ([], []))
                docs.append(index)
                tfs.append(tf)
        self.lengths = lengths
        self.avg_length = float(lengths.mean()) if self.n else 0.0
        self.postings = {
            term: (np.array(docs, dtype=np.int32), np.array(tfs, dtype=np.float32))
            for term, (docs, tfs) in postings.items()
        }

    # Rôle : la rareté d'un mot. Mot rare ("fluconazole") -> gros poids,
    # mot fréquent ("patient") -> petit poids. df = nombre de chunks contenant le mot.
    def idf(self, term: str) -> float:
        df = len(self.postings[term][0])
        return math.log(1 + (self.n - df + 0.5) / (df + 0.5))

    # Rôle : donner un score BM25 à chaque chunk pour la question.
    # Pour chaque mot de la question, les chunks qui le contiennent gagnent :
    # rareté du mot × nombre d'occurrences (plafonné) ÷ pénalité de longueur du chunk.
    def scores(self, query: str) -> np.ndarray:
        scores = np.zeros(self.n, dtype=np.float32)
        if not self.n:
            return scores
        norm = self.k1 * (1 - self.b + self.b * self.lengths / max(self.avg_length, 1e-9))
        for term in set(tokenize(query)):
            if term not in self.postings:
                continue
            docs, tfs = self.postings[term]
            scores[docs] += self.idf(term) * tfs * (self.k1 + 1) / (tfs + norm[docs])
        return scores


# --- Rôle : un résultat de recherche (une "fiche résultat") ---
# Le chunk trouvé, son score, et sa position dans chaque liste (BM25, dense, avant reranking)
# pour comprendre pourquoi il est sorti. frozen=True : non modifiable après création.
@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float
    bm25_rank: int | None = None
    dense_rank: int | None = None
    # Set by the reranker: its score, and the rank the chunk had before reranking.
    rerank_score: float | None = None
    retrieval_rank: int | None = None


# --- Rôle : fusionner plusieurs classements (RRF, Reciprocal Rank Fusion) ---
# Chaque chunk reçoit 1 / (60 + sa position) dans chaque liste, et on additionne :
# un chunk bien placé dans BM25 ET dans dense passe devant. Tri : score décroissant,
# puis chunk_id en cas d'égalité (même question -> toujours le même ordre).
def rrf(rankings: list[list[str]], k: int = RRF_K) -> list[tuple[str, float]]:
    fused: dict[str, float] = {}
    for ranking in rankings:
        for rank, chunk_id in enumerate(ranking, start=1):
            fused[chunk_id] = fused.get(chunk_id, 0.0) + 1.0 / (k + rank)
    return sorted(fused.items(), key=lambda item: (-item[1], item[0]))


# --- Rôle : le moteur de recherche (le cœur du fichier) ---
# Sait chercher en mode bm25, dense ou hybride, avec filtres et reranker optionnel.
class Retriever:
    # Rôle : préparer le moteur. Choisit où tourne BM25 (Qdrant ou mémoire), charge tous
    # les chunks, et charge les vecteurs en mémoire si la base ne sait pas faire
    # la recherche dense.
    def __init__(
        self,
        store: VectorStore,
        embedder: Embedder,
        *,
        sparse: SparseEncoder | None = None,
        reranker: Reranker | None = None,
    ) -> None:
        self.store, self.embedder = store, embedder
        # BM25 in the store when it keeps sparse vectors made by this encoder (Qdrant), in
        # memory otherwise.
        indexed = store.get_meta().get("sparse_model") if sparse is not None else None
        self.sparse = sparse if sparse is not None and indexed == sparse.name else None
        self.reranker = reranker
        # Tous les chunks en mémoire, + 2 dictionnaires pour les retrouver vite par chunk_id.
        self.chunks = store.load_chunks()
        self.by_id = {chunk.chunk_id: chunk for chunk in self.chunks}
        self.position = {chunk.chunk_id: i for i, chunk in enumerate(self.chunks)}
        # Base sans recherche dense (SQLite) : on charge tous les vecteurs dans un tableau
        # (nombre de chunks × 1024) pour calculer les similarités nous-mêmes.
        self.matrix: np.ndarray | None = None
        if not store.native_dense:
            ids, matrix = store.load_embeddings()
            order = [self.position[i] for i in ids]
            self.matrix = np.zeros((len(self.chunks), store.dim), dtype=np.float32)
            self.matrix[order] = matrix

    # Rôle : l'index BM25 en mémoire, construit une seule fois au premier usage
    # (jamais construit si Qdrant fait BM25).
    @cached_property
    def bm25(self) -> BM25:
        """In-memory BM25, built on first use (stores without sparse vectors)."""
        return BM25([chunk.search_text for chunk in self.chunks])

    # Rôle : indiquer où tourne BM25 ("qdrant-sparse:..." ou "memory").
    @property
    def lexical_kind(self) -> str:
        """Where BM25 runs: in Qdrant (sparse vectors of this encoder) or in memory."""
        return f"qdrant-sparse:{self.sparse.name}" if self.sparse else "memory"

    # Rôle : la liste des documents indexés, pour la page "Documents" de l'application.
    @cached_property
    def catalog(self) -> Catalog:
        """The indexed documents (Documents page), built on first use, once per index."""
        return Catalog(self.chunks, self.store.hashes())

    # Rôle : un tableau vrai/faux, un par chunk : le chunk passe-t-il le filtre
    # (ingrédients, type de document, articles rétractés) ?
    def _mask(self, filters: Filters) -> np.ndarray:
        return np.array([filters.accepts(chunk) for chunk in self.chunks], dtype=bool)

    # Rôle : le classement par MOTS EXACTS (BM25) : les n meilleurs chunk_id.
    def bm25_ranking(self, query: str, filters: Filters, n: int) -> list[str]:
        # Chemin Qdrant : la base fait la recherche BM25 elle-même.
        if self.sparse is not None:
            return self.store.sparse_search(self.sparse.query(query), filters, n)
        # Chemin mémoire : score de chaque chunk, on garde ceux qui passent le filtre
        # et ont au moins un mot en commun, triés du meilleur au moins bon.
        scores = self.bm25.scores(query)
        mask = self._mask(filters) & (scores > 0)
        order = np.argsort(-scores, kind="stable")
        return [self.chunks[i].chunk_id for i in order if mask[i]][:n]

    # Rôle : le classement par le SENS (bge-m3) : les n meilleurs chunk_id.
    async def dense_ranking(self, query: str, filters: Filters, n: int) -> list[str]:
        # La question devient un vecteur de 1024 nombres (appel à Ollama).
        (vector,) = await self.embedder.embed([query])
        # Chemin Qdrant / pgvector : la base fait la recherche elle-même.
        if self.matrix is None:
            return self.store.dense_search(vector, filters, n)
        # Chemin mémoire : similarité cosinus entre la question et TOUS les chunks,
        # les chunks hors filtre reçoivent -inf (exclus), puis tri du plus proche au plus loin.
        query_vector = np.asarray(vector, dtype=np.float32)
        norms = np.linalg.norm(self.matrix, axis=1) * (np.linalg.norm(query_vector) or 1.0)
        similarity = self.matrix @ query_vector / np.where(norms == 0, 1.0, norms)
        similarity[~self._mask(filters)] = -np.inf
        order = np.argsort(-similarity, kind="stable")
        return [self.chunks[i].chunk_id for i in order[:n] if np.isfinite(similarity[i])]

    # Rôle : LA fonction appelée par l'application. Renvoie les k meilleurs chunks.
    async def search(
        self,
        query: str,
        *,
        k: int = 5,
        mode: Mode = "hybrid",
        filters: Filters | None = None,
        candidates: int = CANDIDATES,
        rerank: bool = False,
        fetch_k: int = FETCH_K,
    ) -> list[Hit]:
        """The `k` best chunks. With `rerank` (and a reranker), the first `fetch_k` (at
        least `k`) are read by the cross-encoder, which keeps the `k` it ranks best."""
        filters = filters or Filters()
        # Avec reranker : on prend plus de candidats (fetch_k) pour qu'il les relise.
        rerank = rerank and self.reranker is not None
        n = max(k, fetch_k) if rerank else k
        # Hybride avec Qdrant (le cas de l'application) : un seul appel, Qdrant fait
        # la recherche dense + la recherche BM25 + la fusion RRF.
        if mode == "hybrid" and self.sparse is not None:
            (vector,) = await self.embedder.embed([query])
            native = self.store.hybrid_search(
                vector, self.sparse.query(query), filters, n, candidates
            )
            hits = [Hit(self.by_id[cid], score) for cid, score in native]
        # Tous les autres cas (bm25 seul, dense seul, ou pas de vecteurs BM25) : en Python.
        else:
            hits = await self._fused(query, mode, filters, candidates, n)
        # Reranker si activé, puis on garde les k premiers.
        return (await self._rerank(query, hits))[:k] if rerank else hits[:k]

    # Rôle : faire les recherches en Python et les fusionner (ou en garder une seule).
    # Garde la position BM25 et dense de chaque chunk (affichées "bm25=2 dense=1").
    async def _fused(
        self, query: str, mode: Mode, filters: Filters, candidates: int, n: int
    ) -> list[Hit]:
        # On ne lance que les recherches utiles au mode demandé.
        lexical = self.bm25_ranking(query, filters, candidates) if mode != "dense" else []
        dense = await self.dense_ranking(query, filters, candidates) if mode != "bm25" else []
        # chunk_id -> position (1, 2, 3…) dans chaque liste.
        lexical_rank = {cid: r for r, cid in enumerate(lexical, start=1)}
        dense_rank = {cid: r for r, cid in enumerate(dense, start=1)}
        # Mode simple : score 1/(60+position) pour avoir la même forme qu'en hybride.
        # Mode hybride : fusion RRF des deux listes.
        if mode == "bm25":
            fused = [(cid, 1.0 / (RRF_K + r)) for cid, r in lexical_rank.items()]
        elif mode == "dense":
            fused = [(cid, 1.0 / (RRF_K + r)) for cid, r in dense_rank.items()]
        else:
            fused = rrf([lexical, dense])
        return [
            Hit(self.by_id[cid], score, lexical_rank.get(cid), dense_rank.get(cid))
            for cid, score in fused[:n]
        ]

    # Rôle : le reranker (cross-encoder) relit chaque candidat avec la question, lui donne
    # une note, et on retrie selon cette note. Lancé dans un autre thread (calcul lourd)
    # pour ne pas bloquer le serveur. Désactivé dans l'application : trop lent sur CPU.
    async def _rerank(self, query: str, hits: list[Hit]) -> list[Hit]:
        assert self.reranker is not None
        texts = [hit.chunk.search_text for hit in hits]
        scores = await asyncio.to_thread(self.reranker.score, query, texts)
        order = sorted(range(len(hits)), key=lambda i: (-scores[i], i))  # ties: first rank
        return [
            replace(hits[i], score=scores[i], rerank_score=scores[i], retrieval_rank=i + 1)
            for i in order
        ]


# --- Rôle : le "gardien" du Retriever pour l'application ---
# Créer un Retriever coûte cher (il charge tous les chunks) : on le crée une seule fois,
# et on le recrée seulement si l'index a changé (date "indexed_at" différente).
# Le verrou (_lock) empêche deux requêtes simultanées de le construire deux fois.
class RetrieverHolder:
    """Builds the retriever on first use and again whenever the index is rebuilt."""

    def __init__(
        self,
        store: VectorStore,
        embedder: Embedder,
        *,
        sparse: SparseEncoder | None = None,
        reranker: Reranker | None = None,
    ) -> None:
        self.store, self.embedder = store, embedder
        self.sparse, self.reranker = sparse, reranker
        self._retriever: Retriever | None = None
        self._version: str | None = None
        self._lock = threading.Lock()

    def get(self) -> Retriever | None:
        """None when the index does not exist yet (`python -m src.rag.vector_store index`)."""
        with self._lock:
            if not self.store.exists():
                return None
            version = self.store.get_meta().get("indexed_at")
            if self._retriever is None or version != self._version:
                self._retriever = Retriever(
                    self.store, self.embedder, sparse=self.sparse, reranker=self.reranker
                )
                self._version = version
            return self._retriever


# --- The retriever the app uses, built from the settings ---------------------------------------
# Rôle : fabriquer le gardien avec les réglages de la config (encodeur BM25 "Qdrant/bm25",
# reranker chargé seulement s'il est utilisé). Appelée par l'application au démarrage.
def retriever_holder(settings: Settings, store: VectorStore, embedder: Embedder) -> RetrieverHolder:
    """BM25 runs in Qdrant when the index has the sparse vectors of `rag_sparse_model`; the
    reranker is loaded on its first use only (`rag_rerank`, or a benchmark asking for it)."""
    cache = settings.rag_model_cache_dir
    return RetrieverHolder(
        store,
        embedder,
        sparse=FastEmbedBM25(settings.rag_sparse_model, cache_dir=cache),
        reranker=CrossEncoderReranker(settings.rag_rerank_model, cache_dir=cache),
    )


# --- Command line: search the index and time each mode -----------------------------------------
# python -m src.rag.retrieval "fluconazole warfarin" --ingredient warfarin --k 5


# Rôle : tester la recherche depuis le terminal. Ouvre la base, puis lance la question
# dans les 3 modes (bm25, dense, hybride), chronomètre chacun et affiche les résultats.
# Le Retriever est créé sans `sparse` : BM25 tourne en mémoire et l'hybride passe par _fused().
async def run(args: argparse.Namespace) -> None:
    settings = Settings()
    embedder = OllamaEmbedder(
        settings.ollama_url,
        settings.embedding_model,
        settings.embedding_dim,
        num_ctx=settings.embedding_num_ctx,
    )
    started = time.perf_counter()
    store = open_store(settings, embedder.dim)
    retriever = Retriever(store, embedder)
    print(
        f"loaded {len(retriever.chunks)} chunks from {store.kind} "
        f"in {time.perf_counter() - started:.2f} s"
    )
    filters = Filters(
        ingredients=tuple(args.ingredient),
        doc_types=tuple(args.doc_type),
        exclude_retracted=not args.include_retracted,
    )
    # Échauffement : le 1er appel charge bge-m3 dans Ollama (lent), avant de chronométrer.
    await retriever.search(args.query, k=1, mode="dense")  # warm the embedding model
    for mode in ("bm25", "dense", "hybrid"):
        started = time.perf_counter()
        hits = await retriever.search(args.query, k=args.k, mode=mode, filters=filters)
        print(f"\n== {mode} ({(time.perf_counter() - started) * 1000:.0f} ms)")
        for hit in hits:
            print(
                f"  {hit.score:.4f} bm25={hit.bm25_rank} dense={hit.dense_rank} {hit.chunk.title}"
            )


# Rôle : lire les arguments du terminal (question, --ingredient, --doc-type,
# --include-retracted, --k) et lancer run().
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("query")
    parser.add_argument("--ingredient", action="append", default=[])
    parser.add_argument("--doc-type", action="append", default=[])
    parser.add_argument("--include-retracted", action="store_true")
    parser.add_argument("--k", type=int, default=5)
    asyncio.run(run(parser.parse_args()))


if __name__ == "__main__":
    main()
