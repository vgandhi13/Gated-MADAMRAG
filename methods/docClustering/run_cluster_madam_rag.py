"""Cluster-based MADAM-RAG: one debate agent per cluster of similar documents.

Our third approach focuses on reducing token usage when MADAM-RAG-style debate
occurs by clustering retrieved documents by similarity and assigning a single
agent to each cluster. After document retrieval, we create an embedding for each
document. The document embeddings are the TF-IDF weighted mean of its term
vectors. We retrieve term vectors from static Word2Vec embeddings (IN vectors of
GoogleNews-vectors-negative300.bin). Motivated by WinnowRAG, we use a spherical
K-means approach to cluster the document embeddings; k is the smallest value at
which every document's cosine similarity to its cluster centroid is >= a tunable
threshold tau. Rather than assign each document its own agent, we route each set
of clustered documents to its own debate agent. We intend for each agent to act
as an internal investigator or debater for its cluster topic, thereby relying on
a combination of intra- and inter-agent debating to arrive at an answer. By
dynamically reducing the number of debating agents we expect to reduce token
consumption.

This method is wired into baselines/run.py and baselines/summarize.py. The method itself still needs to be implemented.
"""
from collections import Counter
import math
from pathlib import Path
import re
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from baselines.data import render_document  # noqa: E402,F401
from baselines.madam_adapter import PipelineAdapter, run_original_batch  # noqa: E402,F401

EMBED_DIM = 300  # GoogleNews-vectors-negative300


def load_cluster_resources(settings):
    """Load shared resources once per run; the result is passed to run_cluster_debate.

    settings: {'similarity_threshold', 'max_clusters', 'word2vec_path', 'seed'}
    (new hyperparameters go in run.py's cluster_settings so the manifest records them).
    """
    # TODO: KeyedVectors.load_word2vec_format(path, binary=True) -- IN vectors
    #   - download ahead of time (nodes are offline); gensim needed in $GATED_ENV
    # TODO: over all documents in the dataset file (not per query):
    #   doc_freq = {term: number of documents containing it} using tokenize()
    #   mean_embedding = mean of rawDocVec over documents with a nonzero vector
    #     (needs word2vec/doc_freq/num_docs in resources first)
    # TODO: return {'word2vec', 'doc_freq', 'num_docs', 'mean_embedding', 'settings'}
    raise NotImplementedError('load_cluster_resources')


def tokenize(document):
    """Case-preserving word tokens of a document's title and text."""
    # title + text directly (not render_document) so 'Title:' is not a term
    return re.findall(r'\w+', f"{document.get('title') or ''} {document['text']}")


def getTFIDF(term, document_terms, resources):
    """TF-IDF weight of `term` in one document.

    document_terms: Counter of the document's tokens (from tokenize).
    """
    tf = document_terms[term]
    df = resources['doc_freq'].get(term, 0)
    idf = math.log((resources['num_docs'] + 1) / (df + 1)) + 1  # smoothed
    return tf * idf


def getTermVec(term, resources):
    """Word2Vec IN vector for `term` (GoogleNews), or None if out of vocabulary."""
    vectors = resources['word2vec']
    for key in (term, term.lower()):  # case-sensitive vocab: exact, then lowercase
        if key in vectors:
            return np.asarray(vectors[key], dtype=np.float64)
    return None


def rawDocVec(document, resources):
    """TF-IDF weighted mean of a document's term vectors; zero vector if all OOV."""
    terms = Counter(tokenize(document))
    total = np.zeros(EMBED_DIM)
    weight_sum = 0.0
    for term in sorted(terms):  # fixed order keeps float sums deterministic
        vec = getTermVec(term, resources)
        if vec is None:
            continue
        weight = getTFIDF(term, terms, resources)
        total += weight * vec
        weight_sum += weight
    return total / weight_sum if weight_sum else total


def embedDocs(documents, resources):
    """Return one L2-normalised embedding per document, shape [n_docs, 300].

    Subtracts resources['mean_embedding'] before normalising (spreads out cosines
    so tau is easier to tune). All-OOV documents stay zero: give each its own cluster.
    """
    embeddings = np.zeros((len(documents), EMBED_DIM))
    for i, document in enumerate(documents):
        raw = rawDocVec(document, resources)
        if not raw.any():
            continue
        centred = raw - resources['mean_embedding']
        norm = np.linalg.norm(centred)
        if norm > 0:
            embeddings[i] = centred / norm
    return embeddings


KMEANS_RESTARTS = 10
KMEANS_MAX_ITER = 100


def _normalise_rows(matrix):
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return np.divide(matrix, norms, out=np.zeros_like(matrix), where=norms > 0)


def _kmeanspp_init(X, k, rng):
    """Seeded k-means++ on cosine distance (1 - cos)."""
    chosen = [int(rng.integers(len(X)))]
    for _ in range(1, k):
        dist = np.clip(1 - (X @ X[chosen].T).max(axis=1), 0, None)
        dist[chosen] = 0
        if dist.sum() > 0:
            p = dist / dist.sum()
        else:  # remaining points duplicate a centre: pick any unchosen one
            p = np.ones(len(X))
            p[chosen] = 0
            p /= p.sum()
        chosen.append(int(rng.choice(len(X), p=p)))
    return X[chosen].copy()


def sphericalKMeans(X, k, rng):
    """One spherical k-means run on unit rows X. Returns (labels, centroids, objective)."""
    centroids = _kmeanspp_init(X, k, rng)
    labels = None
    for _ in range(KMEANS_MAX_ITER):
        sims = X @ centroids.T
        new_labels = sims.argmax(axis=1)
        for c in range(k):  # empty cluster: take the worst-fit point of a larger cluster
            if not (new_labels == c).any():
                fit = sims[np.arange(len(X)), new_labels]
                sizes = np.bincount(new_labels, minlength=k)
                fit[sizes[new_labels] < 2] = np.inf
                new_labels[int(fit.argmin())] = c
        if labels is not None and np.array_equal(new_labels, labels):
            break
        labels = new_labels
        sums = np.stack([X[labels == c].sum(axis=0) for c in range(k)])
        fresh = _normalise_rows(sums)
        zero = ~fresh.any(axis=1)  # members cancel out: keep a member as centre
        for c in np.flatnonzero(zero):
            fresh[c] = X[np.flatnonzero(labels == c)[0]]
        centroids = fresh
    objective = float((X * centroids[labels]).sum())
    return labels, centroids, objective


def clusterDocs(embeddings, settings):
    """Return clusters as lists of document indices; every document in exactly one.

    k-sweep: smallest k whose best (by objective) spherical k-means run gives every
    doc cosine >= similarity_threshold with its centroid. k = n is singletons
    (= MADAM-RAG); max_clusters caps k. All-zero (OOV) rows are extra singletons.
    """
    n = len(embeddings)
    if n == 0:
        return []
    embedded = np.flatnonzero(np.asarray(embeddings).any(axis=1))
    singletons = [[int(i)] for i in np.flatnonzero(~np.asarray(embeddings).any(axis=1))]
    X = np.asarray(embeddings, dtype=np.float64)[embedded]
    m = len(X)
    tau = settings['similarity_threshold']
    max_k = min(m, settings.get('max_clusters') or m)
    rng = np.random.default_rng(settings.get('seed', 0))
    labels = np.arange(m)  # singletons if the sweep is empty (m == 0)
    for k in range(1, max_k + 1):
        if k == m:
            labels = np.arange(m)
            break
        labels, centroids, _ = max(
            (sphericalKMeans(X, k, rng) for _ in range(KMEANS_RESTARTS)),
            key=lambda run: run[2])
        if (X * centroids[labels]).sum(axis=1).min() >= tau - 1e-9:
            break
    groups = {}
    for local, label in enumerate(labels):
        groups.setdefault(int(label), []).append(int(embedded[local]))
    clusters = list(groups.values()) + singletons
    return sorted((sorted(c) for c in clusters), key=lambda c: c[0])


def clusterToString(documents, cluster):
    """Render one cluster's documents as a single evidence string."""
    return '\n\n'.join(f'Document {i + 1}: {render_document(documents[j])}'
                       for i, j in enumerate(cluster))


def run_cluster_debate(example, backend, num_rounds, resources):
    """Run one query's debate with one agent per cluster.

    Must return: 'prediction' (text with 'All Correct Answers: [...]'), 'calls'
    (all backend calls), 'rounds', 'converged', 'num_agents', 'clusters'.
    """
	# get document vectors for all docs
    docVectors = embedDocs(example['documents'], resources)

	# get set of clusters based on document vectors
	# iteratively try larger numbers of clusters (k = 1, 2, 3, …) with spherical k-means and stop at the first k where every document's cosine similarity to its cluster centroid is above some threshold
    clusters = clusterDocs(docVectors, resources['settings'])

	# compile data in each cluster into evidence for a single agent to review
    evidence = [clusterToString(example['documents'], c) for c in clusters]

    # run MADAM-RAG with one agent per evidence string
	# use the same agents prompts and settings as typical MADAM RAG for now

    raise NotImplementedError('run_cluster_debate')


def run_cluster_batch(examples, backend, num_rounds, resources):
    """Yield (example, result) for a batch, GPU-batched like MADAM-RAG."""
    def debate(example, queued_backend, rounds):
        return run_cluster_debate(example, queued_backend, rounds, resources)
    return run_original_batch(examples, backend, num_rounds, debate=debate)


if __name__ == '__main__':
    from baselines.run import main
    main(default_baseline='clustered_madam_rag')
