"""Cluster-based MADAM-RAG: one debate agent per cluster of similar documents.

Our third approach focuses on reducing token usage when MADAM-RAG-style debate
occurs by clustering retrieved documents by similarity and assigning a single
agent to each cluster. After document retrieval, we create an embedding for each
document. The document embeddings are the TF-IDF weighted mean of its term
vectors. We retrieve term vectors from static Word2Vec embeddings (IN vectors of
GoogleNews-vectors-negative300.bin). Motivated by WinnowRAG, we use average-linkage
agglomerative clustering on the document embeddings, merging the most similar
clusters until their mean pairwise cosine similarity falls below a tunable
threshold tau. Rather than assign each document its own agent, we route each set
of clustered documents to its own debate agent. We intend for each agent to act
as an internal investigator or debater for its cluster topic, thereby relying on
a combination of intra- and inter-agent debating to arrive at an answer. By
dynamically reducing the number of debating agents we expect to reduce token
consumption.

This method is wired into baselines/run.py and baselines/summarize.py.
"""
from collections import Counter
import math
from pathlib import Path
import re
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from baselines.data import render_document  # noqa: E402,F401
from baselines.madam_adapter import run_original_batch, run_original_debate  # noqa: E402

EMBED_DIM = 300  # GoogleNews-vectors-negative300


def load_cluster_resources(settings, documents, word2vec=None):
    """Build one dataset's resources; the result is passed to run_cluster_debate.

    settings: {'similarity_threshold', 'max_clusters', 'word2vec_path', 'seed'}
    (new hyperparameters go in run.py's cluster_settings so the manifest records them).
    documents: every document in the dataset file (not per query); repeated
    passages count each time they occur.
    word2vec: already-loaded vectors to reuse; loaded from word2vec_path if None.
    """
    if word2vec is None:
        path = settings['word2vec_path']
        if not path or not Path(path).is_file():
            raise ValueError(f'Word2Vec file not found: {path!r}; set --word2vec-path '
                             'or CLUSTER_WORD2VEC_PATH')
        from gensim.models import KeyedVectors
        word2vec = KeyedVectors.load_word2vec_format(path, binary=True)
    if word2vec.vector_size != EMBED_DIM:
        raise ValueError(f'Expected {EMBED_DIM}-dimensional vectors, '
                         f'got {word2vec.vector_size}')

    doc_freq = Counter()
    for document in documents:
        doc_freq.update(set(tokenize(document)))
    resources = {'word2vec': word2vec, 'doc_freq': doc_freq,
                 'num_docs': len(documents), 'settings': settings}

    total = np.zeros(EMBED_DIM)
    embedded = 0
    for document in documents:
        vector = rawDocVec(document, resources)
        if vector.any():
            total += vector
            embedded += 1
    if not embedded:
        raise ValueError('No document has a nonzero embedding')
    resources['mean_embedding'] = total / embedded
    return resources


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


def clusterDocs(embeddings, settings):
    """Return clusters as lists of document indices; every document in exactly one.

    Average-linkage agglomerative clustering on cosine similarity: repeatedly merge
    the two most similar clusters until the best pair's mean pairwise similarity is
    below similarity_threshold. max_clusters caps the cluster count (merging
    continues past the threshold to meet it). All-zero (OOV) rows stay singletons.
    """
    embeddings = np.asarray(embeddings, dtype=np.float64)
    if len(embeddings) == 0:
        return []
    has_vector = embeddings.any(axis=1)
    embedded = np.flatnonzero(has_vector)
    singletons = [[int(i)] for i in np.flatnonzero(~has_vector)]
    X = embeddings[embedded]
    tau = settings['similarity_threshold']
    max_clusters = settings.get('max_clusters') or len(X)
    groups = [[i] for i in range(len(X))]
    sums = [X[i].copy() for i in range(len(X))]
    while len(groups) > 1:
        best, pair = -np.inf, None
        for i in range(len(groups)):
            for j in range(i + 1, len(groups)):
                sim = sums[i] @ sums[j] / (len(groups[i]) * len(groups[j]))
                if sim > best:
                    best, pair = sim, (i, j)
        if best < tau - 1e-9 and len(groups) <= max_clusters:
            break
        i, j = pair
        groups[i] += groups[j]
        sums[i] = sums[i] + sums[j]
        del groups[j], sums[j]
    clusters = [[int(embedded[local]) for local in group] for group in groups] + singletons
    return sorted((sorted(c) for c in clusters), key=lambda c: c[0])


def clusterToString(documents, cluster):
    """Render one cluster's documents as a single evidence string."""
    if len(cluster) == 1:
        return render_document(documents[cluster[0]])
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
	# agglomerative clustering on the document vectors
    clusters = clusterDocs(docVectors, resources['settings'])

	# compile data in each cluster into evidence for a single agent to review
    evidence = [clusterToString(example['documents'], c) for c in clusters]

    # run MADAM-RAG with one agent per evidence string
	# use the same agents prompts and settings as typical MADAM RAG for now
    cluster_documents = [{'title': '', 'text': text} for text in evidence]
    result = run_original_debate({**example, 'documents': cluster_documents},
                                 backend, num_rounds)
    return {**result, 'num_agents': len(clusters), 'clusters': clusters}


def run_cluster_batch(examples, backend, num_rounds, resources):
    """Yield (example, result) for a batch, GPU-batched like MADAM-RAG."""
    def debate(example, queued_backend, rounds):
        return run_cluster_debate(example, queued_backend, rounds, resources)
    return run_original_batch(examples, backend, num_rounds, debate=debate)


if __name__ == '__main__':
    from baselines.run import main
    main(default_baseline='clustered_madam_rag')
