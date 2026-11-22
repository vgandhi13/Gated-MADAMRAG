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

Wired into baselines/run.py and baselines/summarize.py. TODO: every function
raising NotImplementedError.

Constraints: only question + document title/text may be used (no labels); every
LLM call goes through `backend` so tokens are counted; everything deterministic.
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from baselines.data import render_document  # noqa: E402,F401
from baselines.madam_adapter import PipelineAdapter, run_original_batch  # noqa: E402,F401


def load_cluster_resources(settings):
    """Load shared resources once per run; the result is passed to run_cluster_debate.

    settings: {'similarity_threshold', 'max_clusters', 'word2vec_path', 'seed'}
    (new hyperparameters go in run.py's cluster_settings so the manifest records them).
    """
    # TODO: KeyedVectors.load_word2vec_format(path, binary=True) -- IN vectors
    #   - download ahead of time (nodes are offline); gensim needed in $GATED_ENV
    # TODO: document frequencies over all documents in the dataset file (not per query)
    # TODO: return {'word2vec': ..., 'idf': ..., 'settings': settings}
    raise NotImplementedError('load_cluster_resources')


def getTFIDF(term, document_terms, resources):
    """TF-IDF weight of `term` in one document."""
    # TODO: raw tf * smoothed idf, e.g. log((N + 1) / (df + 1)) + 1
    raise NotImplementedError('getTFIDF')


def getTermVec(term, resources):
    """Word2Vec IN vector for `term`, or None if out of vocabulary."""
    # TODO: case-sensitive lookup: try original casing, then lowercase
    raise NotImplementedError('getTermVec')


def embed_documents(documents, resources):
    """Return one L2-normalised embedding per document, shape [n_docs, 300]."""
    # for each document: tokenise render_document(doc)
    #   TF-IDF weighted mean of its term vectors (skip OOV terms)
    #   all terms OOV -> zero vector; treat as its own cluster
    # subtract the mean embedding over the dataset's documents, then L2-normalise
    #   (spreads out cosine similarities so tau is easier to tune)
    raise NotImplementedError('embed_documents')


def cluster_documents(embeddings, settings):
    """Return clusters as lists of document indices; every document in exactly one."""
    # for k = 1 .. min(n_docs, settings['max_clusters'] or n_docs):
    #   spherical k-means: assign by cosine, re-normalise centroids each step;
    #     seeded k-means++ init, several restarts, keep the best
    #   stop at the first k where every doc has cosine >= settings['similarity_threshold']
    #     with its own centroid (always holds at k = n_docs: singletons = MADAM-RAG)
    # order docs within a cluster, and clusters by first doc, by original index
    raise NotImplementedError('cluster_documents')


def render_cluster(documents, cluster):
    """Render one cluster's documents as a single evidence string."""
    # TODO: 'Document 1: ...\n\nDocument 2: ...' as in StandardRAG/run_standard_rag.py
    raise NotImplementedError('render_cluster')


def run_cluster_debate(example, backend, num_rounds, resources):
    """Run one query's debate with one agent per cluster.

    Must return: 'prediction' (text with 'All Correct Answers: [...]'), 'calls'
    (all backend calls), 'rounds', 'converged', 'num_agents', 'clusters'.
    """
	# get document vectors for all docs
    docVectors = embed_documents(example['documents'], resources)

	# get set of clusters based on document vectors
    clusters = cluster_documents(docVectors, resources['settings'])

	# What this do?
    evidence = [render_cluster(example['documents'], c) for c in clusters]

    # run MADAM-RAG with one agent per evidence string:
    #   Option A: upstream multi_agent_debate unchanged, via PipelineAdapter(backend),
    #     building the result as madam_adapter.run_original_debate does
    #   Option B: copy agent_response here with a multi-document agent prompt; keep
    #     the aggregator prompt (prefix "You are an aggregator") and stopping rule
    #   never edit baselines/MADAMRAG/; raise if final_aggregation is None
    raise NotImplementedError('run_cluster_debate')


def run_cluster_batch(examples, backend, num_rounds, resources):
    """Yield (example, result) for a batch, GPU-batched like MADAM-RAG."""
    def debate(example, queued_backend, rounds):
        return run_cluster_debate(example, queued_backend, rounds, resources)
    return run_original_batch(examples, backend, num_rounds, debate=debate)


if __name__ == '__main__':
    from baselines.run import main
    main(default_baseline='clustered_madam_rag')
