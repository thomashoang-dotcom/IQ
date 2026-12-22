"""Bounded-memory attribute graph and literal evidence for wide catalogs.

The graph embeds sampled *catalog measurements*, never a hidden user's utility.
Its sparse neighbours approximate absolute feature correlation.  They are not
causal relationships or preference weights.  Only a bounded set of grounded
facts and recent observed answers enters the language-model packet.
"""
from __future__ import annotations

import re
import time
from typing import Any

import numpy as np


_NUMBER = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"


def _integer(value: Any, name: str, minimum: int = 1) -> int:
    if isinstance(value, (bool, np.bool_)) or int(value) != value or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


class ScaleGraphContext:
    """Sparse Leiden, ego retrieval and exact paragraph evidence at large d.

    Building uses O(sample_rows*d + embedding_dim*d + neighbours*d) storage.
    Neighbour scores are formed only for a small query block, never a d-by-d
    matrix.  Attribute embeddings are numerical sketches, not language-model
    embeddings.  All catalog rows remain available to the numerical learner;
    retrieval limits only the language-model context.
    """

    def __init__(self, catalog, seed=42, sample_rows=128, embedding_dim=16,
                 neighbors=6, max_context_attributes=8):
        started = time.perf_counter()
        self.catalog = catalog
        self.seed = _integer(seed, 'seed', 0)
        sample_rows = _integer(sample_rows, 'sample_rows')
        embedding_dim = _integer(embedding_dim, 'embedding_dim')
        neighbors = _integer(neighbors, 'neighbors')
        self.max_context_attributes = _integer(max_context_attributes, 'max_context_attributes')
        shape = getattr(catalog.X, 'shape', ())
        if len(shape) != 2 or shape[0] < 2 or shape[1] < 1:
            raise ValueError('ScaleGraphContext requires a nonempty catalog with at least two rows')
        self.n, self.d = map(int, shape)
        self.names = list(catalog.names if hasattr(catalog, 'names') else catalog.attribute_names)
        if len(self.names) != self.d or len(set(self.names)) != self.d:
            raise ValueError('Catalog attribute names must be unique and match its width')
        self.k_hop = 2
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, 8211]))
        indices = np.sort(rng.choice(self.n, size=min(sample_rows, self.n), replace=False))
        sampled = np.array(catalog.X[indices, :], dtype=np.float64, copy=True)
        if not np.isfinite(sampled).all():
            raise ValueError('Sampled catalog measurements must be finite')
        sampled -= sampled.mean(axis=0)
        norms = np.linalg.norm(sampled, axis=0)
        sampled /= np.maximum(norms, 1e-15)
        projection = rng.normal(size=(len(indices), embedding_dim)) / np.sqrt(embedding_dim)
        self.embeddings = sampled.T @ projection
        self.embeddings /= np.maximum(np.linalg.norm(self.embeddings, axis=1, keepdims=True), 1e-15)
        self.sampled_rows = indices
        self.adjacency = [set() for _ in range(self.d)]
        edge_weights = {}
        # B*d storage is bounded by sample_rows*d; no dense correlation matrix.
        query_block = min(64, len(indices))
        self.max_neighbor_block_elements = 0
        k = min(neighbors, self.d - 1)
        if k:
            for start in range(0, self.d, query_block):
                stop = min(self.d, start + query_block)
                scores = np.abs(self.embeddings[start:stop] @ self.embeddings.T)
                self.max_neighbor_block_elements = max(self.max_neighbor_block_elements, scores.size)
                scores[np.arange(stop - start), np.arange(start, stop)] = -np.inf
                nearest = np.argpartition(scores, -k, axis=1)[:, -k:]
                for local, candidates in enumerate(nearest):
                    a = start + local
                    order = sorted(candidates.tolist(), key=lambda b: (-scores[local, b], b))
                    for b in order:
                        strength = float(np.clip(scores[local, b], 0., 1.))
                        if strength <= 1e-12:
                            continue
                        edge = (min(a, b), max(a, b))
                        edge_weights[edge] = max(edge_weights.get(edge, 0.), strength)
                        self.adjacency[a].add(b)
                        self.adjacency[b].add(a)
        edges = sorted(edge_weights)
        self.graph_error = None
        try:
            import igraph as ig
            import leidenalg
            graph = ig.Graph(n=self.d, edges=edges, directed=False)
            if edges:
                partition = leidenalg.find_partition(
                    graph, leidenalg.RBConfigurationVertexPartition,
                    weights=[edge_weights[edge] for edge in edges], seed=self.seed)
                self.communities = [sorted(map(int, members)) for members in partition]
            else:
                self.communities = [[i] for i in range(self.d)]
            self.community_backend = 'leidenalg.RBConfigurationVertexPartition'
        except ImportError as error:
            self.graph_error = str(error)
            seen = set()
            self.communities = []
            for i in range(self.d):
                if i in seen:
                    continue
                members = self._ego({i}, self.d)
                seen.update(members)
                self.communities.append(sorted(members))
            self.community_backend = 'connected_components_fallback_not_Leiden'
        self.membership = {attribute: community for community, members in enumerate(self.communities)
                           for attribute in members}
        self.graph_metadata = {
            'nodes': self.d, 'edges': len(edges), 'communities': len(self.communities),
            'community_backend': self.community_backend, 'fallback_reason': self.graph_error,
            'sampled_tuple_count': len(indices), 'embedding_dimension': embedding_dim,
            'embedding_backend': 'sampled numerical attribute random projection',
            'neighbor_backend': 'blocked absolute cosine top-k; no dense d-by-d matrix',
            'neighbor_query_block_rows': query_block,
            'largest_neighbor_score_block_elements': self.max_neighbor_block_elements,
            'requested_neighbors': neighbors, 'k_hop': self.k_hop,
            'relation_semantics': 'approximate absolute catalog feature correlation; not causality or user importance',
            'full_document_embedding': False,
            'build_seconds': time.perf_counter() - started,
        }

    def _ego(self, centers, hops=None):
        visited = set(map(int, centers))
        frontier = set(visited)
        for _ in range(self.k_hop if hops is None else int(hops)):
            following = set()
            for i in frontier:
                following.update(self.adjacency[i])
            frontier = following - visited
            visited.update(frontier)
            if not frontier:
                break
        return visited

    @staticmethod
    def _history(history):
        recent = []
        for entry in list(history)[-4:]:
            if not isinstance(entry, dict):
                continue
            question = entry.get('question', {})
            response = entry.get('response', '')
            if isinstance(response, dict):
                text = response.get('text', '')
                choice = response.get('choice')
            else:
                text, choice = response, entry.get('choice')
            pair = entry.get('pair', question.get('pair') if isinstance(question, dict) else None)
            if isinstance(pair, (tuple, list, np.ndarray)) and len(pair) == 2:
                pair = [int(value) for value in pair]
            else:
                pair = None
            round_number = entry.get('round')
            if isinstance(round_number, (int, np.integer)):
                round_number = int(round_number)
            else:
                round_number = None
            recent.append({'round': round_number, 'pair': pair,
                           'choice': int(choice) if isinstance(choice, (int, np.integer)) and choice in (-1, 0, 1) else None,
                           'response': str(text)[:160]})
        return recent

    def packet(self, estimate, uncertainty, history, pair, remaining):
        """Return <=8 selected attribute facts from two actual paragraph records."""
        if len(pair) != 2:
            raise ValueError('A question requires exactly two tuple indices')
        i, j = map(int, pair)
        if i == j or min(i, j) < 0 or max(i, j) >= self.n:
            raise ValueError('Question pair must contain two distinct catalog indices')
        remaining = _integer(remaining, 'remaining questions', 0)
        estimate = np.asarray(estimate, dtype=float).reshape(-1)
        if not estimate.size or estimate.size % self.d or not np.isfinite(estimate).all():
            raise ValueError('Estimate must contain finite attribute-major power coefficients')
        atoms = estimate.size // self.d
        mass = estimate.reshape(self.d, atoms).sum(axis=1)
        uncertain = np.asarray(uncertainty, dtype=float)
        if uncertain.ndim != 1 or not np.isfinite(uncertain).all() or np.any(uncertain < 0):
            raise ValueError('Provide finite nonnegative standard deviations, not a dense covariance matrix')
        if uncertain.size == estimate.size:
            spread = np.sqrt((uncertain.reshape(self.d, atoms) ** 2).sum(axis=1))
        elif uncertain.size == self.d:
            spread = uncertain
        else:
            raise ValueError('Uncertainty must match coefficients or attributes')
        left = np.asarray(self.catalog.X[i], dtype=float)
        right = np.asarray(self.catalog.X[j], dtype=float)
        difference = np.abs(left - right)
        relevance = difference * (np.maximum(mass, 0.) + spread + 1e-12)
        centers = set(np.argsort(-relevance, kind='stable')[:min(3, self.d)].tolist())
        ego = self._ego(centers)
        selected_communities = sorted({self.membership[a] for a in centers})
        expansion, representatives, community_context = set(), [], []
        for community in selected_communities:
            members = sorted(self.communities[community], key=lambda a: (-relevance[a], a))
            representatives.append(members[0])
            expansion.update(members[:2])
            community_context.append({'community_id': community,
                                      'retrieved_attribute_names': [self.names[a] for a in members[:2]]})
        ordered = representatives + sorted(ego | expansion, key=lambda a: (-relevance[a], a))
        relevant = list(dict.fromkeys(ordered))[:min(self.max_context_attributes, self.d)]
        alternatives = '|'.join(re.escape(self.names[a]) for a in relevant)
        pattern = re.compile(rf'(?<!\w)(?P<name>{alternatives})(?!\w)\s*[:=]\s*(?P<number>{_NUMBER})')
        evidence = []
        for item in (i, j):
            paragraph = self.catalog.read_paragraph(item)
            facts_by_name = {}
            for match in pattern.finditer(paragraph):
                name = match['name']
                if name in facts_by_name:
                    raise ValueError('Source paragraph repeats a selected attribute value')
                facts_by_name[name] = {'attribute': name, 'value': float(match['number']),
                                      'source': match.group(0), 'span': [match.start(), match.end()]}
            facts = []
            for attribute in relevant:
                name = self.names[attribute]
                fact = facts_by_name.get(name)
                if fact is None or fact['value'] != float(self.catalog.X[item, attribute]):
                    raise ValueError('Selected numerical evidence does not match its source paragraph')
                facts.append({**fact, 'agrees_with_catalog': True})
            evidence.append({'item_index': item, 'item_id': f'T{item}',
                             'source_document_id': item, 'facts': facts,
                             'document_excerpt': paragraph[:256]})
        logits = np.array([np.sum(difference * np.maximum(mass, 0.)),
                           np.sum(difference * spread), 1.], dtype=float)
        routes = np.exp(logits - logits.max()); routes /= routes.sum()
        experts = [{'expert': name, 'weight': float(weight)} for name, weight in zip(
            ('numerical_tradeoff', 'coefficient_uncertainty', 'textual_evidence'), routes)]
        return {
            'pair': [i, j], 'remaining_questions': remaining,
            'estimated_attribute_masses': {self.names[a]: float(mass[a]) for a in relevant},
            'attribute_uncertainty': {self.names[a]: float(spread[a]) for a in relevant},
            'relevant_attributes': [self.names[a] for a in relevant],
            'retrieval': {**self.graph_metadata, 'ego_nodes_retrieved': len(ego),
                          'community_expansion_nodes': len(expansion - ego),
                          'selected_communities': community_context,
                          'context_attribute_limit': self.max_context_attributes},
            'evidence': evidence, 'history': self._history(history), 'expert_routes': experts,
            'mixture_implementation': 'explicit soft-gated measurement/uncertainty/literal-evidence specialists',
            'constraint_boundary': 'Catalog relationships and model estimates are not confirmed preferences.',
        }
