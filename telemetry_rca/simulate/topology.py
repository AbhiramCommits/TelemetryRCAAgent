"""Service graph of the simulated system. An edge points from a caller to what it calls."""

import networkx as nx

EDGES = [
    ("edge-router-1", "core-router-1"),
    ("edge-router-2", "core-router-1"),
    ("core-router-1", "api-gateway"),
    ("api-gateway", "auth-service"),
    ("api-gateway", "search-service"),
    ("api-gateway", "billing-service"),
    ("auth-service", "redis-cache"),
    ("search-service", "postgres-db"),
    ("billing-service", "postgres-db"),
    ("postgres-db", "storage-node"),
    ("redis-cache", "storage-node"),
    ("search-service", "kafka-cluster"),
    ("auth-service", "kafka-cluster"),
]


def build_topology() -> nx.DiGraph:
    return nx.DiGraph(EDGES)


def get_entities() -> list[str]:
    return sorted(build_topology().nodes)
