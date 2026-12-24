"""
FINVERSE AI – Financial Knowledge Graph
NetworkX graph representing companies, industries, people, events, metrics, and relationships.
"""
import json
from pathlib import Path
from typing import List, Dict, Any, Optional
import networkx as nx
from loguru import logger
from config import settings


class FinancialKnowledgeGraph:
    """In-memory financial knowledge graph persisted to JSON."""

    def __init__(self, db_path: Optional[str] = None):
        self.graph = nx.DiGraph()
        self.db_path = Path(db_path or settings.kg_db_path)
        self._load_graph()
        if self.graph.number_of_nodes() == 0:
            self._seed_initial_data()

    def _seed_initial_data(self):
        entities = [
            ("AAPL", "company", {"name": "Apple Inc.", "sector": "Technology"}),
            ("MSFT", "company", {"name": "Microsoft Corp.", "sector": "Technology"}),
            ("NVDA", "company", {"name": "NVIDIA Corp.", "sector": "Semiconductors"}),
            ("GOOGL", "company", {"name": "Alphabet Inc.", "sector": "Technology"}),
            ("AMZN", "company", {"name": "Amazon.com Inc.", "sector": "Consumer Cyclical"}),
            ("TSLA", "company", {"name": "Tesla Inc.", "sector": "Automotive"}),
            ("TSMC", "company", {"name": "Taiwan Semiconductor", "sector": "Semiconductors"}),
            ("Technology", "industry", {"name": "Technology"}),
            ("Semiconductors", "industry", {"name": "Semiconductors"}),
            ("Cloud Computing", "industry", {"name": "Cloud Computing"}),
            ("Tim Cook", "person", {"name": "Tim Cook", "role": "CEO"}),
            ("Satya Nadella", "person", {"name": "Satya Nadella", "role": "CEO"}),
            ("Jensen Huang", "person", {"name": "Jensen Huang", "role": "CEO"}),
            ("AI Boom", "event", {"name": "Enterprise AI Capex Cycle"}),
            ("Interest Rates", "metric", {"name": "Fed Funds & Treasury Yields"}),
        ]
        for node_id, etype, attrs in entities:
            self.add_entity(node_id, etype, attrs)

        relations = [
            ("TSMC", "AAPL", "supply_chain"),
            ("TSMC", "NVDA", "supply_chain"),
            ("AAPL", "MSFT", "competition"),
            ("MSFT", "GOOGL", "competition"),
            ("AMZN", "MSFT", "competition"),
            ("AAPL", "Technology", "part_of"),
            ("MSFT", "Cloud Computing", "part_of"),
            ("AMZN", "Cloud Computing", "part_of"),
            ("NVDA", "Semiconductors", "part_of"),
            ("Tim Cook", "AAPL", "leads"),
            ("Satya Nadella", "MSFT", "leads"),
            ("Jensen Huang", "NVDA", "leads"),
            ("AI Boom", "NVDA", "catalyst_for"),
            ("AI Boom", "MSFT", "catalyst_for"),
            ("Interest Rates", "TSLA", "macro_sensitivity"),
        ]
        for src, tgt, rel in relations:
            self.add_relationship(src, tgt, rel)
        self._save_graph()

    def add_entity(self, entity_id: str, entity_type: str, attributes: Optional[Dict[str, Any]] = None):
        key = entity_id.strip()
        attrs = dict(attributes or {})
        attrs.setdefault("name", key)
        attrs["type"] = entity_type
        self.graph.add_node(key, **attrs)

    def add_relationship(self, source: str, target: str, relation: str):
        if source not in self.graph:
            self.add_entity(source, "entity")
        if target not in self.graph:
            self.add_entity(target, "entity")
        self.graph.add_edge(source, target, relation=relation)

    def ingest_company_info(self, ticker: str, info: Dict[str, Any]):
        """Add or enrich a company node and sector/industry links from market data."""
        ticker = ticker.upper()
        name = info.get("name") or ticker
        sector = info.get("sector")
        industry = info.get("industry")

        self.add_entity(ticker, "company", {"name": name, "sector": sector or "Unknown"})
        if sector and sector != "Unknown":
            self.add_entity(sector, "industry", {"name": sector})
            self.add_relationship(ticker, sector, "part_of")
        if industry and industry != "Unknown" and industry != sector:
            self.add_entity(industry, "industry", {"name": industry})
            self.add_relationship(ticker, industry, "operates_in")
        self._save_graph()

    def get_subgraph(self, entities: List[str], depth: int = 1) -> Dict[str, Any]:
        """Get neighborhood subgraph around matching entities."""
        matched = set()
        for ent in entities:
            ent_lower = ent.lower()
            for node, data in self.graph.nodes(data=True):
                if ent_lower == node.lower() or ent_lower in str(data.get("name", "")).lower():
                    matched.add(node)

        if not matched:
            nodes = [{"id": n, **dict(d)} for n, d in list(self.graph.nodes(data=True))[:15]]
            node_ids = {n["id"] for n in nodes}
            edges = [
                {"source": u, "target": v, "relation": d.get("relation", "")}
                for u, v, d in self.graph.edges(data=True)
                if u in node_ids and v in node_ids
            ]
            return {"nodes": nodes, "edges": edges}

        selected = set(matched)
        frontier = set(matched)
        for _ in range(depth):
            next_frontier = set()
            for n in frontier:
                for nbr in list(self.graph.successors(n)) + list(self.graph.predecessors(n)):
                    if nbr not in selected:
                        selected.add(nbr)
                        next_frontier.add(nbr)
            frontier = next_frontier

        nodes = [{"id": n, **dict(self.graph.nodes[n])} for n in selected]
        edges = [
            {"source": u, "target": v, "relation": d.get("relation", "")}
            for u, v, d in self.graph.edges(data=True)
            if u in selected and v in selected
        ]
        return {"nodes": nodes, "edges": edges}

    def get_context_for_entities(self, entities: List[str]) -> str:
        """Render KG relationships as concise readable lines."""
        sub = self.get_subgraph(entities, depth=1)
        if not sub["edges"]:
            return ""
        lines = []
        for edge in sub["edges"][:15]:
            lines.append(f"- {edge['source']} --[{edge['relation']}]--> {edge['target']}")
        return "\n".join(lines)

    def _save_graph(self):
        try:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            data = nx.node_link_data(self.graph)
            self.db_path.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")
        except Exception as e:
            logger.warning(f"Could not save KG: {e}")

    def _load_graph(self):
        if self.db_path.exists():
            try:
                data = json.loads(self.db_path.read_text(encoding="utf-8"))
                self.graph = nx.node_link_graph(data)
            except Exception as e:
                logger.warning(f"Could not load KG ({e}); starting fresh.")
                self.graph = nx.DiGraph()


_kg: Optional[FinancialKnowledgeGraph] = None


def get_knowledge_graph() -> FinancialKnowledgeGraph:
    global _kg
    if _kg is None:
        _kg = FinancialKnowledgeGraph()
    return _kg
