"""Extractor registry — returns the correct extractor for a given strategy."""

from typing import Optional
from .base import BaseExtractor, ExtractedKnowledge
from .summary import SummaryExtractor
from .section import SectionExtractor
from .atomic import AtomicExtractor
from .hierarchical import HierarchicalExtractor
from .qa import QAExtractor

_STRATEGIES = {
    "summary": SummaryExtractor,
    "section": SectionExtractor,
    "atomic": AtomicExtractor,
    "hierarchical": HierarchicalExtractor,
    "qa": QAExtractor,
}


def get_extractor(strategy: str, llm=None) -> Optional[BaseExtractor]:
    """Return an extractor instance for the given strategy name."""
    cls = _STRATEGIES.get(strategy)
    if cls is None:
        return None
    return cls(llm=llm)


def available_strategies() -> list:
    """Return list of available strategy names."""
    return list(_STRATEGIES.keys())
