"""Document ingestion pipeline — upload, parse, extract, create notes."""

from .parsers import get_parser, parse_file
from .extractors import get_extractor, available_strategies
