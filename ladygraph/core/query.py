"""The query interface (INTERFACE §8)."""
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

from .address import Address


class Query(BaseModel):
    scope: str
    text: str | None = None
    vector: list[float] | None = None
    seeds: int = 5                          # top-k concepts from the HNSW index
    hops: int = Field(1, ge=0, le=2)        # bounded traversal
    fanout: int = 10                        # per hop: ORDER BY weight LIMIT fanout
    relation_types: list[str] | None = None
    facets: dict[str, list[Any]] = {}       # hard filter, e.g. from a route rule
    access_filter: list[str] | None = None  # labels the Reader cleared; applied before traversal
    resolve: bool = False                   # fetch live content through the Resolver
    now: datetime | None = None             # validity is checked against this; default: now


class Hit(BaseModel):
    address: Address
    score: float
    path: list[str]                         # query -> concept id -> relation type -> address
    evidence_id: str
    context_path: list[str] = []            # the labels of the concept's context, top level first
    access_labels: list[str] = []
    resolution: Literal["confirmed", "moved", "unconfirmed"] | None = None
    content: str | None = None              # only when resolve=True and confirmed or moved
