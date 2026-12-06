"""Addresses: canonical URI strings, `<scheme>://<scope>/<locator>#<anchor>`.

An address is a validated string, not a class: OKF requires `resource` fields
to be URI strings, and addresses are used as keys. The validator gives every
address one canonical form so the same address always compares equal.
"""
import unicodedata
from dataclasses import dataclass
from typing import Annotated
from urllib.parse import quote, unquote, urlsplit

from pydantic import AfterValidator


def canonical_address(value: str) -> str:
    parts = urlsplit(unicodedata.normalize("NFC", value.strip()))
    if not parts.scheme or not parts.netloc:
        raise ValueError(f"address needs <scheme>://<scope>/...: {value!r}")
    path = quote(unicodedata.normalize("NFC", unquote(parts.path)), safe="/")
    frag = quote(unicodedata.normalize("NFC", unquote(parts.fragment)), safe="/")
    return f"{parts.scheme.lower()}://{parts.netloc}{path}" + (f"#{frag}" if frag else "")


Address = Annotated[str, AfterValidator(canonical_address)]


@dataclass(frozen=True)
class AddressParts:
    scheme: str
    scope: str
    locator: str
    anchor: str


def parse_address(address: str) -> AddressParts:
    p = urlsplit(address)
    return AddressParts(p.scheme, p.netloc, unquote(p.path).lstrip("/"), unquote(p.fragment))
