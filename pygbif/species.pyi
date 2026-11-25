"""Describe the species request fields used by the preprocessing scripts."""

from typing import TypedDict

_Usage = TypedDict(
    "_Usage",
    {"status": str, "canonicalName": str | None, "rank": str},
    total=False,
)
_Diagnostics = TypedDict("_Diagnostics", {"matchType": str}, total=False)
_Lineage = TypedDict("_Lineage", {"rank": str, "name": str}, total=False)

BackboneResponse = TypedDict(
    "BackboneResponse",
    {
        "usage": _Usage | None,
        "acceptedUsage": _Usage | None,
        "diagnostics": _Diagnostics | None,
        "classification": list[_Lineage] | None,
    },
    total=False,
)

def name_backbone(
    scientificName: str,
    *,
    kingdom: str,
    strict: bool = ...,
    checklistKey: str = ...,
    timeout: float | tuple[float, float] = ...,
) -> BackboneResponse: ...
def name_usage(key: int) -> dict[str, object]: ...
