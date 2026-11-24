from typing import TypedDict

Usage = TypedDict(
    "Usage",
    {
        "canonicalName": str | None,
        "rank": str,
        "status": str,
        "taxonomicStatus": str,
        "key": int | str,
        "usageKey": int | str,
        "speciesKey": int | str,
        "acceptedKey": int | str,
        "acceptedUsageKey": int | str,
        "synonym": bool,
    },
    total=False,
)
LineageNode = TypedDict("LineageNode", {"rank": str, "name": str}, total=False)
Diagnostics = TypedDict("Diagnostics", {"matchType": str}, total=False)
BackboneResponse = TypedDict(
    "BackboneResponse",
    {
        "usage": Usage | None,
        "acceptedUsage": Usage | None,
        "diagnostics": Diagnostics | None,
        "classification": list[LineageNode] | None,
        # Legacy responses put taxon details at the top level.
        "rank": str,
        "status": str,
        "taxonomicStatus": str,
        "key": int | str,
        "usageKey": int | str,
        "acceptedKey": int | str,
        "acceptedUsageKey": int | str,
        "synonym": bool,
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
def name_usage(key: int) -> Usage: ...
