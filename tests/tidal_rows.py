"""Two DNV-ST-0164-style rows on the placeholder site file, for tests that need tidal cases
without a design standards checkout: ``rated`` (1.2 at U_r, operating sea) and ``parked``
(6.2, 50-year current with the 5-year sea)."""

from __future__ import annotations

from tidalshell.loads.tidal import DesignLoadCase, read_site_file, template_cases

ROWS = (
    {"id": "1.2", "situation": "power production", "limit_state": ["ULS"],
     "current": ["U_r"], "waves": "irregular sea; Hs = W_out"},
    {"id": "6.2", "situation": "parked", "limit_state": ["ULS"],
     "current": "U_10_hub = U_10_50yr", "waves": "irregular sea; Hs_5yr"},
)


def tidal_cases() -> dict[str, DesignLoadCase]:
    cases, missing = template_cases(ROWS, read_site_file())
    assert not missing
    named = dict(zip(("rated", "parked"), cases, strict=True))
    assert named["rated"].name == "1.2_U_r" and named["parked"].name == "6.2_U_10_50yr"
    return named
