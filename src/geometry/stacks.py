"""Real laminate stacks on the kernel shell (plan step T6, decision D4).

The kernel blade takes one thickness law per wall kind. That law places the
nodes: every skin node, caps included, stays on one skin mid-surface. It is
not the laminate gauge. Each partition's PCOMP is the ply stack that covers
it — a parametric layup, or the windIO layers whose arc band contains the
partition — as a step, with no ramp and no trailing-edge truncation. A cap's
eccentricity is half its own plies; the deck writes that as PCOMP ``Z0`` with
``offset = eccentricity / thickness``. Bond and core are not walls.
"""

from __future__ import annotations

import re
from dataclasses import replace
from typing import Any

import numpy as np

from ..composite.materials import LayupLibrary, Ply
from ..params import StructureParams

_SAMPLES = (0.05, 0.25, 0.50, 0.75, 0.95)


def layup_name(surface: str, partition: str, structure: StructureParams) -> str:
    """The layup book entry for one kernel partition."""
    if surface in ("tip_closure", "skin") and "spar_cap" not in partition:
        return structure.skin_layup
    if "spar_cap" in partition:
        side = "suction" if "suction" in partition else "pressure"
        caps = [c for c in structure.caps if c.side == side]
        return caps[0].layup if caps else "spar_cap"
    if surface == "web":
        match = re.search(r"shear_web_(\d+)$", partition)
        webs = structure.webs
        if match and webs:
            return webs[min(int(match.group(1)), len(webs) - 1)].layup
        return webs[0].layup if webs else "web"
    if surface == "rib":
        for rib in structure.ribs:
            if rib.name == partition:
                return rib.layup
        return structure.ribs[0].layup if structure.ribs else "rib"
    return structure.skin_layup


class ParametricStacks:
    """One layup per wall kind, the ply stack at ``z`` (outer face first)."""

    def __init__(self, library: LayupLibrary, structure: StructureParams) -> None:
        self.library = library
        self.structure = structure

    def plies(self, surface: str, partition: str, z: float) -> tuple[Ply, ...]:
        return self.library.layup(layup_name(surface, partition, self.structure)).plies_at(
            float(z))

    def thickness_of(self, blade: Any, cut: Any, wall: Any) -> float:
        z = float(cut.z)
        kind = str(wall.kind)
        if kind == "cap":
            total = _sum(self.plies("skin", str(wall.label), z))
            skin = _sum(self.plies("skin", "skin", z))
            return total - skin
        if kind == "web":
            return _sum(self.plies("web", str(wall.label), z))
        return _sum(self.plies("skin", str(wall.label), z))


class WindioStacks:
    """windIO layers as a step stack on the partition that contains them.

    Layers are outer face first, in file order. A layer counts in full where
    its arc band contains the partition and not at all outside it. The skin
    mid-surface is the ubiquitous shell (layers that cover the whole loop);
    a cap or a local build-up does not move the nodes.

    ``cap_names`` is the set the kernel accepted (``cap_id="between_webs"``).
    A layer is not a cap because its name contains the word cap.
    """

    def __init__(self, blade_io: Any, cap_names: set[str]) -> None:
        self.w = blade_io
        self.cap_names = set(cap_names)

    #: set by :func:`install_stacks` once the kernel blade exists
    blade: Any = None

    def plies(self, surface: str, partition: str, z: float) -> tuple[Ply, ...]:
        return _plies_at_partition(self, surface, partition, z)

    def thickness_of(self, blade: Any, cut: Any, wall: Any) -> float:
        s = float(self.w.s(cut.z))
        kind = str(wall.kind)
        if kind == "web":
            t = _sum(_web_plies(self.w, _web_matching(self.w, blade, cut, wall), s))
            return t if t > 0.0 else float(wall.thickness)
        u = _arc_of_wall(blade, cut, wall)
        if u is None:
            return float(wall.thickness)
        which = "cap" if kind == "cap" else "skin"
        t = _sum(_shell_plies(self.w, s, which=which, arc=u, cap_names=self.cap_names))
        return t if t > 0.0 else float(wall.thickness)


def install_stacks(blade: Any, book: ParametricStacks | WindioStacks) -> Any:
    """Report each wall's real stack on ``blade.section_at`` (points unchanged)."""
    if isinstance(book, WindioStacks):
        book.blade = blade
    original = blade.section_at

    def section_at(z: float, _orig: Any = original) -> Any:
        cut = _orig(z)
        walls = tuple(replace(wall, thickness=float(book.thickness_of(blade, cut, wall)))
                      for wall in cut.walls)
        return replace(cut, walls=walls)

    blade.section_at = section_at
    blade.partition_stacks = book
    return blade


def reference_gauges(w: Any, cap_names: set[str]) -> tuple[Any, Any, Any]:
    """Skin, cap and web laws that place the reference surface.

    The skin law is the shell present on the whole loop, so the nodes sit on
    that skin's mid-surface. The cap and web laws are the thickest stack of
    that kind, which is enough for the kernel to build the walls; the
    partition stacks then replace them. ``cap_names`` is the kernel's set.
    """
    grid = _span_grid(w)
    names = set(cap_names)

    def skin(z: float) -> float:
        return _at(w, grid, z, lambda s: _sum(
            _shell_plies(w, s, which="skin", ubiquitous=True, cap_names=names)))

    def cap(z: float) -> float:
        return _at(w, grid, z, lambda s: _thickest_cap(w, s, names))

    def web(z: float) -> float:
        return _at(w, grid, z, lambda s: _thickest_web(w, s))

    return skin, cap, web


# ------------------------------------------------------------------------------- internals
def _sum(plies: tuple[Ply, ...]) -> float:
    return float(sum(p.thickness for p in plies))


def _span_grid(w: Any) -> Any:
    grids = [np.asarray(L.thickness.grid, dtype=np.float64) for L in w.layers]
    return np.unique(np.concatenate(grids)) if grids else np.array([0.0, 1.0])


def _at(w: Any, grid: Any, z: float, fn: Any) -> float:
    """``fn(s)`` along the file's grid, held at the nearest positive sample."""
    s = np.asarray(w.s(w.z(grid)), dtype=np.float64)
    t = np.array([float(fn(float(q))) for q in s], dtype=np.float64)
    live = t > 0.0
    if not live.any():
        return 0.0
    return float(np.interp(float(w.s(z)), s[live], t[live]))


def _layer_t(layer: Any, s: float) -> float:
    if not (float(layer.span[0]) - 1e-9 <= s <= float(layer.span[1]) + 1e-9):
        return 0.0
    return max(float(layer.thickness(s)), 0.0)


def _covers(layer: Any, u: float, s: float) -> bool:
    if _layer_t(layer, s) <= 0.0:
        return False
    a, b = float(layer.start_arc(s)), float(layer.end_arc(s))
    if a <= b:
        return a - 1e-9 <= u <= b + 1e-9
    return u >= a - 1e-9 or u <= b + 1e-9


def _shell_plies(w: Any, s: float, *, which: str, arc: float | None = None,
                 ubiquitous: bool = False, cap_names: set[str] | None = None) -> tuple[Ply, ...]:
    """Non-web layers at span fraction ``s``, outer face first.

    ``which`` is ``skin`` (not a cap), ``cap`` or ``all``. ``ubiquitous`` keeps
    only layers that cover the whole loop. Caps are ``cap_names``, the set the
    kernel accepted.
    """
    names = set() if cap_names is None else cap_names
    out: list[Ply] = []
    for layer in w.layers:
        if layer.web is not None:
            continue
        is_cap = layer.name in names
        if (which == "skin" and is_cap) or (which == "cap" and not is_cap):
            continue
        if ubiquitous:
            if not all(_covers(layer, u, s) for u in _SAMPLES):
                continue
        elif arc is None or not _covers(layer, arc, s):
            continue
        t = _layer_t(layer, s)
        if t > 0.0:
            out.append(Ply(layer.material, t, float(layer.fiber_deg(s))))
    return tuple(out)


def _thickest_cap(w: Any, s: float, cap_names: set[str]) -> float:
    mids = [_band_mid(layer, s) for layer in w.layers
            if layer.name in cap_names and _layer_t(layer, s) > 0.0]
    return max((_sum(_shell_plies(w, s, which="cap", arc=u, cap_names=cap_names))
                for u in mids), default=0.0)


def _band_mid(layer: Any, s: float) -> float:
    a, b = float(layer.start_arc(s)), float(layer.end_arc(s))
    if a <= b:
        return 0.5 * (a + b)
    mid = 0.5 * (a + b + 1.0)
    return mid - 1.0 if mid > 1.0 else mid


def _thickest_web(w: Any, s: float) -> float:
    names = {layer.web for layer in w.layers if layer.web}
    return max((_sum(_web_plies(w, name, s)) for name in names), default=0.0)


def _web_plies(w: Any, name: str | None, s: float) -> tuple[Ply, ...]:
    if not name:
        return ()
    return tuple(Ply(layer.material, t, float(layer.fiber_deg(s)))
                 for layer in w.layers if layer.web == name
                 if (t := _layer_t(layer, s)) > 0.0)


def _web_name(w: Any, blade: Any, partition: str, z: float) -> str | None:
    """``shear_web_N`` follows the kernel: webs in chord-fraction order."""
    if not w.webs:
        return None
    match = re.search(r"(\d+)$", partition)
    i = int(match.group(1)) if match else 0
    ordered = _webs_in_chord_order(w, blade, z)
    return ordered[min(i, len(ordered) - 1)].name


def _webs_in_chord_order(w: Any, blade: Any, z: float) -> tuple[Any, ...]:
    from implicit_geometry_kernel.blade.windio_arc import section_arc_map

    arc = section_arc_map(blade)
    s = float(w.s(z))

    def station(web: Any) -> float:
        a = arc(z, float(web.start_arc(s)))[0]
        b = arc(z, float(web.end_arc(s)))[0]
        return 0.5 * (float(a) + float(b))

    return tuple(sorted(w.webs, key=station))


def _web_matching(w: Any, blade: Any, cut: Any, wall: Any) -> str | None:
    """The file web whose chord station is nearest this wall."""
    from implicit_geometry_kernel.blade.windio_arc import section_arc_map

    if not w.webs:
        return None
    z = float(cut.z)
    frac = _chord_fraction(blade, z, _mid_xy(wall))
    arc = section_arc_map(blade)
    best, best_d = w.webs[0].name, 1e9
    for web in w.webs:
        feet = [arc(z, float(web.start_arc(w.s(z))))[0], arc(z, float(web.end_arc(w.s(z))))[0]]
        d = abs(frac - 0.5 * (feet[0] + feet[1]))
        if d < best_d:
            best, best_d = web.name, d
    return str(best)


def _arc_of_wall(blade: Any, cut: Any, wall: Any) -> float | None:
    """Arc fraction of the wall's midpoint on the outer mould line.

    The placed loop starts at the suction trailing edge, as windIO's arc does,
    and a rigid placement does not change arc length.
    """
    xy = _mid_xy(wall)
    if xy is None:
        return None
    oml = np.asarray(blade.oml_polyline(float(cut.z)), dtype=np.float64)[:, :2]
    if len(oml) < 2:
        return None
    if np.allclose(oml[0], oml[-1]):
        oml = oml[:-1]
    best_i, best_t, best_d = 0, 0.0, np.inf
    for i in range(len(oml)):
        a, b = oml[i], oml[(i + 1) % len(oml)]
        ab = b - a
        length = float(ab @ ab)
        if length < 1e-30:
            t, d = 0.0, float(np.linalg.norm(xy - a))
        else:
            t = float(np.clip(((xy - a) @ ab) / length, 0.0, 1.0))
            d = float(np.linalg.norm(xy - (a + t * ab)))
        if d < best_d:
            best_i, best_t, best_d = i, t, d
    seg = np.linalg.norm(np.diff(np.vstack([oml, oml[:1]]), axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    total = float(cum[-1])
    if total <= 0.0:
        return None
    return float((cum[best_i] + best_t * seg[best_i]) / total)


def _mid_xy(wall: Any) -> Any:
    pts = np.asarray(wall.points, dtype=np.float64)
    if len(pts) == 0:
        return None
    return pts[:, :2].mean(axis=0)


def _chord_fraction(blade: Any, z: float, xy: Any) -> float:
    if xy is None:
        return 0.5
    chord, twist, pitch, offset, _surf = blade.interpolate(z)
    if hasattr(blade, "_placement_twist"):
        placed = float(blade._placement_twist(twist))
    else:
        placed = float(twist)
    c, s = np.cos(np.radians(placed)), np.sin(np.radians(placed))
    dx, dy = float(xy[0] - offset[0]), float(xy[1] - offset[1])
    local_x = c * dx - s * dy
    return float(local_x / chord + pitch)


def _plies_at_partition(book: WindioStacks, surface: str, partition: str,
                        z: float) -> tuple[Ply, ...]:
    s = float(book.w.s(z))
    if surface == "web":
        return _web_plies(book.w, _web_name(book.w, book.blade, partition, z), s)
    if surface == "tip_closure":
        return _shell_plies(book.w, s, which="skin", ubiquitous=True, cap_names=book.cap_names)
    blade = book.blade
    cut = blade.section_at(z)
    wall = next((w for w in cut.walls if str(w.label) == partition), None)
    if wall is None:
        wall = next((w for w in cut.walls if partition.startswith(str(w.label))), None)
    u = _arc_of_wall(blade, cut, wall) if wall is not None else 0.5
    which = "all" if "spar_cap" in partition else "skin"
    return _shell_plies(book.w, s, which=which, arc=None if u is None else u,
                        cap_names=book.cap_names)
