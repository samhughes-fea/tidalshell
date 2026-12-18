"""Gmsh comparison remesh of the kernel blade (plan step T4).

The production mesh is the kernel's own shell. This remesher discretises the
same geometry — the shell graph, its partition edges and the forced stations —
at a chosen element size, and returns the same ``PartitionedShellMesh`` the
production path hands to the property writer. Gmsh builds the surfaces and the
elements. The in-tree station-network mesher is a separate stack.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ..core.interfaces import PartitionedShellMesh
from ..core.types import FloatArray
from .kernel import KernelShellGeometry

_Row = tuple[str, str, str, float, float, tuple[str, ...], tuple[float, ...]]


def comparison_shell_mesh(blade: object, *, element_size: float) -> PartitionedShellMesh:
    """Gmsh shell of ``blade`` (a kernel ``BladeGeometry``) at ``element_size`` (m).

    Stations are the production kernel mesh's own stations at the same size
    (:class:`KernelShellGeometry`): about one per element size, every forced
    station (ribs, ply drops, partial-span web ends), every span where a cap
    edge passes a web foot, and the stations the kernel adds where the leading
    or trailing edge bows past its sagitta budget. Since kernel #170 those are
    not all in ``mesh_stations``, so the comparison takes the mesh's list.
    Each loop partition and each web is a strip between consecutive stations,
    bounded by the partition-edge vertices, meshed at ``element_size``. Ribs
    and the tip closure are plane surfaces on the station's wall nodes.
    """
    if element_size <= 0.0:
        raise ValueError("element_size must be positive")
    import gmsh
    from implicit_geometry_kernel.mesh import orient_shell_elements

    h = float(element_size)
    geo_blade: Any = blade
    zs = tuple(float(z) for z in KernelShellGeometry(geo_blade).shell_mesh(element_size=h).stations)
    graphs = [geo_blade.section_at(z).shell_graph().with_web_feet_on_loop() for z in zs]
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.option.setNumber("Geometry.AutoCoherence", 0)
        gmsh.option.setNumber("Mesh.ElementOrder", 1)
        # the requested edge is the maximum. A panel smaller than that (a web
        # near the tip, a rib cell) still gets one element; curvature sizing is
        # off so a spline is not refined to the geometry tolerance.
        gmsh.option.setNumber("Mesh.MeshSizeMax", h)
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)
        gmsh.option.setNumber("Mesh.Algorithm", 6)  # Frontal-Delaunay
        gmsh.option.setNumber("Mesh.RecombineAll", 1)
        gmsh.model.add("comparison")
        built = _build(gmsh.model.geo, graphs, zs, h)
        gmsh.model.geo.synchronize()
        gmsh.model.mesh.generate(2)
        nodes, elements, rows = _read(gmsh, built)
    finally:
        gmsh.finalize()
    nodes, elements, rows = _add_faces(graphs, zs, h, nodes, elements, rows)
    te_at = {}
    for z, graph in zip(zs, graphs, strict=True):
        edge = graph.edge("skin_suction_surface:trailing_edge",
                          "skin_pressure_surface:trailing_edge")
        if edge is not None:
            te_at[float(z)] = np.asarray(edge.point, dtype=np.float64)
    elements = orient_shell_elements(nodes, elements, [r[1] for r in rows], zs, te_at)
    return PartitionedShellMesh(
        nodes=np.asarray(nodes, dtype=np.float64),
        elements=tuple(tuple(int(k) for k in e) for e in elements),
        region=tuple(r[0] for r in rows),
        surface=tuple(r[1] for r in rows),
        partition=tuple(r[2] for r in rows),
        thickness=np.array([r[3] for r in rows], dtype=np.float64),
        eccentricity=np.array([r[4] for r in rows], dtype=np.float64),
        layers=tuple(r[5] for r in rows),
        layer_thicknesses=tuple(r[6] for r in rows),
        stations=zs,
    )


def _row(run: Any, surface: str, partition: str) -> _Row:
    layers = tuple(str(x) for x in run.layers)
    thicks = tuple(float(t) for t in run.layer_thicknesses_m) or (float(run.thickness),)
    return (str(run.name), surface, partition, float(run.thickness), float(run.eccentricity_m),
            layers, thicks)


def _build(geo: Any, graphs: list[Any], zs: tuple[float, ...], h: float
           ) -> list[tuple[int, _Row]]:
    """One four-sided filling surface per partition strip.

    ``addSurfaceFilling`` takes three or four curves, so each station side is
    one spline (or a line, when the side has two points) and each span side is
    the partition-edge line between those ends.
    """
    points: dict[tuple[float, float, float], int] = {}
    curves: dict[tuple[int, ...], int] = {}

    def point(xyz: FloatArray) -> int:
        raw = np.asarray(xyz, dtype=np.float64).ravel()
        key = (round(float(raw[0]), 8), round(float(raw[1]), 8), round(float(raw[2]), 8))
        tag = points.get(key)
        if tag is None:
            tag = int(geo.addPoint(key[0], key[1], key[2], h))
            points[key] = tag
        return tag

    def curve(xyz: FloatArray) -> int | None:
        tags: list[int] = []
        for p in np.asarray(xyz, dtype=np.float64):
            tag = point(p)
            if not tags or tags[-1] != tag:
                tags.append(tag)
        if len(tags) < 2:
            return None
        key = tuple(tags)
        found = curves.get(key)
        if found is None:
            found = int(geo.addLine(tags[0], tags[1]) if len(tags) == 2 else geo.addSpline(tags))
            curves[key] = found
            curves[tuple(reversed(tags))] = -found
        return found

    built: list[tuple[int, _Row]] = []
    for i in range(len(zs) - 1):
        for run0, run1 in _pairs(graphs[i], graphs[i + 1]):
            knots0 = _feet_on(run0, graphs[i].webs)
            knots1 = _feet_on(run1, graphs[i + 1].webs)
            a = _resample(_xyz(run0, zs[i]), h, knots0)
            b = _resample(_xyz(run1, zs[i + 1]), h, knots1)
            if np.linalg.norm(a[0, :2] - b[0, :2]) > np.linalg.norm(a[0, :2] - b[-1, :2]):
                b = b[::-1]
            # split the skin at each web foot so the foot line is an edge the
            # web strip shares, not a single pinned node
            parts_a, parts_b = _split_at_knots(a, knots0), _split_at_knots(b, knots1)
            if len(parts_a) != len(parts_b):
                parts_a, parts_b = [a], [b]
            row = _row(run0, str(run0.surface), str(run0.name))
            for pa, pb in zip(parts_a, parts_b, strict=True):
                c0, c1 = curve(pa), curve(pb[::-1])
                e1, e0 = curve(np.vstack([pa[-1], pb[-1]])), curve(np.vstack([pb[0], pa[0]]))
                if None in (c0, c1, e0, e1):
                    continue
                loop = int(geo.addCurveLoop([c0, e1, c1, e0]))
                surf = int(geo.addSurfaceFilling([loop]))
                geo.mesh.setRecombine(2, surf)
                built.append((surf, row))
    if not built:
        raise ValueError("the comparison remesher produced no surfaces")
    return built


def _add_faces(graphs: list[Any], zs: tuple[float, ...], h: float, nodes: FloatArray,
               elements: list[tuple[int, ...]], rows: list[_Row]
               ) -> tuple[FloatArray, list[tuple[int, ...]], list[_Row]]:
    """Gmsh plane fill of each rib and tip polygon, welded to wall nodes it lands on.

    The boundary is the cycle of wall edges that lie on that ring, and Gmsh
    is told not to split those edges, so each rib and tip edge is a wall edge.
    A chord of the true ring would only pin the face at a point.
    """
    import gmsh

    wall_edges: set[tuple[int, int]] = set()
    for elem in elements:
        ids = list(elem)
        for a, b in zip(ids, ids[1:] + ids[:1], strict=True):
            wall_edges.add((a, b) if a < b else (b, a))

    for z, graph in zip(zs, graphs, strict=True):
        for face in graph.faces:
            ring = np.asarray(face.points, dtype=np.float64)
            if ring.shape[1] == 2:
                ring = np.column_stack([ring, np.full(len(ring), z)])
            loop_ids = _boundary_cycle(nodes, wall_edges, z, ring)
            if loop_ids is not None:
                pts = nodes[loop_ids]
                lock_boundary = True
            else:
                pts = _resample(ring, h, [], 4)
                if len(pts) > 1 and float(np.linalg.norm(pts[0] - pts[-1])) < 1e-8:
                    pts = pts[:-1]
                lock_boundary = False
            if len(pts) < 3:
                continue
            gmsh.initialize()
            try:
                gmsh.option.setNumber("General.Terminal", 0)
                gmsh.option.setNumber("Mesh.ElementOrder", 1)
                gmsh.option.setNumber("Mesh.MeshSizeMax", h)
                gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)
                gmsh.option.setNumber("Mesh.Algorithm", 6)
                gmsh.option.setNumber("Mesh.RecombineAll", 1)
                gmsh.model.add("face")
                tags = [int(gmsh.model.geo.addPoint(float(p[0]), float(p[1]), float(p[2]), h))
                        for p in pts]
                lines = []
                for a, b in zip(tags, tags[1:] + tags[:1], strict=True):
                    line = int(gmsh.model.geo.addLine(a, b))
                    if lock_boundary:
                        # the two ends are already a wall edge; do not insert a node
                        gmsh.model.geo.mesh.setTransfiniteCurve(line, 2)
                    lines.append(line)
                loop = int(gmsh.model.geo.addCurveLoop(lines))
                surf = int(gmsh.model.geo.addPlaneSurface([loop]))
                gmsh.model.geo.mesh.setRecombine(2, surf)
                gmsh.model.geo.synchronize()
                gmsh.model.mesh.generate(2)
                face_nodes, face_elems, _ = _read(gmsh, [(surf, _row(face, "rib", "rib"))])
            finally:
                gmsh.finalize()
            surface = "tip_closure" if face.kind == "tip_closure" else "rib"
            partition = "skin" if surface == "tip_closure" else str(face.kind)
            nodes, welded = _weld(nodes, face_nodes, face_elems)
            elements.extend(welded)
            rows.extend([_row(face, surface, partition)] * len(welded))
    return nodes, elements, rows


def _on_ring(nodes: FloatArray, z: float, ring: FloatArray, tol: float = 1e-4) -> FloatArray | None:
    """Wall nodes at ``z`` that lie on ``ring``, in ring order."""
    ids = _on_ring_ids(nodes, z, ring, tol)
    return None if ids is None else nodes[ids]


def _on_ring_ids(nodes: FloatArray, z: float, ring: FloatArray, tol: float = 1e-4
                 ) -> list[int] | None:
    ring = np.asarray(ring, dtype=np.float64)
    if float(np.linalg.norm(ring[0] - ring[-1])) > 1e-8:
        ring = np.vstack([ring, ring[0]])
    seg = np.linalg.norm(np.diff(ring, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    at = np.nonzero(np.abs(nodes[:, 2] - z) <= 1e-6)[0]
    if at.size == 0:
        return None
    a, ab = ring[:-1], np.diff(ring, axis=0)
    d2 = np.maximum((ab * ab).sum(axis=1), 1e-30)
    picked: list[tuple[float, int]] = []
    for i in at:
        p = nodes[int(i)]
        u = np.clip(((p - a) * ab).sum(axis=1) / d2, 0.0, 1.0)
        dist = np.linalg.norm(a + u[:, None] * ab - p, axis=1)
        j = int(np.argmin(dist))
        if float(dist[j]) <= tol:
            picked.append((float(s[j] + u[j] * (s[j + 1] - s[j])), int(i)))
    if len(picked) < 3:
        return None
    picked.sort()
    ordered = [picked[0][1]]
    for _, i in picked[1:]:
        if i != ordered[-1]:
            ordered.append(i)
    if len(ordered) >= 2 and ordered[0] == ordered[-1]:
        ordered = ordered[:-1]
    if len(ordered) < 3:
        return None
    return ordered


def _boundary_cycle(nodes: FloatArray, wall_edges: set[tuple[int, int]], z: float,
                    ring: FloatArray, tol: float = 1e-4) -> list[int] | None:
    """The wall-edge loop on ``ring``.

    Arc order is not enough: a second strip leaves an unused node a fraction of
    a micrometre from the node the wall element actually uses, and a chord
    between arc-neighbours is not an element edge. The loop is the cycle of
    wall edges whose nodes lie on the ring, so the face shares those edges.
    """
    # the leading edge sags off the true ring between spline samples; a wider
    # band still stops short of the next cell (tens of centimetres away)
    for band in (tol, 1e-3, 5e-3, 2e-2):
        loop = _cycle_at(nodes, wall_edges, z, ring, band)
        if loop is not None:
            return loop
    return None


def _cycle_at(nodes: FloatArray, wall_edges: set[tuple[int, int]], z: float,
              ring: FloatArray, tol: float) -> list[int] | None:
    picked = _on_ring_ids(nodes, z, ring, tol)
    if not picked:
        return None
    keep = set(picked)
    adj: dict[int, list[int]] = {i: [] for i in keep}
    for a, b in wall_edges:
        if a in keep and b in keep:
            adj[a].append(b)
            adj[b].append(a)
    best: list[int] | None = None
    seen: set[int] = set()
    for start in picked:
        if start in seen or len(adj[start]) != 2:
            continue
        loop = _walk_cycle(adj, start)
        seen.add(start)
        if loop is None:
            continue
        seen.update(loop)
        if best is None or len(loop) > len(best):
            best = loop
    if best is None or len(best) < 3:
        return None
    return best


def _walk_cycle(adj: dict[int, list[int]], start: int) -> list[int] | None:
    if len(adj[start]) != 2:
        return None
    loop = [start]
    prev, cur = start, adj[start][0]
    while cur != start:
        if len(adj[cur]) != 2 or cur in loop:
            return None
        loop.append(cur)
        nxts = [n for n in adj[cur] if n != prev]
        if len(nxts) != 1:
            return None
        prev, cur = cur, nxts[0]
    return loop


def _weld(base: FloatArray, extra: FloatArray, elements: list[tuple[int, ...]], tol: float = 1e-5
          ) -> tuple[FloatArray, list[tuple[int, ...]]]:
    """Extra nodes within ``tol`` of a wall node become that node."""
    index: list[int] = []
    for p in extra:
        dist = np.linalg.norm(base - p, axis=1)
        j = int(np.argmin(dist))
        if float(dist[j]) <= tol:
            index.append(j)
        else:
            index.append(int(base.shape[0]))
            base = np.vstack([base, p])
    out = []
    for elem in elements:
        mapped = tuple(index[i] for i in elem)
        if len(set(mapped)) < 3:
            continue
        p = base[list(mapped)]
        area = 0.0
        for i in range(1, len(mapped) - 1):
            area += float(np.linalg.norm(np.cross(p[i] - p[0], p[i + 1] - p[0])))
        if 0.5 * area < 1e-8:
            continue
        out.append(mapped)
    return base, out


def _pairs(g0: Any, g1: Any) -> list[tuple[Any, Any]]:
    by_name = {str(r.name): r for r in (*g1.loop, *g1.webs)}
    return [(r, by_name[str(r.name)]) for r in (*g0.loop, *g0.webs) if str(r.name) in by_name]


def _xyz(run: Any, z: float) -> FloatArray:
    pts = np.asarray(run.points, dtype=np.float64)
    if pts.shape[1] == 2:
        pts = np.column_stack([pts, np.full(len(pts), z)])
    return pts


def _feet_on(run: Any, webs: tuple[Any, ...]) -> list[FloatArray]:
    """Web-foot points that lie on this run, so the skin and the web share them."""
    if run.surface == "web":
        return []
    pts = np.asarray(run.points, dtype=np.float64)[:, :2]
    out = []
    for web in webs:
        w = np.asarray(web.points, dtype=np.float64)
        for end in (w[0, :2], w[-1, :2]):
            if float(np.min(np.linalg.norm(pts - end, axis=1))) <= 1e-6:
                out.append(end)
    return out


def _resample(pts: FloatArray, h: float, knots: list[FloatArray], count: int | None = None
              ) -> FloatArray:
    """Points about ``h`` apart along ``pts``, keeping the ends and any knot on the curve."""
    pts = np.asarray(pts, dtype=np.float64)
    if len(pts) < 2:
        return pts
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    length = float(s[-1])
    if length < 1e-12:
        return pts[:1]
    n = max(int(np.ceil(length / h)), 1)
    if count is not None:
        n = max(n, count - 1)
    targets = {round(float(t), 8) for t in np.linspace(0.0, length, n + 1)}
    for knot in knots:
        sk = _knot_s(pts, s, knot)
        if sk is not None:
            targets.add(round(sk, 8))
    ts = np.array(sorted(targets), dtype=np.float64)
    out = np.vstack([np.interp(ts, s, pts[:, i]) for i in range(pts.shape[1])]).T
    out[0], out[-1] = pts[0], pts[-1]
    for knot in knots:
        xyz = np.asarray(knot, dtype=np.float64)
        if xyz.size == 2:
            xyz = np.array([xyz[0], xyz[1], out[0, 2]])
        dist = np.linalg.norm(out - xyz, axis=1)
        j = int(np.argmin(dist))
        if 0 < j < len(out) - 1 and float(dist[j]) <= 1e-4:
            out[j] = xyz
    return out


def _split_at_knots(samples: FloatArray, knots: list[FloatArray]) -> list[FloatArray]:
    """Pieces of ``samples`` split at each knot, so a web foot is an endpoint."""
    if len(samples) < 2 or not knots:
        return [samples]
    idxs: list[int] = []
    for knot in knots:
        xyz = np.asarray(knot, dtype=np.float64)
        dist = np.linalg.norm(samples[:, :2] - xyz[:2], axis=1)
        j = int(np.argmin(dist))
        if 0 < j < len(samples) - 1 and float(dist[j]) <= 1e-4:
            idxs.append(j)
    parts: list[FloatArray] = []
    prev = 0
    for j in sorted(set(idxs)):
        parts.append(samples[prev:j + 1])
        prev = j
    parts.append(samples[prev:])
    return [p for p in parts if len(p) >= 2] or [samples]


def _knot_s(pts: FloatArray, s: FloatArray, knot: FloatArray) -> float | None:
    xyz = np.asarray(knot, dtype=np.float64)
    if xyz.size == 2:
        xyz = np.array([xyz[0], xyz[1], pts[0, 2]])
    a, ab = pts[:-1], np.diff(pts, axis=0)
    d2 = np.maximum((ab * ab).sum(axis=1), 1e-30)
    u = np.clip(((xyz - a) * ab).sum(axis=1) / d2, 0.0, 1.0)
    dist = np.linalg.norm(a + u[:, None] * ab - xyz, axis=1)
    i = int(np.argmin(dist))
    if float(dist[i]) > 1e-5:
        return None
    return float(s[i] + u[i] * (s[i + 1] - s[i]))


def _read(gmsh: Any, built: list[tuple[int, _Row]]
          ) -> tuple[FloatArray, list[tuple[int, ...]], list[_Row]]:
    tags, coords, _ = gmsh.model.mesh.getNodes()
    xyz = np.asarray(coords, dtype=np.float64).reshape(-1, 3)
    index = {int(t): i for i, t in enumerate(tags)}
    per = {2: 3, 3: 4}
    elements: list[tuple[int, ...]] = []
    rows: list[_Row] = []
    for surf, row in built:
        types, _, nodes = gmsh.model.mesh.getElements(2, surf)
        for etype, flat in zip(types, nodes, strict=True):
            k = per.get(int(etype))
            if k is None:
                continue
            for face in np.asarray(flat, dtype=np.int64).reshape(-1, k):
                elements.append(tuple(index[int(n)] for n in face))
                rows.append(row)
    if not elements:
        raise ValueError("Gmsh produced no shell elements")
    return xyz, elements, rows
