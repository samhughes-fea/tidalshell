"""Options that take the shell model nearer to the blade, each off by default.

- **curved**: quadratic elements whose mid-side nodes lie on the blade's surface (the kernel's
  ``quadratic_shell_mesh``), not halfway along a straight edge.
- **mid_plane**: the skin's nodes on the mid-planes of its laminates. The kernel draws the skin on
  its outer face, and the laminate hangs inwards from it as an offset. With straight edges an
  offset laminate makes a closed section too soft in torsion (shell-fem bug log SO-006).
- **shear**: ``"laminate"`` takes each laminate's own transverse shear correction
  (``FSDTModel("equilibrium")``) in place of 5/6, which hides the shear flexibility of a soft core
  behind its stiff faces.

``refine`` applies them to a finished model of ``shell.build``. The wall's material stays where
it is when its nodes move: what a move leaves over stays as the laminate's offset. Two walls that
meet and have different offsets share one node, so some offset is always left there. Mass is
counted on the reference surface, so it falls a little at corners, where the walls overlapped.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Set
from dataclasses import dataclass, replace
from types import SimpleNamespace
from typing import Any

import numpy as np

SHEAR = ("5/6", "laminate")
#: A mid-side node farther from the middle of its edge than this fraction of the edge is put back.
WILD = 0.25
#: An element gets straight edges where its smallest scaled Jacobian is under ``FOLD[0]``, and
#: under ``FOLD[1]`` of what it is with straight edges.
FOLD = (0.2, 0.7)
#: A node moves at most this many times the largest offset of its walls (sharp corners).
FARTHEST = 1.5
#: Singular values of a node's wall normals under this fraction of the largest count as zero, so
#: nearly parallel walls move their node along their common normal only.
PARALLEL = 0.3
#: Nodes joined by an edge shorter than this, m, move alike (mesh stations a hair apart).
HAIR = 1e-3
#: A moved element keeps at least this share of its area, and of each corner's area.
KEEP_AREA, KEEP_CORNER = 0.5, 0.25
#: Rounds of putting nodes back; each round only adds to the last, so few are needed.
ROUNDS = 30
#: What the options had to leave as it was, in a result's file.
COUNTS = ("nodes_kept", "offset_left", "edges_put_back", "elements_straight")

Edge = tuple[int, int]


@dataclass(frozen=True)
class ShellOptions:
    """A shell model: the element order and the options of this module."""

    order: int = 1
    curved: bool = False
    mid_plane: bool = False
    shear: str = "5/6"

    def __post_init__(self) -> None:
        if self.shear not in SHEAR:
            raise ValueError(f"shear must be one of {SHEAR}, not {self.shear!r}")
        if self.curved and self.order != 2:
            raise ValueError("curved edges need quadratic elements (order 2)")

    @property
    def label(self) -> str:
        """The start of the result file's name."""
        on = [name for name, used in (("curved", self.curved), ("mid-plane", self.mid_plane),
                                      ("laminate-shear", self.shear != "5/6")) if used]
        return "+".join(["shell_quadratic" if self.order == 2 else "shell", *on])

    def record(self) -> dict[str, Any]:
        """The settings that differ from the plain shell, and the element order."""
        out: dict[str, Any] = {"element_order": self.order}
        if self.curved:
            out["curved_edges"] = True
        if self.mid_plane:
            out["nodes"] = "laminate mid-planes"
        if self.shear != "5/6":
            out["shear_factor"] = self.shear
        return out


def refine(model: Any, blade: Any, options: ShellOptions) -> Any:
    """``model`` (``shell.ShellModel``) with ``options``; the same model when none is on."""
    from . import shell as plain

    if not (options.curved or options.mid_plane or options.shear != "5/6"):
        return model
    moves = {i: np.zeros(2) for i in model.mesh.node_ids}
    middle, report = {}, {}
    if options.mid_plane:
        moves, report = mid_plane_moves(model.mesh, web_nodes(model.shell))
    if options.curved:
        middle, curved = curved_middles(model, blade, moves if options.mid_plane else None)
        report |= curved
    mesh, surface = model.mesh, model.shell
    if options.mid_plane or options.shear != "5/6":
        mesh = _rebuilt(model.mesh, moves, options.shear)
    if options.mid_plane:
        nodes = np.array(model.shell.nodes, dtype=float)
        for i, move in moves.items():
            nodes[i - 1, :2] += move
        surface = replace(model.shell, nodes=nodes)
    at = plain.rings(surface, blade)
    return plain.ShellModel(surface, SimpleNamespace(mesh=mesh), model.held,
                            plain.load_cases(at, blade.length), tuple(at), middle, report)


def _rebuilt(mesh: Any, moves: Mapping[int, np.ndarray], shear: str) -> Any:
    """``mesh`` with its nodes moved by ``moves`` in the section's plane, each laminate where it
    was, and the shear correction ``shear``."""
    from laminate_constitutive_model import FSDTModel
    from shell_fem import FEAMesh

    out = FEAMesh()
    for i in mesh.node_ids:
        out.add_node(i, mesh.node_coordinates(i) + np.array([*moves[i], 0.0]))
    for e in mesh.elements:
        moved = [moves[i] for i in e.node_ids]
        laminate = e.laminate
        if any(m.any() for m in moved):
            laminate = laminate.with_offset(
                float(laminate.offset - _normal(e)[:2] @ np.mean(moved, axis=0)))
        kinematics = FSDTModel() if shear == "5/6" else FSDTModel("equilibrium")
        out.add_element(e.element_id, list(e.node_ids), laminate, kinematics,
                        element_type="quad4" if len(e.node_ids) == 4 else "tri3",
                        material_axis=e.frame[0])
    return out


# ------------------------------------------------------------------ nodes on the mid-planes

def _area_normal(x: np.ndarray) -> tuple[np.ndarray, float]:
    """Unit normal and area of a flat triangle or quad ``x``."""
    v = np.cross(x[2] - x[0], x[3] - x[1]) if len(x) == 4 else np.cross(x[1] - x[0], x[2] - x[0])
    size = float(np.linalg.norm(v))
    return v / size, size / 2


def _normal(element: Any) -> np.ndarray:
    """The element's unit normal, on the side its laminate's offset is measured to."""
    n, _ = _area_normal(np.asarray(element.coordinates, dtype=float))
    return n if n @ np.asarray(element.frame[2]) > 0 else -n


def _corner_areas(x: np.ndarray, n: np.ndarray) -> np.ndarray:
    k = len(x)
    return np.array([np.cross(x[(i + 1) % k] - x[i], x[i - 1] - x[i]) @ n for i in range(k)])


def _spoilt(x: np.ndarray, y: np.ndarray) -> bool:
    """The element ``x`` moved to ``y`` turned over, or lost too much of its area or a corner."""
    n, area = _area_normal(x)
    m, moved = _area_normal(y)
    return bool(m @ n * moved < KEEP_AREA * area
                or np.any(_corner_areas(y, n) < KEEP_CORNER * _corner_areas(x, n)))


def web_nodes(shell: Any) -> set[int]:
    """The model's ids of the nodes that lie on webs alone: a web's own nodes, without its feet."""
    web: set[int] = set()
    other: set[int] = set()
    for ids, surface in zip(shell.elements, shell.surface, strict=True):
        (web if surface == "web" else other).update(int(i) + 1 for i in ids)
    return web - other


def mid_plane_moves(mesh: Any, webs: Set[int] = frozenset(),
                    ) -> tuple[dict[int, np.ndarray], dict[str, float]]:
    """How far each node moves in its section's plane to lie on its walls' mid-planes, and a count
    of what was done.

    A node's move ``d`` solves ``n . d = offset`` for the walls that meet there, ``n`` their normals
    in the section's plane, by least squares weighted by area. Walls drawn on their mid-planes
    already (webs) are left out, so a web's foot follows the skin, and the web's own nodes follow
    its feet (``webs``, their ids; :func:`_follow`). A node whose move would spoil an element
    stays."""
    x = {i: np.asarray(mesh.node_coordinates(i), dtype=float) for i in mesh.node_ids}
    walls = [(list(e.node_ids), _normal(e), float(e.area), float(e.laminate.offset))
             for e in mesh.elements]
    at: dict[int, list[tuple[np.ndarray, float, float]]] = {i: [] for i in x}
    # one partner per node: of three nodes within HAIR, one may move on its own
    twin: dict[int, int] = {}
    for ids, n, area, offset in walls:
        for a, b in zip(ids, (*ids[1:], ids[0]), strict=True):
            if np.linalg.norm(x[a] - x[b]) < HAIR:
                twin[a], twin[b] = b, a
        if abs(offset) < 1e-9:
            continue
        flat = float(np.hypot(*n[:2]))
        for i in ids:
            at[i].append((n[:2] / flat, offset / flat, area))
    moves = {i: np.zeros(2) for i in x}
    for i, here in at.items():
        if not here:
            continue
        root = np.sqrt([area for *_, area in here])
        rows = np.array([n for n, *_ in here]) * root[:, None]
        offsets = np.array([offset for _, offset, _ in here])
        move = np.linalg.lstsq(rows, offsets * root, rcond=PARALLEL)[0]
        far = FARTHEST * float(np.abs(offsets).max())
        moves[i] = move * min(1.0, far / max(float(np.linalg.norm(move)), 1e-30))
    for a, b in twin.items():
        moves[a] = moves[b] = (moves[a] + moves[b]) / 2
    _follow(moves, x, {i for i in webs if not at[i]}, walls)
    kept: set[int] = set()
    for _ in range(ROUNDS):
        bad = [ids for ids, *_ in walls
               if any(moves[i].any() for i in ids)
               and _spoilt(np.array([x[i] for i in ids]),
                           np.array([x[i] + np.array([*moves[i], 0.0]) for i in ids]))]
        if not bad:
            break
        for i in {i for ids in bad for i in ids}:
            for j in (i, twin.get(i, i)):
                if moves[j].any():
                    kept.add(j)
                moves[j] = np.zeros(2)
    else:
        raise RuntimeError("moving the nodes to the mid-planes spoils elements every time")
    # webs aside: one shifts sideways a little with its feet, but it is flat, and an offset on a
    # flat wall costs no accuracy
    before = sum(area * abs(offset) for *_, area, offset in walls)
    left = sum(area * abs(offset - n[:2] @ np.mean([moves[i] for i in ids], axis=0))
               for ids, n, area, offset in walls if not webs.intersection(ids))
    return moves, {"nodes_kept": len(kept), "offset_left": float(left / before) if before else 0.0}


def _follow(moves: dict[int, np.ndarray], x: Mapping[int, np.ndarray], free: Set[int],
            walls: Iterable[tuple[list[int], np.ndarray, float, float]]) -> None:
    """Spread the moves of a web's feet over the web's own nodes, ``free``: each takes the mean of
    its neighbours' moves, the nearer ones counting more, so a web that is one strip of elements
    high keeps its nodes' places between its feet. Without it the elements beside the feet alone
    give up the whole move, and small ones are spoilt by it."""
    from scipy.sparse import csc_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.sparse.linalg import splu

    row = {i: k for k, i in enumerate(sorted(free))}
    n = len(row)
    entries: list[tuple[int, int, float]] = []
    known, held = np.zeros((n, 2)), np.zeros(n)
    for a, b in {(min(e), max(e)) for ids, *_ in walls
                 for e in zip(ids, (*ids[1:], ids[0]), strict=True)}:
        near = 1.0 / max(float(np.linalg.norm(x[a] - x[b])), HAIR)
        for i, j in ((a, b), (b, a)):
            if i in row and j in row:
                entries += [(row[i], row[i], near), (row[i], row[j], -near)]
            elif i in row:
                entries.append((row[i], row[i], near))
                known[row[i]] += near * moves[j]
                held[row[i]] = 1.0
    if not entries:
        return
    rows, columns, values = zip(*entries, strict=True)
    matrix = csc_matrix((values, (rows, columns)), shape=(n, n))
    _, part = connected_components(matrix, directed=False)
    # a part that meets no wall with an offset has nothing to follow, and stays
    use = np.flatnonzero(np.bincount(part, weights=held)[part] > 0)
    found = np.zeros((n, 2))
    if use.size:
        found[use] = splu(matrix[use][:, use].tocsc()).solve(known[use])
    for i, k in row.items():
        moves[i] = found[k]


# ------------------------------------------------------------------ curved edges

def curved_middles(model: Any, blade: Any, moves: Mapping[int, np.ndarray] | None = None,
                   ) -> tuple[dict[Edge, np.ndarray], dict[str, float]]:
    """The mid-side node of every edge (its two corner ids of ``model.mesh``, the lower first) on
    the blade's surface, moved with its corners by ``moves``, and a count of the edges put back.

    A node far from the middle of its edge, and the edges of an element that folds, are put back
    to the middle of the straight edge."""
    from implicit_geometry_kernel.mesh import quadratic_shell_mesh

    curved = quadratic_shell_mesh(model.shell, blade.geometry)
    corners, ends = np.asarray(model.shell.nodes, dtype=float), np.asarray(curved.mid_edge)
    nodes, first = np.array(curved.nodes, dtype=float), len(corners)

    def straight() -> np.ndarray:
        return (nodes[ends[:, 0]] + nodes[ends[:, 1]]) / 2

    off = np.linalg.norm(nodes[first:] - straight(), axis=1)
    wild = off > WILD * np.linalg.norm(nodes[ends[:, 0]] - nodes[ends[:, 1]], axis=1)
    nodes[first:][wild] = straight()[wild]
    folded = _unfold(nodes, curved.elements, straight(), first)
    if moves is not None:
        shift = np.zeros_like(corners)
        for i, move in moves.items():
            shift[i - 1, :2] = move
        nodes[:first] += shift
        nodes[first:] += (shift[ends[:, 0]] + shift[ends[:, 1]]) / 2
        folded |= _unfold(nodes, curved.elements, straight(), first)
    middle = {(int(min(e)) + 1, int(max(e)) + 1): nodes[first + k] for k, e in enumerate(ends)}
    return middle, {"edges_put_back": int(wild.sum()), "elements_straight": len(folded)}


def _unfold(nodes: np.ndarray, elements: Iterable[tuple[int, ...]], middle: np.ndarray,
            first: int) -> set[int]:
    """Give the elements that fold straight edges, in place in ``nodes``, until none is left."""
    elements = list(elements)
    flat = nodes.copy()
    flat[first:] = middle
    limit = np.minimum(FOLD[0], FOLD[1] * scaled_jacobians(flat, elements))
    done: set[int] = set()
    for _ in range(ROUNDS):
        found = set(np.flatnonzero(scaled_jacobians(nodes, elements) < limit).tolist()) - done
        if not found:
            return done
        done |= found
        ids = np.unique([k for i in found for k in elements[i][len(elements[i]) // 2:]])
        nodes[ids] = middle[ids - first]
    raise RuntimeError("some curved elements fold however many edges are straightened")


def scaled_jacobians(nodes: np.ndarray, elements: list[tuple[int, ...]]) -> np.ndarray:
    """The smallest scaled Jacobian of each 8-node quad or 6-node triangle at its nodes, centre and
    Gauss points, as the kernel samples it: 1 for a square, 0 where it folds."""
    out = np.empty(len(elements))
    for size, corners, rates in ((8, 4, _QUAD8), (6, 3, _TRI6)):
        which = np.array([i for i, e in enumerate(elements) if len(e) == size], dtype=int)
        if which.size == 0:
            continue
        x = nodes[np.array([elements[i] for i in which])]
        # the straight element's normal (Newell)
        n = np.cross(x[:, :corners], np.roll(x[:, :corners], -1, axis=1)).sum(axis=1)
        n /= np.linalg.norm(n, axis=1)[:, None]
        g = np.einsum("pdk,ekx->epdx", rates, x)
        size_ = np.linalg.norm(g[:, :, 0], axis=2) * np.linalg.norm(g[:, :, 1], axis=2)
        across = np.einsum("epx,ex->ep", np.cross(g[:, :, 0], g[:, :, 1]), n)
        out[which] = np.where(size_ > 0, across / np.where(size_ > 0, size_, 1.0), -np.inf).min(1)
    return out


def _quad8(s: float, t: float) -> np.ndarray:
    """``(2, 8)`` rates of the eight-node shape functions, corners first."""
    at = np.array([(-1, -1), (1, -1), (1, 1), (-1, 1)], dtype=float)
    a, b = at.T
    ds = 0.25 * a * (1 + t * b) * (2 * s * a + t * b)
    dt = 0.25 * b * (1 + s * a) * (s * a + 2 * t * b)
    return np.array([[*ds, -s * (1 - t), (1 - t * t) / 2, -s * (1 + t), -(1 - t * t) / 2],
                     [*dt, -(1 - s * s) / 2, -t * (1 + s), (1 - s * s) / 2, -t * (1 - s)]])


def _tri6(s: float, t: float) -> np.ndarray:
    """``(2, 6)`` rates of the six-node shape functions, corners first."""
    r = 1 - s - t
    return np.array([[1 - 4 * r, 4 * s - 1, 0, 4 * (r - s), 4 * t, -4 * t],
                     [1 - 4 * r, 0, 4 * t - 1, -4 * s, 4 * s, 4 * (r - t)]])


_G = float(np.sqrt(1 / 3))
_QUAD8 = np.array([_quad8(s, t) for s, t in
                   [(-1, -1), (1, -1), (1, 1), (-1, 1), (0, -1), (1, 0), (0, 1), (-1, 0),
                    (0, 0), (-_G, -_G), (_G, -_G), (_G, _G), (-_G, _G)]])
_TRI6 = np.array([_tri6(s, t) for s, t in
                  [(0, 0), (1, 0), (0, 1), (0.5, 0), (0.5, 0.5), (0, 0.5), (1 / 3, 1 / 3),
                   (1 / 6, 1 / 6), (2 / 3, 1 / 6), (1 / 6, 2 / 3)]])
