"""The kernel's blade geometry and shell mesh behind ``core.interfaces.ShellGeometry``."""

from __future__ import annotations

import re
from typing import Any

import numpy as np

from ..core import PartitionedShellMesh, ShellGeometry

#: The kernel release this adapter is written against: 0.9.19 (blunt aerofoil
#: noses that don't fold, #608; overlays that keep every region, #617); 0.9.18 (decision 0052's
#: shell sizing; a windIO blade's cap gauge as a (suction, pressure) pair and its caps from
#: the file's unidirectional layers; #540, #588, #598); 0.9.15 (the medial trailing edge
#: as the default, which this adapter turns down by asking for the pinch; the API freeze
#: renames; #413, #418); 0.9.14 (section-jet sensitivities,
#: the CR17 removals; #322, #324); 0.9.13 (section jet regions,
#: wall-gauge rates, the GEOS validity fix; #309 to #316); 0.9.12 was the first release
#: with the blade field, its section probe and jet, and the mesh probe (#300, #302,
#: #305); 0.9.11 brought the windIO reader's ``cap_id`` and thin walls at their
#: gauge; earlier ones bring ``chord_directions`` (#182),
#: the partition-mesher fixes (#173, #174, #185), ``chord_point`` and ``oml_area``
#: (#195) and the windIO reader (#196). The series stops before the next release
#: until that release is checked here.
KERNEL_SERIES = ((0, 9, 19), (0, 9, 20))


#: A release number, with or without a post-release or a local label (PEP 440: ``0.9.19+fixes.1``).
_RELEASE = re.compile(r"(\d+)\.(\d+)\.(\d+)(?:\.post\d+)?(?:\+[A-Za-z0-9]+(?:[._-][A-Za-z0-9]+)*)?")


def _version_tuple(text: str) -> tuple[int, ...] | None:
    """The release ``text`` is, or None for anything else, such as a pre-release.

    A local label marks a patched build of that release, so it counts as the release,
    as it does for pip's ``>=`` and ``<``.
    """
    match = _RELEASE.fullmatch(text)
    return None if match is None else tuple(int(part) for part in match.groups())


def kernel_version() -> str:
    """The installed kernel's version; raises if it is outside ``KERNEL_SERIES``."""
    import implicit_geometry_kernel as igk

    version = str(igk.__version__)
    low, high = KERNEL_SERIES
    release = _version_tuple(version)
    if release is None or not low <= release < high:
        raise ImportError(
            f"implicit-geometry-kernel {version} is installed; tidalshell needs "
            f">= {'.'.join(map(str, low))}, < {'.'.join(map(str, high))} "
            "(pip install -e external/implicit-geometry-kernel)")
    return version


def geos_ready() -> bool:
    """True when the kernel loads GEOS (``geos_c``, docs/setup.md); raises ``OSError`` if not."""
    from implicit_geometry_kernel import geos

    polygon: Any = geos.Polygon
    return bool(polygon([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0)]).is_valid)


class KernelShellGeometry(ShellGeometry):
    """A kernel ``BladeGeometry`` as a tidalshell ``ShellGeometry``.

    ``blade`` is an ``implicit_geometry_kernel.BladeGeometry``. The kernel's mesh comes
    back as a ``PartitionedShellMesh``, so no kernel type leaves this package.
    """

    def __init__(self, blade: Any, *, laminate_station: str = "root") -> None:
        kernel_version()
        if laminate_station not in ("root", "mid"):
            raise ValueError(f"laminate_station must be 'root' or 'mid', not {laminate_station!r}")
        self._blade = blade
        self._laminate_station = laminate_station

    @property
    def blade(self) -> Any:
        """The wrapped kernel ``BladeGeometry`` (for other adapters in this package)."""
        return self._blade

    @property
    def span(self) -> tuple[float, float]:
        stations = self._blade.stations
        return float(stations[0].z), float(stations[-1].z)

    def chord_directions(self, z: Any) -> np.ndarray:
        """The kernel's twisted chord (leading edge to trailing edge) at each ``z``, (N, 3).

        The 0 deg reference of transverse members (ribs, tip closure): kernel
        decision 0026, the fallback of ``reference_frames`` where ``+z`` is normal.
        """
        from implicit_geometry_kernel.mesh import chord_directions

        return np.asarray(chord_directions(self._blade, np.ravel(np.asarray(z, float))),
                          dtype=np.float64)

    def shell_mesh(self, *, element_size: float) -> PartitionedShellMesh:
        """The kernel's partition mesh, sized by ``element_size`` alone.

        A blade read from a windIO file carries its layers (``blade_layers``): the mesh
        is then built with them (:meth:`BladeLayers.shell_mesh`, layer edges as covered
        shares), and an element they cover takes its keys, thicknesses and
        eccentricity at its centroid, which is also its owning station.
        """
        from implicit_geometry_kernel.mesh import shell_mesh

        layers = getattr(self._blade, "blade_layers", None)
        # The partition mesher, by name, sized by h alone: a blade it cannot mesh
        # raises rather than falling back to another mesher.
        if layers is None:
            m = shell_mesh(self._blade, h=element_size, method="partition")
            covered = np.zeros(len(m.elements), dtype=bool)
        else:
            m = layers.shell_mesh(self._blade, element_size)
            covered = np.array([layers.covers(tuple(k)) for k in m.layers], dtype=bool)
        owner, rows = self._owned_rows(m, covered)
        return PartitionedShellMesh(
            nodes=np.asarray(m.nodes, dtype=np.float64),
            elements=tuple(tuple(int(k) for k in e) for e in m.elements),
            region=tuple(str(n) for n in m.name),
            surface=tuple(str(s) for s in m.surface),
            partition=tuple(str(p) for p in m.partition),
            thickness=np.array([r[0] for r in rows], dtype=np.float64),
            eccentricity=np.array([r[1] for r in rows], dtype=np.float64),
            layers=tuple(r[2] for r in rows),
            layer_thicknesses=tuple(r[3] for r in rows),
            stations=tuple(float(z) for z in m.stations),
            owner=owner,
        )

    def _owned_rows(self, m: Any, covered: Any) -> tuple[tuple[float, ...], list[tuple[Any, ...]]]:
        """Each element's station and its partition's run there.

        An element ``covered`` by layer extents keeps the kernel's own values, which
        are its layers at its centroid; its station is the centroid's ``z``.

        A skin or web quad belongs to the root station of its bay (``z0``), where
        that station has the partition; else to the tip station. With
        ``laminate_station="mid"`` it takes the run at the bay's mid-span first. Its thickness,
        eccentricity and layers are that run's, so the stack and its offset come
        from one station. The kernel's own per-element values do not always: the
        partition mesher averages thickness and
        eccentricity over the bay but takes the layers at the root. Ribs and the
        tip closure keep the kernel's values at their own station.
        """
        runs: dict[float, dict[tuple[str, str], Any]] = {}

        def run_at(z: float, surface: str, partition: str) -> Any:
            if z not in runs:
                graph = self._blade.section_at(z).shell_graph()
                table = {("skin", str(r.name)): r for r in graph.loop}
                table.update({("web", str(r.name)): r for r in graph.webs})
                runs[z] = table
            return runs[z].get((surface, partition))

        owner: list[float] = []
        rows: list[tuple[Any, ...]] = []
        nodes = np.asarray(m.nodes, dtype=np.float64)
        for i, (surface, partition) in enumerate(zip(m.surface, m.partition, strict=True)):
            z0, z1 = float(m.z0[i]), float(m.z1[i])
            run = None
            z = z0
            if covered[i]:
                z = float(nodes[list(m.elements[i]), 2].mean())
            elif surface in ("skin", "web"):
                if self._laminate_station == "mid":
                    z = 0.5 * (z0 + z1)
                    run = run_at(z, surface, partition)
                if run is None:
                    z, run = z0, run_at(z0, surface, partition)
                if run is None:
                    z, run = z1, run_at(z1, surface, partition)
                if run is None:
                    raise ValueError(f"no {surface} run {partition!r} at z = {z0} or {z1}")
            owner.append(z)
            if run is None:
                rows.append((float(m.thickness[i]), float(m.eccentricity[i]),
                             tuple(str(x) for x in m.layers[i]),
                             tuple(float(t) for t in m.layer_thicknesses[i])))
            else:
                rows.append((float(run.thickness), float(run.eccentricity_m),
                             tuple(str(x) for x in run.layers),
                             tuple(float(t) for t in run.layer_thicknesses_m)))
        return tuple(owner), rows
