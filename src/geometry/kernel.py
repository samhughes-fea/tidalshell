"""The kernel's blade geometry and shell mesh behind ``core.interfaces.ShellGeometry``."""

from __future__ import annotations

from typing import Any

import numpy as np

from ..core.interfaces import PartitionedShellMesh, ShellGeometry

#: The kernel releases this adapter is written against: 0.9.10 (main after #261 and
#: #263) and 0.9.11, the first release whose windIO reader chooses caps with ``cap_id``
#: and keeps thin walls at their gauge; earlier ones bring ``chord_directions`` (#182),
#: the partition-mesher fixes (#173, #174, #185), ``chord_point`` and ``oml_area``
#: (#195) and the windIO reader (#196). The series stops before the next release
#: until that release is checked here.
KERNEL_SERIES = ((0, 9, 10), (0, 9, 12))


def _version_tuple(text: str) -> tuple[int, ...]:
    return tuple(int(part) for part in text.split(".")[:3])


def kernel_version() -> str:
    """The installed kernel's version; raises if it is outside ``KERNEL_SERIES``."""
    import implicit_geometry_kernel as igk

    version = str(igk.__version__)
    low, high = KERNEL_SERIES
    if not low <= _version_tuple(version) < high:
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

    def __init__(self, blade: Any) -> None:
        kernel_version()
        self._blade = blade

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
        from implicit_geometry_kernel.mesh.shell.frames import chord_directions

        return np.asarray(chord_directions(self._blade, np.ravel(np.asarray(z, float))),
                          dtype=np.float64)

    def shell_mesh(self, *, element_size: float | None = None,
                   n_span: int | None = None) -> PartitionedShellMesh:
        from implicit_geometry_kernel.mesh import shell_mesh

        if element_size is None:
            # The partition mesher is sized by h alone; the station-count ruled mesher
            # is deprecated in the kernel and goes in 0.9.9.
            raise ValueError("give element_size: the partition mesher is sized by h"
                             + ("" if n_span is None else ", not by a station count"))
        # The partition mesher, by name, so a blade it cannot mesh raises rather than
        # falling back to the deprecated ruled mesher. Kernel #173 (BG-066) leaves a
        # web out of the sections outside its span window and #174 (BG-067) takes
        # every shell field from one owning station, the two reasons tidalshell held
        # the ruled mesher.
        m = shell_mesh(self._blade, h=element_size, method="partition")
        owner, rows = self._owned_rows(m)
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

    def _owned_rows(self, m: Any) -> tuple[tuple[float, ...], list[tuple[Any, ...]]]:
        """Each element's station and its partition's run there.

        A skin or web quad belongs to the root station of its bay (``z0``), where
        that station has the partition; else to the tip station. Its thickness,
        eccentricity and layers are that run's, so the stack and its offset come
        from one station. The kernel's own per-element values do not always: the
        ruled mesher picks the nearer station of a quad whose centroid is exactly
        mid-bay by rounding, and the partition mesher averages thickness and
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
        for i, (surface, partition) in enumerate(zip(m.surface, m.partition, strict=True)):
            z0, z1 = float(m.z0[i]), float(m.z1[i])
            run = None
            z = z0
            if surface in ("skin", "web"):
                run = run_at(z0, surface, partition)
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
