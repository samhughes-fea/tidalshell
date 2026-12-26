"""Record the four analysis tracks on the reference rotors that have a DLC matrix.

The aerodynamic cases are the matrix already read by :func:`run_dlc_matrix`.
A beam is built from the published ElastoDyn stations when that file exists.
A shell is built only from a catalogue windIO file that already has a laminate:
the kernel produces the mesh, and the plies on that mesh are the file's.
    A rotor with no published laminate keeps null shell slots. Nothing here sizes
    a laminate, invents a ply, invents allowables, or moves a station to chase
    the 2% frequency gate. Condensed zigzag reuses the FSDT kernel mesh and
    six nodal DOF; it is a labelled variant, not the default.
Rotors with no solved inflow keep null slots.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from ..loads.matrix import run_dlc_matrix
from ..loads.tidal import Site
from ..model_options import ModelOptions
from .added_mass import (
    Buoyancy,
    StripHeavePlates,
    buoyancy_from_kernel,
    gravity_in_b,
    plates_from_kernel,
)
from .limit_states import (
    DESIGN_LIFE_YEARS,
    BeamModel,
    HubAssembly,
    ShellModel,
    record_tracks,
)
from .matrix_run import MatrixRun
from .result_levels import locators_from_kernel
from .run_header import collect_run_header, package_paths

_MODULUS_PA = 70.0e9
# Element edge used when the rotor spec names none, in metres (``min(chord, span)``
# of the reference build). Sizes are not adjusted to meet the 2% frequency or
# compliance gate.
_ELEMENT_EDGE_DEFAULT_M = min(0.3, 1.5)
# The rotor files hold no pitch or azimuth; every run, and the parked blade's weight and
# buoyancy on the added_mass rung, use these (azimuth 0 is the blade at 12 o'clock).
_PITCH_DEG = 0.0
_AZIMUTH_DEG = 0.0
_NO_LAMINATE = "this rotor has no published laminate"


def record_reference(reference_root: str | Path, blade: str, rotor: Mapping[str, Any],
                     options: ModelOptions | None = None, *,
                     standards_root: str | Path | None = None) -> MatrixRun:
    """Run one catalogue rotor and write the tracks its files can support.

    ``rotor`` describes the rotor, with paths relative to ``reference_root``:
    ``n_blades`` and ``density`` (kg/m3) are required; ``density_source``
    (text for the run record), ``elastodyn``, ``blade``, ``aerodyn``,
    ``published`` (files) and ``element_edge_m`` are optional. A rotor without
    the ElastoDyn files keeps null beam slots.

    The returned timings object has one entry for this rotor: the case timings
    :func:`record_tracks` wrote, and that rotor's own total.     ``options``
    defaults to today's production rungs. Timoshenko on a 6x6, condensed
    refined zigzag, and rotating-frame blade modes are labelled variants this
    checkout can run; they are not the default.
    """
    if "n_blades" not in rotor or "density" not in rotor:
        raise ValueError(f"{blade}: the rotor spec needs n_blades and density")
    chosen = options if options is not None else ModelOptions()
    chosen.require_implemented()
    spec = dict(rotor)
    root = Path(reference_root)
    outer = _outer(root, spec)
    run = run_dlc_matrix(
        blade, outer, _polar, reference_root=root, hub_radius=outer.hub_radius,
        n_blades=int(spec["n_blades"]), pitch_deg=_PITCH_DEG, azimuth_deg=_AZIMUTH_DEG,
        density_kg_m3=float(spec["density"]), options=chosen, standards_root=standards_root)
    run.pitch_source = "not in the rotor file; this run uses 0"
    run.azimuth_source = "not in the rotor file; this run uses 0"
    run.density_source = str(spec.get("density_source", "placeholder site density"))
    beam, hub, length, published, note = _structure(root, spec, chosen, blade)
    shell, materials, shell_note = _shell(root, blade, float(run.hub_radius_m), chosen,
                                          _element_edge(spec))
    run.blade_definition = _blade_definition(root, spec, blade, length, shell_note)
    record_tracks(run, shell=shell, beam=beam, hub=hub, blade_length_m=length,
                  materials=materials, published_hz=published, options=chosen)
    assert run.fatigue is not None
    run.fatigue["aim_years"] = DESIGN_LIFE_YEARS
    run.fatigue["beam_model"] = note
    run.fatigue["shell_model"] = shell_note
    if not run.run_cases:
        run.misses = tuple([*run.misses, {
            "track": "all",
            "miss": True,
            "mesh_retuned": False,
            "partial_safety_factors": None,
            "reason": "no case was solved; awaiting_site and unresolved cases stay unsolved",
        }])
    if shell is None:
        run.misses = tuple([*run.misses, {
            "track": "shell",
            "miss": True,
            "mesh_retuned": False,
            "partial_safety_factors": None,
            "reason": shell_note,
        }])
    recorded = run.timings
    if not isinstance(recorded, dict):
        raise RuntimeError("record_tracks did not write timings")
    run.timings = {blade: recorded}
    run.run_header = collect_run_header(package_paths(root), chosen)
    if isinstance(run.blade_definition, dict):
        run.blade_definition.update(_stored_fidelity(run, note, chosen, blade, published))
    return run


def _blade_definition(root: Path, spec: dict[str, Any], blade: str, length: float,
                      shell_note: str) -> dict[str, Any]:
    """Published geometry and ply book. This is not a load and not a result."""
    elastodyn = spec.get("elastodyn")
    tip = _named(root / elastodyn, "TipRad") if elastodyn else None
    hub = _named(root / elastodyn, "HubRad") if elastodyn else None
    counted = re.search(r"(\d+) shell elements", shell_note)
    definition: dict[str, Any] = {
        "blade": blade,
        "n_blades": int(spec["n_blades"]),
        "blade_length_m": float(length),
        "rotor_diameter_m": None if tip is None else 2.0 * float(tip),
        "hub_radius_m": None if hub is None else float(hub),
        "mesh": {
            "element_edge_m": _element_edge(spec),
            "n_elements": None if counted is None else int(counted.group(1)),
            "caps_and_skin": "one element",
            "pcomp": "Z0",
            "note": shell_note,
        },
        "partial_safety_factors": None,
    }
    path = spec.get("aerodyn")
    if path is not None and (root / path).is_file():
        span, twist, chord, names = _aerodyn(root / path)
        definition["stations_m"] = span.tolist()
        definition["twist_deg"] = twist.tolist()
        definition["chord_m"] = chord.tolist()
        definition["aerofoil"] = names
    laminate = _laminate_file(root, blade)
    if laminate is not None:
        definition["profiles"], definition["ply_book"] = _published_laminate(laminate)
    return definition


def _published_laminate(path: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    from ..io.windio import read_windio

    wind = read_windio(path)
    profiles = [
        {"name": foil.name, "rthick": float(foil.rthick), "xy": np.asarray(foil.xy).tolist()}
        for foil in wind.airfoils
    ]
    book = []
    for layer in wind.layers:
        if layer.web:
            partition = "web"
        elif layer.name.startswith("box_"):
            partition = "cap"
        else:
            partition = "skin"
        book.append({
            "name": layer.name,
            "partition": partition,
            "material": layer.material,
            "web": layer.web,
            "angle_deg": _curve(layer.fiber_deg),
            "thickness_m": _curve(layer.thickness),
        })
    return profiles, book


def _curve(curve: Any) -> float | dict[str, list[float]]:
    values = [float(value) for value in curve.values]
    if values and all(abs(value - values[0]) <= 1e-12 for value in values):
        return values[0]
    return {
        "grid": [float(value) for value in curve.grid],
        "values": values,
    }


def _element_edge(spec: Mapping[str, Any]) -> float:
    """The element edge this rotor is meshed with, in metres."""
    return float(spec.get("element_edge_m", _ELEMENT_EDGE_DEFAULT_M))


def _laminate_file(root: Path, blade: str) -> Path | None:
    """The catalogue windIO file, when that file is the rotor's published laminate."""
    catalogue = yaml.safe_load((root / "catalogue.yaml").read_text(encoding="utf-8"))
    entry = catalogue.get("blades", {}).get(blade)
    if not isinstance(entry, dict):
        return None
    folder = root / str(entry.get("folder", ""))
    for item in entry.get("inputs") or []:
        if not isinstance(item, dict) or item.get("format") != "windio":
            continue
        path = folder / str(item["file"])
        if path.is_file() and _has_layers(path):
            return path
    return None


def _has_layers(path: Path) -> bool:
    from ..io.windio import read_windio

    return bool(read_windio(path).layers)


def _shell(root: Path, blade: str, hub_radius: float,
           options: ModelOptions | None = None,
           edge: float = _ELEMENT_EDGE_DEFAULT_M,
           ) -> tuple[ShellModel | None, tuple[Any, ...], str]:
    """The kernel mesh of a published laminate, or a miss when the file has none."""
    path = _laminate_file(root, blade)
    if path is None:
        return None, (), _NO_LAMINATE
    model, materials, n_elements = _kernel_shell(path, edge, hub_radius, options)
    from ..solvers.shellfem import kinematics_model
    kinematics = kinematics_model(options)
    note = (
        "kernel production mesh of the published laminate "
        f"({path.name}, element edge {edge:g} m, {n_elements} shell elements); "
        "caps and skin are one element with PCOMP Z0; the mesh was not retuned; "
        f"kinematics {kinematics!r}")
    return model, materials, note


def _kernel_shell(path: Path, element_edge: float, hub_radius: float,
                  options: ModelOptions | None = None,
                  ) -> tuple[ShellModel, tuple[Any, ...], int]:
    """Build the shell-fem model on the kernel mesh. Plies stay the file's.

    FSDT and condensed zigzag share this mesh construction and six nodal DOF.
    """
    from laminate_constitutive_model.laminate_mechanics import Ply as ShellPly
    from shell_fem import (
        DOF,
        BladeBuilder,
        BoundaryConditions,
        LoadCase,
        PcompAssignment,
    )

    from ..composite.laminates import material_card
    from ..composite.layups import LayupLibrary
    from ..composite.materials import OrthotropicMaterial
    from ..design_loop import distributed_forces
    from ..geometry.blade import kernel_blade_from_windio
    from ..geometry.kernel import KernelShellGeometry
    from ..geometry.production import _structural, element_stations
    from ..io.windio import read_windio
    from ..reference.materials import material_from_windio
    from ..solvers.shellfem import kinematics_model

    wind = read_windio(path)
    kernel = kernel_blade_from_windio(wind)
    part = KernelShellGeometry(kernel).shell_mesh(element_size=element_edge)
    plies_of = kernel.blade_layers.element_plies(part, kernel)
    library = LayupLibrary(
        {name: material_from_windio(card) for name, card in wind.materials.items()}, {})
    cards: dict[str, Any] = {}

    def card_of(name: str) -> Any:
        found = cards.get(name)
        if found is None:
            found = material_card(library.material(name))
            cards[name] = found
        return found

    owner = element_stations(part)
    nodes = np.asarray(part.nodes, dtype=float)
    cache: dict[tuple[Any, ...], Any] = {}
    assignments = []
    for index in range(len(part.elements)):
        surface = part.surface[index]
        partition = part.partition[index]
        station = float(owner[index])
        eccentricity = 0.0 if surface == "tip_closure" else float(part.eccentricity[index])
        outer = plies_of(index, station)
        key = (partition, outer, round(eccentricity, 12))
        assignment = cache.get(key)
        if assignment is None:
            stack, _mass = _structural(library, tuple(reversed(outer)))
            if not stack:
                raise ValueError(f"{partition} has no structural plies at z={station:.4f}")
            total = sum(ply.thickness for ply in stack)
            offset = eccentricity / total if total > 0.0 and eccentricity > 0.0 else 0.0
            plies = tuple(
                ShellPly(card_of(ply.material), ply.thickness, ply.angle) for ply in stack)
            assignment = PcompAssignment(plies, offset, partition)
            cache[key] = assignment
        assignments.append(assignment)
    built = BladeBuilder.from_shell_mesh(part).build_pcomp(
        assignments, kinematics_model(options))
    span = nodes[:, 2]
    tolerance = 1e-9 * max(1.0, abs(float(span.min())), abs(float(span.max())))
    root_nodes = [int(i) + 1 for i in np.flatnonzero(np.abs(span - float(span.min())) <= tolerance)]
    boundary = BoundaryConditions().clamp(root_nodes)

    def load_case(case: object) -> object:
        line = _line_load(case, hub_radius, span)
        forces = distributed_forces(nodes, line)  # type: ignore[arg-type]
        load = LoadCase(str(getattr(case, "id", "case")))
        for node, force in enumerate(forces, start=1):
            for dof, component in zip((DOF.UX, DOF.UY, DOF.UZ), force, strict=True):
                if component != 0.0:
                    load.add_nodal_load(node, int(dof), float(component))
        return load

    materials = tuple(
        card for card in library.materials.values() if isinstance(card, OrthotropicMaterial))
    locators = locators_from_kernel(part, built.source_elements)
    model = ShellModel(built.mesh, boundary, load_case, span_axis=2, locators=locators)
    return model, materials, int(built.mesh.n_elements)


class _LineLoad:
    """The attributes :func:`tidalshell.design_loop.distributed_forces` reads."""

    def __init__(self, z: np.ndarray, force_x: np.ndarray, force_y: np.ndarray,
                 moment: np.ndarray) -> None:
        self.z_m = z
        self.force_x_n_per_m = force_x
        self.force_y_n_per_m = force_y
        self.pitch_moment_nm_per_m = moment


def _line_load(case: object, hub_radius: float, span: np.ndarray) -> _LineLoad:
    """Aerodynamic line load on the blade span. Ends hold the last published value."""
    load = case.load  # type: ignore[attr-defined]
    z = np.asarray(load["z_m"], dtype=float) - float(hub_radius)
    force_x = np.asarray(load["force_x_n_per_m"], dtype=float)
    force_y = np.asarray(load["force_y_n_per_m"], dtype=float)
    moment = np.asarray(load["pitch_moment_nm_per_m"], dtype=float)
    order = np.argsort(z)
    z, force_x, force_y, moment = z[order], force_x[order], force_y[order], moment[order]
    keep = np.r_[True, np.diff(z) > 1e-9]
    z, force_x, force_y, moment = z[keep], force_x[keep], force_y[keep], moment[keep]
    start, stop = float(np.min(span)), float(np.max(span))
    if z[0] > start:
        z = np.r_[start, z]
        force_x = np.r_[force_x[0], force_x]
        force_y = np.r_[force_y[0], force_y]
        moment = np.r_[moment[0], moment]
    if z[-1] < stop:
        z = np.r_[z, stop]
        force_x = np.r_[force_x, force_x[-1]]
        force_y = np.r_[force_y, force_y[-1]]
        moment = np.r_[moment, moment[-1]]
    return _LineLoad(z, force_x, force_y, moment)


class _Foil:
    def __init__(self, name: str) -> None:
        self.name = name


class _Station:
    def __init__(self, z: float, chord: float, twist: float, name: str) -> None:
        self.z = z
        self.chord = chord
        self.twist = twist
        self.airfoil = _Foil(name)


class _Blade:
    def __init__(self, rows: list[tuple[float, float, float, str]]) -> None:
        self.twist_sense = "nose_down"
        self.stations = tuple(_Station(*row) for row in rows)
        self.hub_radius = 0.0


def _polar(name: str, alpha: float) -> tuple[float, float, float]:
    del name, alpha
    return 0.1, 0.02, 0.0


def _outer(root: Path, spec: dict[str, Any]) -> _Blade:
    path = spec.get("aerodyn")
    if path is None or not (root / path).is_file():
        blade = _Blade([(0.0, 1.0, 0.0, "none"), (1.0, 1.0, 0.0, "none")])
        blade.hub_radius = 1.0
        return blade
    span, twist, chord, names = _aerodyn(root / path)
    blade = _Blade(list(zip(span, chord, twist, names, strict=True)))
    elastodyn = spec.get("elastodyn")
    blade.hub_radius = _named(root / elastodyn, "HubRad") if elastodyn else 0.0
    return blade


def _structure(root: Path, spec: dict[str, Any],
               options: ModelOptions | None = None, blade: str = "") -> tuple[
        BeamModel | None, HubAssembly | None, float, list[tuple[str, float]], dict[str, Any]]:
    chosen = options if options is not None else ModelOptions()
    chosen.require_stage("section_source")
    chosen.require_stage("beam_theory")
    blade_file = spec.get("blade")
    elastodyn = spec.get("elastodyn")
    if blade_file is None or elastodyn is None:
        return None, None, 1.0, [], {"reason": "this rotor file has no ElastoDyn blade"}
    length = _named(root / elastodyn, "TipRad") - _named(root / elastodyn, "HubRad")
    hub = HubAssembly(
        _named(root / elastodyn, "HubMass"), _named(root / elastodyn, "HubIner"),
        _named(root / elastodyn, "DTTorSpr"), str(elastodyn))
    fraction, flap, edge, mass, adjustments = _elastodyn_blade(root / blade_file)
    span = fraction * length
    flap = flap * adjustments["AdjFlSt"]
    edge = edge * adjustments["AdjEdSt"]
    mass = mass * adjustments["AdjBlMs"]
    modulus = _MODULUS_PA
    n_elem = span.size - 1
    coordinates = np.column_stack([span, np.zeros(span.size), np.zeros(span.size)])
    section = {
        "A": np.ones(n_elem),
        "I_y": 0.5 * (flap[:-1] + flap[1:]) / modulus,
        "I_z": 0.5 * (edge[:-1] + edge[1:]) / modulus,
        "I_x": np.full(n_elem, 1.0e-6),
        "J_t": np.maximum(1.0e-6, np.minimum(
            0.5 * (flap[:-1] + flap[1:]), 0.5 * (edge[:-1] + edge[1:])) / modulus),
        "kappa": np.full(n_elem, 5.0 / 6.0),
        "alpha": np.zeros(n_elem),
    }
    material = {
        "E": np.full(n_elem, modulus), "G": np.full(n_elem, modulus / 2.6),
        "nu": np.full(n_elem, 0.3),
        "rho": np.maximum(0.5 * (mass[:-1] + mass[1:]), 1.0e-6),
    }
    chord = _chord(root, spec)
    profile = np.array([[0.0, 0.5 * chord], [0.0, -0.5 * chord], [0.5 * chord, 0.0]])
    from .beam_6x6 import element_name

    beam = BeamModel(
        coordinates, section, material, profile, _distributed(span[0]),
        element_type=element_name(chosen))
    # The closure needs the case load, whose z is radius. Bind hub radius.
    hub_radius = _named(root / elastodyn, "HubRad")
    beam.distributed = _load(hub_radius)  # type: ignore[method-assign]
    note = {
        "elastodyn_blade": blade_file,
        "adjustments_applied": adjustments,
        "modulus_pa": modulus,
        "modulus_role": "E only splits the published EI; it is not a sized laminate",
        "torsion": "GJ is not in the blade file; J_t uses the smaller published bending stiffness",
        "outer_fibre_m": 0.5 * chord,
        "polar": "constant Cl 0.1, Cd 0.02, Cm 0; the blade polar is not in this run",
        "I_x": "I_x is a constant 1e-6 unused by the Euler-Bernoulli D",
        "mesh_retuned": False,
        "partial_safety_factors": None,
        "beam_element": beam.element_type,
        "flap_ei_root_nm2": float(0.5 * (flap[0] + flap[1])),
        "elastodyn_mass_kg": float(np.sum(0.5 * (mass[:-1] + mass[1:]) * np.diff(span))),
        "elastodyn_flap_ei_nm2": float(0.5 * (flap[0] + flap[1])),
    }
    if chosen.section_source == "coupled_6x6":
        beam, extra = _coupled_6x6(root, spec, blade, beam, chosen)
        note.update(extra)
    if chosen.rotation_terms == "added_mass":
        beam.added_mass, beam.buoyancy = _in_water(root, spec, blade, beam)
        note["added_mass"] = beam.added_mass.record()
        note["buoyancy"] = beam.buoyancy.record()
    return beam, hub, float(length), _published(root, spec), note


def _in_water(root: Path, spec: dict[str, Any], blade: str,
              beam: BeamModel) -> tuple[StripHeavePlates, Buoyancy]:
    """Each element's plate and buoyancy from the kernel blade of the catalogue's windIO file.

    The parked blade sits at the run's azimuth and pitch (``_AZIMUTH_DEG``,
    ``_PITCH_DEG``), in the run's fluid density and the site's gravity.
    """
    from ..geometry.blade import kernel_blade_from_windio
    from ..io.windio import read_windio

    path = _geometry_file(root, blade)
    if path is None:
        raise ValueError(
            f"rotation_terms='added_mass' needs the blade's geometry; {blade!r} has no "
            "windIO file in the catalogue")
    kernel = kernel_blade_from_windio(read_windio(path))
    z = np.asarray(beam.coordinates[:, 0], dtype=float)
    source = ("placeholder site density" if spec.get("density") == Site().rho
              else "rotor table density")
    sections = _kernel_z(kernel, 0.5 * (z[:-1] + z[1:]), z)
    rho = float(spec["density"])
    gravity = gravity_in_b(_AZIMUTH_DEG, Site().gravity, _PITCH_DEG)
    return (plates_from_kernel(kernel, sections, rho, source),
            buoyancy_from_kernel(kernel, sections, rho, gravity, source, _AZIMUTH_DEG))


def _kernel_z(kernel: Any, z: np.ndarray, nodes: np.ndarray) -> np.ndarray:
    """Beam positions ``z`` as the kernel blade's ``z``, matched in metres from the root.

    ElastoDyn's ``BlFract`` times ``TipRad - HubRad`` is metres from the blade
    root. A reference deck may lay its published stations (0 to 8.85 m, say)
    at those metres on a longer blade (9.0 m) and pad a last element that copies
    the tip, while the windIO loft is the published 8.85 m blade. So sections
    are matched in metres, and a position on the deck's padded last element
    takes the loft's tip section, as the deck takes the tip properties there.
    Running further past the loft tip is an error: the two blades would then
    differ by more than that padding.
    """
    zk = np.array([float(st.z) for st in kernel.stations])
    nodes = np.asarray(nodes, dtype=float)
    out = zk[0] + (np.asarray(z, dtype=float) - nodes[0])
    tip = float(zk[-1])
    past = zk[0] + (nodes[-1] - nodes[0]) - tip
    if past > 1.0e-6 and (nodes.size < 2 or zk[0] + (nodes[-2] - nodes[0]) > tip + 1.0e-6):
        raise ValueError(
            f"the beam runs {past:.3g} m past the kernel blade's tip ({tip:g} m) over more "
            "than its last element; the ElastoDyn and windIO blades differ in length")
    return np.minimum(out, tip)


def _geometry_file(root: Path, blade: str) -> Path | None:
    """The catalogue's first windIO file of ``blade`` (its outer shape; layers not needed)."""
    catalogue = yaml.safe_load((root / "catalogue.yaml").read_text(encoding="utf-8"))
    entry = catalogue.get("blades", {}).get(blade)
    if not isinstance(entry, dict):
        return None
    folder = root / str(entry.get("folder", ""))
    for item in entry.get("inputs") or []:
        if isinstance(item, dict) and item.get("format") == "windio":
            path = folder / str(item["file"])
            if path.is_file():
                return path
    return None


def _coupled_6x6(
        root: Path, spec: dict[str, Any], blade: str, scalar: BeamModel,
        chosen: ModelOptions,
) -> tuple[BeamModel, dict[str, Any]]:
    """Replace ElastoDyn scalars with ASM 6x6 sections, pretwist and taper."""
    from ..geometry.blade import kernel_blade_from_windio, placed_twist_rad
    from ..io.windio import read_windio
    from .beam_6x6 import (
        analysis_from_thin_walled,
        beam_from_analyses,
        blade_mass_kg,
        element_name,
        pretwist_rates,
        station_table,
        takes_pretwist,
        with_geometry,
    )

    path = _laminate_file(root, blade)
    if path is None:
        raise ValueError("coupled_6x6 needs a published laminate in the catalogue")
    kernel = kernel_blade_from_windio(read_windio(path))
    layers_of = kernel.blade_layers.segment_layers(kernel)
    book = kernel.blade_layers.book()
    z = np.asarray(scalar.coordinates[:, 0], dtype=float)
    z_mid = 0.5 * (z[:-1] + z[1:])
    # The cuts are the kernel's, already twisted; the rates come from the same twist,
    # at the same kernel positions.
    rates = pretwist_rates(scalar.coordinates, placed_twist_rad(kernel, _kernel_z(kernel, z, z)))
    analyses = []
    untapered: list[float] = []
    for i, zi in enumerate(_kernel_z(kernel, z_mid, z)):
        try:
            cut = kernel.section_at(float(zi))
            walls, laminates = _layered_section(cut, layers_of(cut), book.laminate)
            analysis, _thin = analysis_from_thin_walled(walls, laminates)
        except (ValueError, KeyError) as exc:
            raise ValueError(f"coupled_6x6 failed at z={float(zi):g}: {exc}") from exc
        # A rate at the cut, so a small step (1d-fem's blade jobs take the same one): over a
        # longer one the kernel places the wall points anew and the cuts do not match.
        step = 1.0e-3 * float(z[i + 1] - z[i])
        try:
            taper = _section_taper(kernel, float(zi), walls, laminates, step)
        except ValueError:
            taper = None
            untapered.append(float(z_mid[i]))
        # No pretwist here: 1d-fem applies the element rate to the assigned section.
        section = with_geometry(analysis, taper=taper)
        if not takes_pretwist(section, float(rates[i])):
            rates[i] = 0.0
        analyses.append(section)
    beam = beam_from_analyses(
        scalar.coordinates, analyses, scalar.distributed, scalar.outer_profile,
        element_type=element_name(chosen), pretwist_rate=rates)
    named0 = analyses[0] if analyses else None
    flap = None
    if named0 is not None:
        from .section_recovery import named_from_section
        flap = named_from_section(named0).get("EI_flap")
    return beam, {
        "section_source": "coupled_6x6",
        "beam_element": beam.element_type,
        "stations": station_table(analyses, z_mid.tolist()),
        "stations_without_taper_m": untapered,
        "blade_mass_kg": blade_mass_kg(analyses, scalar.coordinates),
        "flap_ei_root_nm2": flap,
        "modulus_role": "E=70e9 is not used; the 6x6 is the ply-book section",
        "torsion": "GJ is the anisotropic-section-model 6x6 term, not the J_t stand-in",
    }


def _layered_section(cut: Any, layers: Any, laminate_for: Any) -> tuple[Any, dict[int, Any]]:
    """``(section, laminates)`` of a kernel cut for the thin-walled analysis: one wall per
    mid-surface segment, each with the laminate of the layers that lie on it.

    ``layers`` is the cut's layer assignment (``BladeLayers.segment_layers``) and
    ``laminate_for(keys, thicknesses, z)`` a ply book's. Points are measured from the
    pitch axis, as ``thin_walled_from_cut`` does. A segment without a layer raises
    ``KeyError``.
    """
    from anisotropic_section_model.thin_walled.from_geometry import segment_laminates
    from anisotropic_section_model.thin_walled.laminate import WallLaminate
    from anisotropic_section_model.thin_walled.thin_walled_geometry import (
        MidlineGeometry,
        MidlineWall,
    )

    mid = cut.mid_surface()
    ids: dict[int, int] = {}
    laminates: dict[int, Any] = {}
    walls = []
    stacks = segment_laminates(cut, layers, laminate_for)
    for number, (segment, (_keys, stack)) in enumerate(
            zip(mid.segments, stacks, strict=True), start=1):
        if id(stack) not in ids:
            ids[id(stack)] = len(ids) + 1
            laminates[ids[id(stack)]] = WallLaminate(list(stack.plies), offset=float(stack.offset))
        walls.append(MidlineWall(number, segment.start + 1, segment.end + 1, ids[id(stack)]))
    return MidlineGeometry(_section_points(cut, walls), walls, laminates.keys()), laminates


def _section_points(cut: Any, walls: Sequence[Any]) -> dict[int, tuple[float, float]]:
    """The mid-surface points ``walls`` join, by number from 1, from the pitch axis."""
    used = {point for wall in walls for point in (wall.start, wall.end)}
    points = np.asarray(cut.mid_surface().points, dtype=float) - np.asarray(cut.offset, dtype=float)
    return {number: (float(x), float(y))
            for number, (x, y) in enumerate(points, start=1) if number in used}


def _section_taper(kernel: Any, z: float, section: Any, laminates: Mapping[int, Any],
                   step: float) -> Any:
    """Taper coupling of ``section`` (at ``z``) from the cuts at ``z -+ step``.

    The walls and laminates are the section's own; the cuts only say how its points move
    along the span. Where a cut's walls differ from the section's the step is halved, up
    to four times, then ``ValueError``.
    """
    from anisotropic_section_model.thin_walled.taper import section_taper
    from anisotropic_section_model.thin_walled.thin_walled_geometry import MidlineGeometry

    joins = [(wall.start, wall.end) for wall in section.walls]
    for h in step * 0.5 ** np.arange(5):
        cuts = [kernel.section_at(z - h), kernel.section_at(z + h)]
        if all([(s.start + 1, s.end + 1) for s in cut.mid_surface().segments] == joins
               for cut in cuts):
            start, end = (MidlineGeometry(_section_points(cut, section.walls), section.walls,
                                          laminates.keys()) for cut in cuts)
            return section_taper(start, end, laminates, 2.0 * float(h))
    raise ValueError(f"cuts either side of z={z:g} have other walls than the section there")


def _stored_fidelity(
        run: MatrixRun, note: Mapping[str, Any], chosen: ModelOptions, blade: str,
        published: Sequence[tuple[str, float]],
) -> dict[str, Any]:
    """Write Fidelity overlay from this dump. Reports read it; nothing is solved here."""
    from .beam_6x6 import fidelity_rungs, published_from_catalogue
    from .loss_fidelity import overlay_from_run
    from .rotation_terms import overlay_from_tracks as overlay_rotation
    from .shell_kinematics import overlay_from_tracks
    from .solid_section import overlay_from_comparison, overlay_from_dump, published_from_comparison

    peak = None
    freq = None
    for case in run.run_cases:
        track = case.tracks.get("beam_deflection")
        if isinstance(track, dict) and isinstance(track.get("peak_translation_m"), (int, float)):
            peak = float(track["peak_translation_m"])
            break
    for case in run.run_cases:
        vibration = case.tracks.get("blade_vibration")
        if not isinstance(vibration, dict):
            continue
        beam = vibration.get("beam")
        if isinstance(beam, dict):
            values = beam.get("frequencies_hz")
            if isinstance(values, list) and values and isinstance(values[0], (int, float)):
                freq = float(values[0])
                break
    mass = note.get("blade_mass_kg", note.get("elastodyn_mass_kg"))
    flap = note.get("flap_ei_root_nm2")
    extra: dict[str, dict[str, dict[str, float]]] = {}
    ed_mass = note.get("elastodyn_mass_kg")
    ed_flap = note.get("elastodyn_flap_ei_nm2")
    if chosen.section_source == "coupled_6x6" and isinstance(ed_mass, (int, float)):
        scalars = {"blade_mass_kg": float(ed_mass)}
        if isinstance(ed_flap, (int, float)):
            scalars["flapwise_ei_nm2"] = float(ed_flap)
        extra = {"section_source": {"elastodyn_scalars": scalars}}
    for stage, by_rung in overlay_from_tracks(run, chosen.shell_kinematics).items():
        extra.setdefault(stage, {}).update(by_rung)
    for stage, by_rung in overlay_from_run(run, chosen.loss_model).items():
        extra.setdefault(stage, {}).update(by_rung)
    for stage, by_rung in overlay_rotation(run, chosen.rotation_terms).items():
        extra.setdefault(stage, {}).update(by_rung)
    solid = overlay_from_dump(run)
    if not solid and note.get("solid_2d") is not None:
        solid = overlay_from_comparison(note.get("solid_2d"))
    for stage, by_rung in solid.items():
        extra.setdefault(stage, {}).update(by_rung)
    held = published_from_catalogue(blade)
    comparison = note.get("solid_2d")
    definition = run.blade_definition if isinstance(run.blade_definition, dict) else {}
    if comparison is None:
        comparison = definition.get("solid_2d")
    held.update(published_from_comparison(comparison))
    if published:
        held.setdefault("first_beam_frequency_hz", float(published[0][1]))
    overlay = fidelity_rungs(
        beam_theory=chosen.beam_theory,
        section_source=chosen.section_source,
        peak_beam_deflection_m=peak,
        first_beam_frequency_hz=freq,
        blade_mass_kg=float(mass) if isinstance(mass, (int, float)) else None,
        flapwise_ei_nm2=float(flap) if isinstance(flap, (int, float)) else None,
        extra=extra or None,
        published=held or None,
    )
    out: dict[str, Any] = {"fidelity": overlay}
    if isinstance(note.get("stations"), list):
        out["section_stations"] = note["stations"]
    if isinstance(mass, (int, float)):
        out["mass_kg"] = float(mass)
    if isinstance(flap, (int, float)):
        out["flap_ei_nm2"] = float(flap)
    return out


def _load(hub_radius: float):
    def distributed(case: object) -> np.ndarray:
        load = case.load  # type: ignore[attr-defined]
        radius = np.asarray(load["z_m"], dtype=float) - hub_radius
        rows = np.column_stack([
            radius, np.zeros_like(radius), np.zeros_like(radius),
            np.zeros_like(radius), np.asarray(load["force_x_n_per_m"], dtype=float),
            np.asarray(load["force_y_n_per_m"], dtype=float),
            np.asarray(load["pitch_moment_nm_per_m"], dtype=float),
            np.zeros_like(radius), np.zeros_like(radius),
        ])
        rows = rows[np.argsort(rows[:, 0])]
        keep = np.r_[True, np.diff(rows[:, 0]) > 1.0e-9]
        return rows[keep]

    return distributed


def _distributed(origin: float):
    def empty(case: object) -> np.ndarray:
        del case
        rows = np.zeros((2, 9))
        rows[:, 0] = (origin, origin + 1.0)
        return rows

    return empty


def _chord(root: Path, spec: dict[str, Any]) -> float:
    path = spec.get("aerodyn")
    if path is None or not (root / path).is_file():
        return 1.0
    _span, _twist, chord, _names = _aerodyn(root / path)
    return float(np.max(chord))


def _aerodyn(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    header = next(i for i, line in enumerate(lines) if "BlSpn" in line and "BlChord" in line)
    names = lines[header].split()
    span_i, twist_i, chord_i, foil_i = (names.index(name) for name in
                                        ("BlSpn", "BlTwist", "BlChord", "BlAFID"))
    span, twist, chord, foils = [], [], [], []
    for line in lines[header + 2:]:
        parts = line.split()
        if len(parts) <= foil_i or not _number(parts[0]):
            break
        span.append(float(parts[span_i]))
        twist.append(float(parts[twist_i]))
        chord.append(float(parts[chord_i]))
        foils.append(f"af{int(float(parts[foil_i]))}")
    return np.asarray(span), np.asarray(twist), np.asarray(chord), foils


def _elastodyn_blade(path: Path) -> tuple[
        np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, float]]:
    text = path.read_text(encoding="utf-8")
    adjustments = {name: _named(path, name) for name in ("AdjBlMs", "AdjFlSt", "AdjEdSt")}
    lines = text.splitlines()
    header = next(i for i, line in enumerate(lines) if "BlFract" in line and "FlpStff" in line)
    names = lines[header].split()
    columns = {name: names.index(name) for name in ("BlFract", "BMassDen", "FlpStff", "EdgStff")}
    rows = []
    for line in lines[header + 2:]:
        parts = line.split()
        if len(parts) <= columns["EdgStff"] or not _number(parts[0]):
            break
        names = ("BlFract", "FlpStff", "EdgStff", "BMassDen")
        rows.append([float(parts[columns[name]]) for name in names])
    table = np.asarray(rows, dtype=float)
    return table[:, 0], table[:, 1], table[:, 2], table[:, 3], adjustments


def _published(root: Path, spec: dict[str, Any]) -> list[tuple[str, float]]:
    path = spec.get("published")
    if path is None or not (root / path).is_file():
        return []
    doc = yaml.safe_load((root / path).read_text(encoding="utf-8"))
    found = []
    for row in doc.get("results", []):
        name = str(row.get("quantity", ""))
        if name.startswith("frequency") and isinstance(row.get("value"), (int, float)):
            found.append((name, float(row["value"])))
    return found


def _named(path: Path, name: str) -> float:
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[1] == name and _number(parts[0]):
            return float(parts[0])
    raise ValueError(f"{name} is not in {path.name}")


def _number(text: str) -> bool:
    try:
        float(text)
    except ValueError:
        return False
    return True
