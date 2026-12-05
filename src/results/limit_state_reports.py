"""Write the four limit-state reports from a saved matrix-run dump.

The dump is the file :meth:`~tidalshell.results.matrix_run.MatrixRun.dump`
writes after :func:`~tidalshell.results.limit_states.record_tracks`. Spanwise
deflection, ply locations, comparison envelopes, buckling modes and vibration
shapes are read from those slots. Identical solved cases collapse to one
operating point. An unsolved case keeps its stored reason. A life is not
computed: ``life_years`` and ``cycles_n`` stay as stored, and an S-N exponent
is not chosen here. GBT section modes are not in the dump, so the stability
report says they were not solved. A dump keeps every list. When a series is
absent, the report says that figure cannot be drawn until an uncut dump exists.
When the dump carries the stage tree, the performance report is written beside
the six from that tree. Folded timings are not expanded back into spans.
Model and Fidelity tables are read from the dump; a rung that was not run is
absent.

The result-levels archive (``tidalshell/result-levels@1``) is the data behind
these reports. This writer still reads the dump tracks for the four
limit-state pages. Each page also has a Solve quality and detail section that
cites stored archives and locators. The structural solve is not repeated.
Rungs or cells that are not stored are labelled absent.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from ..model_options import (
    DEFAULT_RUNGS,
    LABELS,
    ROLE_DEFAULT,
    ROLE_VARIANT,
    RUNGS,
    STAGES,
    ModelOptions,
)
from .commercial_rows import evaluate_commercial_rows, ply_mid_from_archive
from .limit_states import write_matrix_performance
from .matrix_run import STATUS_RUN, MatrixRun
from .result_levels import ResultLevelsArchive

_REPORTS = ("deflection", "strength", "stability", "fatigue")
_SHELL = "#1f4e79"
_BEAM = "#c47b2b"
_MARK = "#9b2c2c"
_PA = 1.0e6
_STAGE_TITLE = {
    "beam_theory": "Beam theory",
    "section_source": "Section source",
    "shell_kinematics": "Shell kinematics",
    "loss_model": "Loss model",
    "rotation_terms": "Rotation terms",
}
_STAGE_PACKAGE = {
    "beam_theory": "1d-fem",
    "section_source": "anisotropic-section-model",
    "shell_kinematics": "shell-fem",
    "loss_model": "bem",
    "rotation_terms": "1d-fem",
}
_FIDELITY_HEAD = (
    "| Rung | Value | Difference from default | "
    "Difference from commercial / published |"
)
_FIDELITY_RULE = "| --- | --- | --- | --- |"
_UNCUT = (
    "The spanwise flap, edge and twist plot, the strength station envelopes "
    "with the critical element, ply, face and station, the buckling mode along "
    "the span, and the per-case fatigue peaks cannot be drawn until an uncut "
    "dump exists."
)


def write_limit_state_reports(
        dump: str | Path, docs_dir: str | Path, media_dir: str | Path,
) -> dict[str, Path]:
    """Read ``dump`` and write the six reports and any depth figures.

    An existing ``{blade}-{track}.png`` in ``media_dir`` stays the first figure
    of that limit-state report and is not redrawn. Depth figures are written
    beside it when the dump holds the series they need. The structural solve is
    not run. Stored result-levels sidecars are read when the dump points at
    them. The executive summary cites the other five reports. The performance
    report is written in ``docs_dir`` when the dump has the stage tree. A dump
    without that tree does not gain one.
    """
    dump_path = Path(dump)
    run = MatrixRun.load(dump_path)
    docs = Path(docs_dir)
    media = Path(media_dir)
    docs.mkdir(parents=True, exist_ok=True)
    media.mkdir(parents=True, exist_ok=True)
    view = _View(run, media, dump_path)
    written: dict[str, Path] = {}
    pages = {
        "blade": _blade,
        "deflection": _deflection,
        "strength": _strength,
        "stability": _stability,
        "fatigue": _fatigue,
    }
    texts: dict[str, str] = {}
    for name in ("blade", *_REPORTS):
        texts[name] = pages[name](view)
        path = docs / f"{view.stem}-{name}.md"
        path.write_text(texts[name], encoding="utf-8")
        written[name] = path
    executive = docs / f"{view.stem}-executive.md"
    executive.write_text(_executive(view, texts), encoding="utf-8")
    written["executive"] = executive
    performance = write_matrix_performance(run, docs)
    if performance is not None:
        _inject_model_fidelity(performance, view)
        written["performance"] = performance
    return written


class _View:
    """Numbers read off one dump, shared by the four reports."""

    def __init__(self, run: MatrixRun, media: Path, dump: Path) -> None:
        self.run = run
        self.media = media
        self.dump_dir = dump.parent
        self.archives = _stored_archives(run, dump)
        self.stem = _stem(run.blade)
        self.title = run.blade.upper() if run.blade.isascii() else run.blade
        self.groups = _groups(run)
        self.unsolved = tuple(
            case for case in run.cases if case.status != STATUS_RUN)
        self.fatigue = run.fatigue if isinstance(run.fatigue, dict) else {}
        self.shell_note = self.fatigue.get("shell_model")
        self.beam_note = self.fatigue.get("beam_model")
        self.bem_error = _bem_error(run)
        definition = run.blade_definition
        self.definition = definition if isinstance(definition, dict) else {}

    def peak_figure(self, track: str) -> Path | None:
        path = self.media / f"{self.stem}-{track}.png"
        return path if path.is_file() else None

    def save(self, name: str, draw: Any) -> Path | None:
        plt = _pyplot()
        if plt is None:
            return None
        path = self.media / f"{self.stem}-{name}.png"
        figure = draw(plt)
        if figure is None:
            return None
        figure.savefig(path, dpi=140, bbox_inches="tight")
        plt.close(figure)
        return path


def _blade(view: _View) -> str:
    definition = view.definition
    parts = [
        f"# {view.title} blade",
        "",
        "The geometry and the ply book are the published blade definition. "
        "This report does not contain loads or limit-state results.",
        "",
        *_configuration(definition),
        "",
        _model_section(view),
        "",
        _fidelity_section(view, "blade"),
        "",
        "## Planform",
        "",
    ]
    if not definition:
        parts.append("The blade definition is not in this dump.")
        parts += ["", _solve_quality(view), ""]
        return "\n".join(parts)
    parts += _planform(view, definition)
    parts += ["", "## Profiles", "", _profiles(view, definition)]
    parts += ["", "## Ply book", "", _ply_book(definition)]
    parts += ["", _solve_quality(view), ""]
    return "\n".join(parts)


def _configuration(definition: Mapping[str, Any]) -> list[str]:
    """Length, rotor, and mesh from the blade definition. No result numbers."""
    lines = []
    length = definition.get("blade_length_m")
    if isinstance(length, (int, float)) and not isinstance(length, bool):
        shown = f"{float(length):.1f}" if float(length).is_integer() else _sig(float(length))
        lines.append(f"Blade length {shown} m.")
    mesh = definition.get("mesh")
    if isinstance(mesh, dict):
        sentence = _mesh_sentence(mesh)
        if sentence:
            lines.append(sentence)
    return lines


def _mesh_sentence(mesh: Mapping[str, Any]) -> str:
    bits = []
    edge = mesh.get("element_edge_m")
    count = mesh.get("n_elements")
    if isinstance(edge, (int, float)) and not isinstance(edge, bool):
        bits.append(f"element edge {_sig(float(edge))} m")
    if isinstance(count, int) and not isinstance(count, bool):
        bits.append(f"{count} shell elements")
    caps = mesh.get("caps_and_skin")
    pcomp = mesh.get("pcomp")
    has_layup = isinstance(caps, str) and isinstance(pcomp, str)
    if not bits and not has_layup:
        return ""
    sentence = "Mesh"
    if bits:
        sentence += ": " + ", ".join(bits)
    if has_layup:
        sentence += f". Caps and skin are {caps} with PCOMP {pcomp}."
    elif not sentence.endswith("."):
        sentence += "."
    return sentence


def _planform(view: _View, definition: Mapping[str, Any]) -> list[str]:
    lines = []
    diameter = definition.get("rotor_diameter_m")
    blades = definition.get("n_blades")
    if isinstance(diameter, (int, float)):
        lines.append(f"Rotor diameter {_sig(float(diameter))} m.")
    if isinstance(blades, int):
        lines.append(f"Number of blades {blades}.")
    stations = _column(definition, "stations_m")
    chord = _column(definition, "chord_m")
    twist = _column(definition, "twist_deg")
    if stations is None or chord is None or twist is None:
        lines.append("Chord and twist are not in the blade definition.")
        return lines
    lines += [
        "",
        "| Station (m) | Chord (m) | Twist (deg) | Aerofoil |",
        "| --- | --- | --- | --- |",
    ]
    names = definition.get("aerofoil")
    if not isinstance(names, list):
        names = []
    for index, station in enumerate(stations):
        foil = names[index] if index < len(names) else ""
        lines.append(
            f"| {_sig(float(station))} | {_at(chord, index)} | {_at(twist, index)} | {foil} |")
    figure = view.save("blade-planform", lambda plt: _plot_planform(plt, stations, chord, twist))
    if figure is not None:
        lines += ["", _image(figure, "Spanwise chord and twist")]
    return lines


def _profiles(view: _View, definition: Mapping[str, Any]) -> str:
    profiles = definition.get("profiles")
    if not isinstance(profiles, list) or not profiles:
        return "The aerofoil profiles are not in the blade definition."
    lines = ["| Profile | Relative thickness |", "| --- | --- |"]
    for profile in profiles:
        if not isinstance(profile, dict):
            continue
        thick = profile.get("rthick")
        shown = _sig(float(thick)) if isinstance(thick, (int, float)) else ""
        lines.append(f"| {profile.get('name', '')} | {shown} |")
    figure = view.save("blade-profiles", lambda plt: _plot_profiles(plt, profiles))
    if figure is not None:
        lines += ["", _image(figure, "Aerofoil profiles, unit chord")]
    return "\n".join(lines)


def _ply_book(definition: Mapping[str, Any]) -> str:
    book = definition.get("ply_book")
    if not isinstance(book, list) or not book:
        return "The ply book is not in the blade definition."
    lines = [
        "The published ply book is in the table below, "
        "by partition, material, angle and thickness.",
        "",
        "| Layer | Partition | Material | Angle (deg) | Thickness (m) |",
        "| --- | --- | --- | --- | --- |",
    ]
    for layer in book:
        if not isinstance(layer, dict):
            continue
        lines.append(
            f"| {layer.get('name', '')} | {layer.get('partition', '')} | "
            f"{layer.get('material', '')} | {_curve_text(layer.get('angle_deg'))} | "
            f"{_curve_text(layer.get('thickness_m'))} |")
    return "\n".join(lines)


def _curve_text(value: Any) -> str:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return _sig(float(value))
    if isinstance(value, dict):
        values = value.get("values")
        numeric = isinstance(values, list) and values
        numeric = numeric and all(isinstance(item, (int, float)) for item in values)
        if numeric:
            low, high = float(min(values)), float(max(values))
            if abs(high - low) <= 1e-12:
                return _sig(low)
            return f"{_sig(low)} to {_sig(high)}"
    return "unset"


def _plot_planform(plt: Any, stations: np.ndarray, chord: np.ndarray, twist: np.ndarray) -> Any:
    figure, axis = plt.subplots(figsize=(7.2, 3.6))
    axis.plot(stations, chord, color=_SHELL, label="chord")
    twin = axis.twinx()
    twin.plot(stations, twist, color=_BEAM, label="twist")
    axis.set_xlabel("Station (m)")
    axis.set_ylabel("Chord (m)")
    twin.set_ylabel("Twist (deg)")
    axis.legend(frameon=False, loc="upper left")
    twin.legend(frameon=False, loc="upper right")
    figure.tight_layout()
    return figure


def _plot_profiles(plt: Any, profiles: Sequence[Mapping[str, Any]]) -> Any:
    drawn = [
        item for item in profiles
        if isinstance(item, dict) and isinstance(item.get("xy"), list)
    ]
    if not drawn:
        return None
    figure, axis = plt.subplots(figsize=(7.2, 3.6))
    for profile in drawn:
        xy = np.asarray(profile["xy"], dtype=float)
        if xy.ndim != 2 or xy.shape[1] < 2:
            continue
        axis.plot(xy[:, 0], xy[:, 1], label=str(profile.get("name", "")))
    axis.set_aspect("equal", adjustable="box")
    axis.set_xlabel("x/c")
    axis.set_ylabel("y/c")
    axis.legend(frameon=False, fontsize=7)
    figure.tight_layout()
    return figure


def _executive(view: _View, texts: Mapping[str, str]) -> str:
    """One page. Every cited line is already in one of the other five reports."""
    blade = texts.get("blade", "")
    deflection = texts.get("deflection", "")
    strength = texts.get("strength", "")
    stability = texts.get("stability", "")
    fatigue = texts.get("fatigue", "")
    lines = [
        f"# {view.title} executive summary",
        "",
        "This page cites the blade configuration and the four limit-state reports. "
        "It adds no result.",
        "",
        _model_section(view),
        "",
        _fidelity_section(view, "executive"),
        "",
        _cite(blade, "Blade length"),
        _cite(blade, "Rotor diameter"),
        _cite(blade, "Number of blades"),
        _cite(blade, "published ply book"),
        "",
        "Deflection.",
        _cite(deflection, "Governing operating point"),
        _cite(deflection, "peak station"),
        _cite(deflection, "shell-to-beam ratio"),
        _cite(deflection, "The limit is"),
        _cite(deflection, "under the limit"),
        _cite(deflection, "over the limit"),
        "",
        "Strength.",
        _cite(strength, "highest finite index"),
        _cite(strength, "Hashin matches"),
        _cite(strength, "Maximum stress matches"),
        _cite(strength, "Tsai-Wu"),
        "",
        "Stability.",
        _cite(stability, "Shell load factor"),
        _cite(stability, "Beam load factor"),
        _cite(stability, "first shell frequency"),
        _cite(stability, "GBT section modes were not solved"),
        _cite(stability, "below every retained mode"),
        _cite(stability, "Mode shape MAC"),
        "",
        "Commercial.",
        _cite(deflection, "span, not tip only"),
        _cite(strength, "ply-mid"),
        "",
        "Fatigue.",
        _cite(fatigue, "separate design cases"),
        _cite(fatigue, "life_years is unset"),
        _cite(fatigue, "cycles_n is unset"),
        "",
        _solve_quality(view),
        "",
    ]
    return "\n".join(line for line in lines if line is not None)


def _cite(text: str, needle: str) -> str | None:
    for line in text.splitlines():
        if needle in line and not line.startswith("|") and not line.startswith("!"):
            return line
    return None


def _deflection(view: _View) -> str:
    group = _governing(view.groups, _deflection_peak)
    parts = [_heading(view, "deflection"), _front(view, page="deflection"), "",
             _case_table(view, "deflection")]
    parts += ["", _figure(view, "deflection", "Shell and beam peak deflection")]
    parts += ["", "## Spanwise flap, edge and twist", ""]
    if group is None:
        parts.append("No solved case stored a deflection.")
    else:
        parts += _deflection_body(view, group)
    parts += [
        "", _unsolved(view), "", _fatigue_unset(view), "",
        _commercial(view), "", _solve_quality(view), "",
    ]
    return "\n".join(parts)


def _deflection_body(view: _View, group: _Group) -> list[str]:
    shell = _track(group, "shell_deflection")
    beam = _track(group, "beam_deflection")
    lines = [f"Governing operating point: {_ids(group)}."]
    if _miss(shell) or _miss(beam):
        lines.append(_miss_line("Shell deflection", shell))
        lines.append(_miss_line("Beam deflection", beam))
        return lines
    stations = _column(shell, "stations_m")
    translation = _matrix(shell, "translation_m")
    if stations is None or translation is None:
        lines.append(
            "The stored deflection slots do not include stations_m, translation, "
            "rotation or twist. The spanwise figure cannot be drawn until an uncut "
            "dump exists. The structural solve was not repeated.")
        lines.append(_peak_line(shell, beam))
        return lines
    resultant = _resultant(translation)
    at = int(np.argmax(resultant))
    station = float(stations[at])
    length = _float(shell, "blade_length_m")
    limit = _float(shell, "limit_m")
    where = f"The peak station is {_sig(station)} m"
    if length and length > 0.0:
        where += f", {_sig(station / length)} of the {_sig(length)} m span"
    where += "."
    lines.append(where)
    if limit is not None:
        lines.append(f"The limit is {_sig(limit)} m, stated for the resultant translation.")
    miss = bool(shell.get("miss"))
    lines.append(
        f"The shell resultant at that station is {'over' if miss else 'under'} the limit "
        f"(`miss` is {str(miss).lower()}).")
    ratio = _ratio_at(stations, resultant, beam, station)
    if ratio is None:
        lines.append("The shell-to-beam ratio is not defined at that station.")
    else:
        lines.append(
            f"The shell-to-beam ratio of the resultant translation there is {_sig(ratio)}.")
    lines += ["", _motion_table(shell, beam), ""]
    figure = view.save("deflection-span", lambda plt: _plot_motion(plt, shell, beam, station))
    if figure is not None:
        lines.append(_image(figure, "Spanwise flap, edge and twist, with the peak station marked"))
    return lines


def _strength(view: _View) -> str:
    group = _governing(view.groups, _strength_rank)
    parts = [_heading(view, "strength"), _front(view, page="strength"), "",
             _case_table(view, "strength")]
    parts += ["", _figure(view, "strength", "Outer-ply and extreme-fibre comparison")]
    parts += ["", "## Station envelopes", ""]
    if group is None:
        parts.append("No solved case stored a strength result.")
    else:
        parts += _strength_body(view, group)
    parts += [
        "", _unsolved(view), "", _fatigue_unset(view), "",
        _commercial(view), "", _solve_quality(view), "",
    ]
    return "\n".join(parts)


def _strength_body(view: _View, group: _Group) -> list[str]:
    stress = _track(group, "outer_ply_clpt_stress")
    beam_stress = _track(group, "extreme_fibre_beam_stress")
    lines = [f"Governing operating point: {_ids(group)}."]
    compared = beam_stress.get("comparison") if isinstance(beam_stress, dict) else None
    if not isinstance(compared, dict):
        strain = _track(group, "extreme_fibre_beam_strain")
        compared = strain.get("comparison") if isinstance(strain, dict) else None
    if isinstance(compared, dict) and compared.get("miss"):
        lines.append(_miss_line("Comparison", compared))
    elif isinstance(compared, dict) and "stations_m" in compared:
        lines.append("Axial stress and strain envelopes are the stored station comparison.")
        difference = _difference_sentence(compared)
        if difference:
            lines.append(difference)
        lines += ["", _envelope_table(beam_stress, "extreme_fibre_beam_strain", group), ""]
        figure = view.save(
            "strength-envelope",
            lambda plt: _plot_envelopes(plt, group))
        if figure is not None:
            lines.append(_image(figure, "Shell and beam station envelopes for stress and strain"))
    else:
        lines.append(
            "The stored comparison does not include the station envelope. "
            "The strength figure cannot be drawn until an uncut dump exists. "
            "The structural solve was not repeated.")
        stress_gap = beam_stress.get("comparison") if isinstance(beam_stress, dict) else None
        difference = _difference_sentence(stress_gap if isinstance(stress_gap, dict) else None)
        if difference:
            lines.append(difference)
    lines += ["", _index_text(stress), "", _model_gap(view)]
    return lines


def _stability(view: _View) -> str:
    group = _governing(view.groups, _stability_rank)
    parts = [_heading(view, "stability"), _front(view, page="stability"), "",
             _case_table(view, "stability")]
    parts += ["", _figure(view, "stability", "Buckling load factors and blade frequencies")]
    parts += ["", "## Buckling mode and frequencies", ""]
    if group is None:
        parts.append("No solved case stored a stability result.")
    else:
        parts += _stability_body(view, group)
    parts += [
        "",
        "GBT section modes were not solved. They are not in this dump.",
        "",
        _rotor_sentence(group),
        _frequency_gate(view),
        _rpm_sentence(view),
        "",
        _unsolved(view),
        "",
        _fatigue_unset(view),
        "",
        _commercial(view),
        "",
        _solve_quality(view),
        "",
    ]
    return "\n".join(parts)


def _stability_body(view: _View, group: _Group) -> list[str]:
    buckle = _track(group, "buckling")
    vibration = _track(group, "blade_vibration")
    lines = [f"Governing operating point: {_ids(group)}."]
    shell_b = buckle.get("shell") if isinstance(buckle, dict) else None
    beam_b = buckle.get("beam") if isinstance(buckle, dict) else None
    lines.append(_factor_line("Shell", shell_b))
    lines.append(_factor_line("Beam", beam_b))
    figure = view.save("stability-factors", lambda plt: _plot_factors(plt, view.groups))
    if figure is not None:
        lines += ["", _image(
            figure, "Buckling load factors on a logarithmic axis"), ""]
    mode_figure = view.save("stability-mode", lambda plt: _plot_modes(plt, group))
    if mode_figure is None:
        lines.append(
            "The stored buckling slots do not include a mode vector that lines up "
            "with the span stations. The mode along the span cannot be drawn until "
            "an uncut dump exists. The structural solve was not repeated.")
    else:
        lines.append("The first stored buckling mode is drawn along the span.")
        lines += ["", _mode_table(group), ""]
        lines.append(_image(mode_figure, "First shell and beam buckling mode along the span"))
    freq = view.save("stability-frequencies", lambda plt: _plot_frequencies(plt, vibration))
    lines += ["", _frequency_table(vibration), ""]
    paired = _first_frequencies(vibration)
    if paired:
        lines.append(paired)
    if freq is not None:
        lines.append(_image(freq, "Paired shell and beam blade frequencies"))
    return lines


def _fatigue(view: _View) -> str:
    parts = [_heading(view, "fatigue"), _front(view, page="fatigue"), ""]
    parts.append(
        "The solved cases are separate design cases. They are not a cycle history.")
    parts += ["", _case_table(view, "fatigue")]
    parts += ["", _figure(view, "fatigue", "Fatigue peaks and the unset life")]
    parts += ["", "## Per-case peaks", ""]
    shell = view.fatigue.get("shell") if isinstance(view.fatigue.get("shell"), dict) else {}
    beam = view.fatigue.get("beam") if isinstance(view.fatigue.get("beam"), dict) else {}
    history = _history(shell, beam)
    peaked = [row for row in history if "shell" in row or "beam" in row]
    if peaked:
        parts.append(_history_table(peaked))
        figure = view.save("fatigue-cases", lambda plt: _plot_history(plt, peaked))
        if figure is not None:
            parts += ["", _image(figure, "Per-case peak stress")]
    else:
        parts.append(
            "The stored fatigue record does not include the per-case peak stresses. "
            "The per-case figure cannot be drawn until an uncut dump exists. "
            "The structural solve was not repeated.")
        parts.append(
            f"Shell peak stress {_stress(shell.get('peak_stress_pa'))}. "
            f"Beam peak stress {_stress(beam.get('peak_stress_pa'))}. "
            f"History length {_history_length(shell)}.")
    parts += ["", _fatigue_unset(view), "", _unsolved(view), "", _solve_quality(view), ""]
    return "\n".join(parts)


_LADDER_CHECKS = (
    "gauss_integrates_to_element",
    "element_sums_to_total",
    "total_equals_half_work",
    "reactions_balance_applied",
    "nodal_recovers_gauss",
)


def _commercial(view: _View) -> str:
    """Stored Abaqus / MYSTRAN / published rows. Missing files stay absent."""
    block = _commercial_block(view)
    lines = [
        "## Commercial comparison",
        "",
        "Commercial comparison uses stored Abaqus ODB or MYSTRAN OP2 files only. "
        "The structural solve was not repeated. Deflection is the profile along "
        "the span, not tip only. A CalculiX .frd reader is not added.",
        "",
        "### Mode shape MAC",
        "",
        *_mac_table(block),
        "",
        "### Span deflection profile",
        "",
        *_span_table(block),
        "",
        "### MYSTRAN ply-mid stress",
        "",
        *_ply_mid_table(block),
        "",
        "### Published distributed data",
        "",
        *_published_table(block),
    ]
    return "\n".join(lines)


def _commercial_block(view: _View) -> dict[str, Any]:
    modes, hz = _dump_shell_modes(view)
    stations, translation = _dump_shell_span(view)
    ply: list[dict[str, Any]] = []
    for _key, _rel, archive in view.archives:
        ply.extend(ply_mid_from_archive(archive))
    return evaluate_commercial_rows(
        search_roots=(view.dump_dir,),
        shell_modes=modes,
        shell_frequencies_hz=hz,
        shell_stations_m=stations,
        shell_translation_m=translation,
        shell_ply_mid=ply or None,
    )


def _dump_shell_modes(
        view: _View,
) -> tuple[np.ndarray | None, list[float] | None]:
    group = _governing(view.groups, _stability_rank)
    if group is None:
        return None, None
    vibration = _track(group, "blade_vibration")
    shell = vibration.get("shell") if isinstance(vibration, dict) else None
    if not isinstance(shell, dict):
        return None, None
    raw = shell.get("modes")
    if raw is None:
        return None, None
    array = np.asarray(raw, dtype=float)
    if array.size == 0:
        return None, None
    freqs = shell.get("frequencies_hz")
    hz = [float(v) for v in freqs] if isinstance(freqs, list) else None
    return array, hz


def _dump_shell_span(
        view: _View,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    group = _governing(view.groups, _deflection_peak)
    if group is None:
        return None, None
    shell = _track(group, "shell_deflection")
    stations = _column(shell, "stations_m")
    translation = _matrix(shell, "translation_m")
    return stations, translation


def _mac_table(block: Mapping[str, Any]) -> list[str]:
    headers = ("Mode", "Shell Hz", "MAC", "Source", "Archive", "Locator")
    mac_block = block.get("mac") if isinstance(block.get("mac"), dict) else {}
    pairs = mac_block.get("pairs") if isinstance(mac_block.get("pairs"), list) else []
    rows: list[tuple[str, ...]] = []
    for pair in pairs:
        if not isinstance(pair, dict):
            continue
        rows.append((
            _plain(pair.get("mode")),
            _plain(pair.get("shell_frequency_hz")),
            _plain(pair.get("mac")),
            _plain(pair.get("source")),
            _archive_cell(str(pair.get("archive") or "absent")),
            _plain(pair.get("locator")) if pair.get("locator") else "locator absent",
        ))
    if not rows:
        reason = mac_block.get("reason") if isinstance(mac_block, dict) else None
        note = reason if isinstance(reason, str) and reason else "absent"
        rows.append(("absent", note, "absent", "absent", "absent", "locator absent"))
    return _markdown_table(headers, rows)


def _span_table(block: Mapping[str, Any]) -> list[str]:
    headers = (
        "Station (m)", "Shell (m)", "Commercial (m)", "Relative", "Archive", "Locator",
    )
    span = block.get("span_deflection") if isinstance(block.get("span_deflection"), dict) else {}
    stations = span.get("stations") if isinstance(span.get("stations"), list) else []
    rows: list[tuple[str, ...]] = []
    for row in stations:
        if not isinstance(row, dict):
            continue
        locator = row.get("locator") if isinstance(row.get("locator"), dict) else None
        rows.append((
            _plain(row.get("station_m")),
            _plain(row.get("shell_m")),
            _plain(row.get("commercial_m")),
            _plain(row.get("relative")),
            _archive_cell(str(row.get("archive") or "absent")),
            _locator_text(locator),
        ))
    if not rows:
        reason = span.get("reason") if isinstance(span, dict) else None
        note = reason if isinstance(reason, str) and reason else "absent"
        rows.append((note, "absent", "absent", "absent", "absent", "locator absent"))
    return _markdown_table(headers, rows)


def _ply_mid_table(block: Mapping[str, Any]) -> list[str]:
    headers = (
        "Element", "Ply", "Relative", "Archive", "Locator",
    )
    ply = block.get("ply_mid") if isinstance(block.get("ply_mid"), dict) else {}
    pairs = ply.get("pairs") if isinstance(ply.get("pairs"), list) else []
    rows: list[tuple[str, ...]] = []
    for pair in pairs:
        if not isinstance(pair, dict):
            continue
        locator = pair.get("locator") if isinstance(pair.get("locator"), dict) else None
        rows.append((
            _plain(pair.get("element_id")),
            _plain(pair.get("ply_index")),
            _plain(pair.get("relative")),
            _archive_cell(str(pair.get("archive") or "absent")),
            _locator_text(locator),
        ))
    if not rows:
        reason = ply.get("reason") if isinstance(ply, dict) else None
        note = reason if isinstance(reason, str) and reason else "absent"
        rows.append((note, "absent", "absent", "absent", "locator absent"))
    return _markdown_table(headers, rows)


def _published_table(block: Mapping[str, Any]) -> list[str]:
    headers = ("Dataset", "Status", "Source", "Locator")
    published = block.get("published") if isinstance(block.get("published"), dict) else {}
    frd = block.get("calculix_frd") if isinstance(block.get("calculix_frd"), dict) else {}
    rows: list[tuple[str, ...]] = []
    for key, raw in published.items():
        item = raw if isinstance(raw, dict) else {}
        label = str(item.get("label", key))
        status = item.get("status")
        reason = item.get("reason")
        source = item.get("source")
        if status == "loaded":
            cell = _plain(source) if source else "held"
        elif isinstance(reason, str) and reason:
            cell = f"absent ({reason})"
        else:
            cell = "absent"
        rows.append((label, "loaded" if status == "loaded" else "absent", cell, "locator absent"))
    frd_reason = frd.get("reason") if isinstance(frd.get("reason"), str) else "absent"
    rows.append((
        "CalculiX .frd", "absent",
        f"absent ({frd_reason})" if frd_reason != "absent" else "absent",
        "locator absent",
    ))
    return _markdown_table(headers, rows)


def _stored_archives(
        run: MatrixRun, dump: Path,
) -> tuple[tuple[str, str, ResultLevelsArchive], ...]:
    """Load sidecars the dump already points at. The solvers are not called."""
    pointers = run.result_levels
    if not pointers:
        return ()
    found: list[tuple[str, str, ResultLevelsArchive]] = []
    for key in sorted(pointers):
        rel = pointers[key]
        path = dump.parent / rel
        if not path.is_file():
            continue
        found.append((key, rel, ResultLevelsArchive.load(path)))
    return tuple(found)


def _solve_quality(view: _View) -> str:
    """Four stored-archive blocks. Missing rungs stay labelled absent."""
    lines = [
        "## Solve quality and detail",
        "",
        "The numbers are the stored result-levels archives beside this dump. "
        "The structural solve was not repeated. Each table cites the archive "
        "and the locator it was drawn from. A rung or cell that is not stored "
        "is labelled absent. Model and Fidelity rungs are not added.",
        "",
        "### Consistency ladder",
        "",
        "The consistency ladder is a reported block, not a gate.",
        "",
        *_ladder_table(view),
        "",
        "### Through-stack critical ply",
        "",
        "Through-stack critical ply sits beside the outer-face row. "
        "No allowable or partial factor is added.",
        "",
        *_ply_stack_table(view),
        "",
        "### Shell against beam at the ply point",
        "",
        *_ply_point_table(view),
        "",
        "### Energy by region and mode",
        "",
        *_energy_table(view),
    ]
    return "\n".join(lines)


def _ladder_table(view: _View) -> list[str]:
    headers = ("Case", "Check", "Relative", "Max abs", "Archive", "Locator")
    rows: list[tuple[str, ...]] = []
    for key, rel, archive in view.archives:
        block = archive.index.get("consistency")
        if not isinstance(block, dict):
            continue
        checks = block.get("checks")
        if not isinstance(checks, dict):
            checks = {}
        names = [name for name in _LADDER_CHECKS if name in checks]
        names += [name for name in checks if name not in names]
        sweep = block.get("mesh_sweep")
        for name in names:
            check = checks.get(name)
            payload = check if isinstance(check, dict) else {}
            rows.append((
                key, name, _check_relative(payload), _check_max_abs(payload),
                _archive_cell(rel), "locator absent",
            ))
        if isinstance(sweep, dict):
            status = sweep.get("status")
            reason = sweep.get("reason")
            cell = "absent" if status == "absent" else _plain(status)
            if isinstance(reason, str) and reason and cell == "absent":
                cell = f"absent ({reason})"
            rows.append((
                key, "mesh_sweep", cell, "absent",
                _archive_cell(rel), "locator absent",
            ))
        pin = block.get("pin_includes_pr71")
        if isinstance(pin, bool):
            rows.append((
                key, "pin_includes_pr71", "true" if pin else "false", "absent",
                _archive_cell(rel), "locator absent",
            ))
    if not rows:
        return _absent_table(headers)
    return _markdown_table(headers, rows)


def _ply_stack_table(view: _View) -> list[str]:
    headers = (
        "Case", "Face", "Station (m)", "Region", "Element", "Ply",
        "Through-thickness (m)", "Source", "Index", "Stress (Pa)",
        "Archive", "Locator",
    )
    rows: list[tuple[str, ...]] = []
    for key, rel, archive in view.archives:
        maps = archive.index.get("energy_maps")
        if not isinstance(maps, dict):
            continue
        strength = maps.get("strength")
        if not isinstance(strength, dict):
            continue
        if strength.get("status") == "absent":
            rows.append((
                key, _absent_note(strength), "absent", "absent", "absent",
                "absent", "absent", "absent", "absent", "absent",
                _archive_cell(rel), "locator absent",
            ))
            continue
        for face in ("through_stack", "outer_face"):
            row = strength.get(face)
            if not isinstance(row, dict):
                rows.append((
                    key, face, "absent", "absent", "absent", "absent",
                    "absent", "absent", "absent", "absent",
                    _archive_cell(rel), "locator absent",
                ))
                continue
            rows.append((
                key, face, _plain(row.get("station_m")), _plain(row.get("region")),
                _plain(row.get("element_id")), _plain(row.get("ply_index")),
                _plain(row.get("through_thickness_m")), _plain(row.get("source")),
                _plain(row.get("index")), _plain(row.get("stress_magnitude_pa")),
                _archive_cell(rel), _locator_text(row),
            ))
    if not rows:
        return _absent_table(headers)
    return _markdown_table(headers, rows)


def _ply_point_table(view: _View) -> list[str]:
    headers = (
        "Case", "Station (m)", "Region", "Ply", "Through-thickness (m)",
        "Relative", "Archive", "Locator",
    )
    rows: list[tuple[str, ...]] = []
    for key, rel, archive in view.archives:
        block = _ply_point_block(archive.index)
        if block is None:
            continue
        if block.get("status") == "absent":
            rows.append((
                key, _absent_note(block), "absent", "absent", "absent", "absent",
                _archive_cell(rel), "locator absent",
            ))
            continue
        pairs = block.get("pairs")
        if not isinstance(pairs, list) or not pairs:
            n_pairs = block.get("n_pairs")
            rows.append((
                key, "absent", "absent", "absent", "absent",
                _plain(n_pairs) if n_pairs is not None else "absent",
                _archive_cell(rel), "locator absent",
            ))
            continue
        for pair in pairs:
            if not isinstance(pair, dict):
                continue
            rows.append((
                key, _plain(pair.get("station_m")), _plain(pair.get("region")),
                _plain(pair.get("ply_index")), _plain(pair.get("through_thickness_m")),
                _plain(pair.get("relative")), _archive_cell(rel), _locator_text(pair),
            ))
        rotor = block.get("catalogue_rotor")
        if isinstance(rotor, dict) and rotor.get("status") == "absent":
            rows.append((
                key, "catalogue_rotor", _absent_note(rotor), "absent", "absent", "absent",
                _archive_cell(rel), "locator absent",
            ))
    if not rows:
        return _absent_table(headers)
    return _markdown_table(headers, rows)


def _energy_table(view: _View) -> list[str]:
    headers = (
        "Case", "Kind", "Mode", "Region", "Part", "Energy (J)", "Archive", "Locator",
    )
    rows: list[tuple[str, ...]] = []
    for key, rel, archive in view.archives:
        maps = archive.index.get("energy_maps")
        if not isinstance(maps, dict):
            continue
        static = _as_map(maps.get("static"))
        if static.get("status") == "absent":
            rows.append((
                key, "static", "absent", "absent", _absent_note(static), "absent",
                _archive_cell(rel), "locator absent",
            ))
        else:
            by_region = _as_map(static.get("by_region"))
            parts = static.get("parts") if isinstance(static.get("parts"), list) else []
            for region, payload in sorted(by_region.items()):
                if not isinstance(payload, dict):
                    continue
                names = [str(part) for part in parts if part in payload] or [
                    name for name in payload if name != "n"]
                for part in names:
                    locator = {"region": region}
                    station = _region_station(static, region)
                    if station is not None:
                        locator["station_m"] = station
                    rows.append((
                        key, "static", "absent", str(region), str(part),
                        _plain(payload.get(part)), _archive_cell(rel),
                        _locator_text(locator),
                    ))
        modal = _as_map(maps.get("modal"))
        for side in ("shell", "beam"):
            block = modal.get(side)
            if not isinstance(block, dict):
                continue
            if block.get("status") != "loaded":
                rows.append((
                    key, f"modal {side}", "absent", "absent",
                    _absent_note(block), "absent",
                    _archive_cell(rel), "locator absent",
                ))
                continue
            for mode in block.get("modes") or ():
                if not isinstance(mode, dict):
                    continue
                mode_id = mode.get("mode")
                regions = mode.get("by_region")
                if not isinstance(regions, dict) or not regions:
                    rows.append((
                        key, f"modal {side}", _plain(mode_id), "absent", "absent",
                        _plain(mode.get("energy")), _archive_cell(rel), "locator absent",
                    ))
                    continue
                for region, payload in sorted(regions.items()):
                    energy = (
                        payload.get("energy") if isinstance(payload, dict) else payload)
                    rows.append((
                        key, f"modal {side}", _plain(mode_id), str(region), "strain",
                        _plain(energy), _archive_cell(rel),
                        _locator_text({"region": str(region)}),
                    ))
        for name in ("catalogue_static", "catalogue_modal"):
            cell = maps.get(name)
            if not isinstance(cell, dict):
                continue
            note = _absent_note(cell) if cell.get("status") == "absent" else _plain(
                cell.get("status"))
            rows.append((
                key, name, "absent", "absent", note, "absent",
                _archive_cell(rel), "locator absent",
            ))
    if not rows:
        return _absent_table(headers)
    return _markdown_table(headers, rows)


def _ply_point_block(index: Mapping[str, Any]) -> dict[str, Any] | None:
    raw = index.get("ply_point_comparison")
    if isinstance(raw, dict):
        return raw
    nested = index.get("section_recovery")
    if isinstance(nested, dict):
        for key in ("ply_point_comparison", "ply_point"):
            block = nested.get(key)
            if isinstance(block, dict):
                return block
    return None


def _region_station(static: Mapping[str, Any], region: str) -> float | None:
    span = static.get("by_span")
    if not isinstance(span, list):
        return None
    stations: list[float] = []
    for row in span:
        if not isinstance(row, dict) or region not in row:
            continue
        station = row.get("station_m")
        if isinstance(station, (int, float)) and not isinstance(station, bool):
            stations.append(float(station))
    if not stations:
        return None
    return float(sum(stations) / len(stations))


def _as_map(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _absent_note(block: Mapping[str, Any]) -> str:
    reason = block.get("reason")
    if isinstance(reason, str) and reason:
        return f"absent ({reason})"
    return "absent"


def _check_relative(check: Mapping[str, Any]) -> str:
    if check.get("absent"):
        reason = check.get("reason")
        if isinstance(reason, str) and reason:
            return f"absent ({reason})"
        return "absent"
    return _plain(check.get("relative"))


def _check_max_abs(check: Mapping[str, Any]) -> str:
    if check.get("absent"):
        return "absent"
    return _plain(check.get("max_abs"))


def _plain(value: Any) -> str:
    if value is None:
        return "absent"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return _sig(float(value))
    if isinstance(value, str) and value:
        return value
    return "absent"


def _archive_cell(rel: str) -> str:
    return f"`{rel}`"


def _locator_text(row: Mapping[str, Any] | None) -> str:
    if not isinstance(row, Mapping):
        return "locator absent"
    parts: list[str] = []
    station = row.get("station_m")
    if isinstance(station, (int, float)) and not isinstance(station, bool):
        parts.append(f"station {_sig(float(station))} m")
    region = row.get("region")
    if isinstance(region, str) and region:
        parts.append(f"region {region}")
    element = row.get("element_id")
    if isinstance(element, (int, float)) and not isinstance(element, bool):
        parts.append(f"element {int(element)}")
    gauss = row.get("gauss_index")
    gauss_ok = isinstance(gauss, (int, float)) and not isinstance(gauss, bool)
    if gauss_ok and int(gauss) >= 0:
        parts.append(f"Gauss {int(gauss)}")
    ply = row.get("ply_index")
    if isinstance(ply, (int, float)) and not isinstance(ply, bool) and int(ply) >= 0:
        parts.append(f"ply {int(ply)}")
    through = row.get("through_thickness_m")
    if isinstance(through, (int, float)) and not isinstance(through, bool):
        parts.append(f"through-thickness {_sig(float(through))} m")
    return ", ".join(parts) if parts else "locator absent"


def _absent_table(headers: Sequence[str]) -> list[str]:
    cells = ["absent"] * (len(headers) - 1) + ["locator absent"]
    return _markdown_table(headers, [tuple(cells)])


def _markdown_table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return lines


def _heading(view: _View, track: str) -> str:
    return (
        f"# {view.title} {track}\n\n"
        "The numbers are the saved matrix run. The structural solve was not repeated.")


def _front(view: _View, *, results: bool = True, page: str = "deflection") -> str:
    lines = ["", _model_section(view), "", _fidelity_section(view, page), ""]
    length, limit = _length_limit(view)
    if length is not None:
        if float(length).is_integer():
            lines.append(f"Blade length {float(length):.1f} m.")
        else:
            lines.append(f"Blade length {_sig(length)} m.")
    if limit is not None:
        if length is not None and abs(limit - 0.1 * length) <= 1.0e-9:
            lines.append(f"Deflection limit {float(limit):.2f} m.")
        else:
            lines.append(f"Deflection limit {_sig(limit)} m.")
    if isinstance(view.shell_note, str) and view.shell_note:
        lines.append(view.shell_note)
    if isinstance(view.beam_note, dict):
        lines.append(_beam_sentence(view.beam_note))
    elif isinstance(view.beam_note, str) and view.beam_note:
        lines.append(view.beam_note)
    lines.append("Partial safety factors are absent.")
    placeholders = _site_placeholders(view)
    if placeholders:
        lines.append(placeholders)
    if results:
        station = _critical_station(view)
        if station:
            lines.append(station)
    if view.bem_error:
        lines.append(f"The stored bem error is: {view.bem_error}.")
        if "2.35" in view.bem_error:
            lines.append("That is the bem station at z = 2.35 m that did not converge.")
    if results and _series_cut(view):
        lines.append(_UNCUT)
    return "\n".join(lines)


def _inject_model_fidelity(path: Path, view: _View) -> None:
    """Insert Model and Fidelity after the performance intro. Does not solve."""
    text = path.read_text(encoding="utf-8")
    block = _model_section(view) + "\n\n" + _fidelity_section(view, "performance")
    marker = "\n## "
    at = text.find(marker)
    if at == -1:
        text = text.rstrip() + "\n\n" + block + "\n"
    else:
        text = text[:at] + "\n\n" + block + text[at:]
    path.write_text(text, encoding="utf-8")


def _model_section(view: _View) -> str:
    """The recorded model block: rung used, held rungs, suite commits."""
    record = _model_record(view)
    revisions = _revisions(view)
    lines = [
        "## Model",
        "",
        "The recorded model block from this dump. The structural solve was not repeated.",
        "",
        "| Stage | Rung used | Role | Held rungs | Suite commit |",
        "| --- | --- | --- | --- | --- |",
    ]
    for stage in STAGES:
        selected = _selected(record, stage)
        block = record.get(stage) if isinstance(record.get(stage), dict) else {}
        role = block.get("role") if isinstance(block, dict) else None
        if not isinstance(role, str) or not role:
            role = ROLE_DEFAULT if selected == DEFAULT_RUNGS[stage] else ROLE_VARIANT
        held = block.get("held") if isinstance(block, dict) else None
        if not isinstance(held, list) or not all(isinstance(item, str) for item in held):
            held = list(RUNGS[stage])
        commit = revisions.get(_STAGE_PACKAGE[stage]) or "absent"
        lines.append(
            f"| {_STAGE_TITLE[stage]} | {selected} | {role} | {', '.join(held)} | {commit} |")
    lines.append("")
    for stage in STAGES:
        selected = _selected(record, stage)
        block = record.get(stage) if isinstance(record.get(stage), dict) else {}
        label = block.get("label") if isinstance(block, dict) else None
        if not isinstance(label, str) or not label:
            label = LABELS.get((stage, selected), "")
        if label:
            text = label if label.endswith(".") else f"{label}."
            lines.append(f"{_STAGE_TITLE[stage]}: {text}")
    if revisions:
        lines += ["", "| Package | Commit |", "| --- | --- |"]
        for name in sorted(revisions):
            lines.append(f"| {name} | {revisions[name]} |")
    return "\n".join(lines)


def _fidelity_section(view: _View, page: str) -> str:
    """One table per governing quantity. Unrun rungs stay absent."""
    record = _model_record(view)
    lines = [
        "## Fidelity",
        "",
        "Each table is one governing quantity. A rung that was not run on this dump "
        "is absent. Reports read stored results only.",
    ]
    if page == "executive":
        lines += ["", _executive_fidelity(view, record)]
        return "\n".join(lines)
    for title, stage, key, value, published in _fidelity_quantities(view, page):
        selected = _selected(record, stage)
        lines += ["", f"### {title}", "",
                  _rung_table(view, stage, selected, key, value, published)]
    return "\n".join(lines)


def _rung_table(
        view: _View, stage: str, selected: str, key: str, value: float | None,
        published: float | None,
) -> str:
    default = DEFAULT_RUNGS[stage]
    default_value = _rung_value(view, stage, default, key, value if selected == default else None)
    lines = [_FIDELITY_HEAD, _FIDELITY_RULE]
    for rung in RUNGS[stage]:
        name = f"{rung} (default)" if rung == default else rung
        held = _rung_value(view, stage, rung, key, value if rung == selected else None)
        if held is None:
            lines.append(f"| {name} | absent | absent | absent |")
            continue
        shown = _sig(held)
        if rung == default:
            delta_default = "0"
        elif default_value is None:
            delta_default = "absent"
        else:
            delta_default = _sig(held - default_value)
        delta_pub = "absent" if published is None else _sig(held - published)
        lines.append(f"| {name} | {shown} | {delta_default} | {delta_pub} |")
    return "\n".join(lines)


def _executive_fidelity(view: _View, record: Mapping[str, Any]) -> str:
    lines = [
        "Per limit state: the governing value at the default rung and at the "
        "highest rung this dump holds.",
        "",
        "| Limit state | Quantity | Default rung | Default value | Highest rung run | "
        "Highest value | Difference | Location |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for limit, title, stage, value, location in _executive_rows(view):
        selected = _selected(record, stage)
        default = DEFAULT_RUNGS[stage]
        highest = selected
        highest_value = "unset" if value is None else _sig(value)
        if selected == default and value is not None:
            default_value = highest_value
            diff = "0"
        elif selected == default:
            default_value = "unset"
            diff = "unset"
        else:
            default_value = "absent"
            diff = "absent"
        loc = location if location else "unset"
        lines.append(
            f"| {limit} | {title} | {default} | {default_value} | {highest} | "
            f"{highest_value} | {diff} | {loc} |")
    lines += [
        "",
        "Rungs not yet run stay absent.",
        "",
        "| Stage | Rung | Value |",
        "| --- | --- | --- |",
    ]
    for stage in STAGES:
        selected = _selected(record, stage)
        for rung in RUNGS[stage]:
            if rung == selected:
                continue
            lines.append(f"| {stage} | {rung} | absent |")
    return "\n".join(lines)


def _fidelity_quantities(
        view: _View, page: str,
) -> list[tuple[str, str, str, float | None, float | None]]:
    if page == "blade":
        return [
            ("Blade mass (kg)", "section_source", "blade_mass_kg",
             _definition_float(view, "mass_kg", "blade_mass_kg"),
             _overlay_published(view, "blade_mass_kg")),
            ("Flapwise EI (N m^2)", "section_source", "flapwise_ei_nm2",
             _definition_float(view, "flap_ei_nm2", "ei_flap_nm2"),
             _overlay_published(view, "flapwise_ei_nm2")),
        ]
    if page == "deflection":
        return [
            ("Peak shell deflection (m)", "shell_kinematics", "peak_shell_deflection_m",
             _track_float(view, _deflection_peak, "shell_deflection", "peak_translation_m"),
             None),
            ("Peak beam deflection (m)", "beam_theory", "peak_beam_deflection_m",
             _track_float(view, _deflection_peak, "beam_deflection", "peak_translation_m"),
             None),
        ]
    if page == "strength":
        return [
            ("Peak Hashin index", "shell_kinematics", "peak_hashin",
             _peak_index(view), None),
            ("Peak beam vs shell stress difference (MPa)", "beam_theory",
             "peak_stress_gap_mpa", _peak_stress_gap_mpa(view), None),
        ]
    if page == "stability":
        beam_hz = _overlay_published(view, "first_beam_frequency_hz")
        if beam_hz is None:
            beam_hz = _published_hz(view, "beam")
        return [
            ("First shell frequency (Hz)", "shell_kinematics", "first_shell_frequency_hz",
             _first_hz(view, "shell"), _published_hz(view, "shell")),
            ("First beam frequency (Hz)", "beam_theory", "first_beam_frequency_hz",
             _first_hz(view, "beam"), beam_hz),
            ("Shell buckling load factor", "shell_kinematics", "shell_buckling_load_factor",
             _shell_buckling_factor(view), None),
            ("First beam frequency with rotation terms (Hz)", "rotation_terms",
             "first_beam_frequency_hz", _first_rotating_hz(view), beam_hz),
        ]
    if page == "fatigue":
        return [
            ("Peak shell stress (MPa)", "shell_kinematics", "peak_shell_stress_mpa",
             _fatigue_peak_mpa(view, "shell"), None),
            ("Peak beam stress (MPa)", "beam_theory", "peak_beam_stress_mpa",
             _fatigue_peak_mpa(view, "beam"), None),
        ]
    if page == "performance":
        return [
            ("Rotor thrust (N)", "loss_model", "rotor_thrust_n",
             _load_float(view, "thrust_n", "rotor_thrust_n"),
             _overlay_published(view, "rotor_thrust_n")),
            ("Rotor power (W)", "loss_model", "rotor_power_w",
             _load_float(view, "power_w", "rotor_power_w"),
             _overlay_published(view, "rotor_power_w")),
            ("Root flap moment (N m)", "loss_model", "root_flap_nm",
             _load_float(view, "root_flap_nm"),
             _overlay_published(view, "root_flap_nm")),
            ("Root edge moment (N m)", "loss_model", "root_edge_nm",
             _load_float(view, "root_edge_nm"),
             _overlay_published(view, "root_edge_nm")),
        ]
    return []


def _executive_rows(
        view: _View,
) -> list[tuple[str, str, str, float | None, str]]:
    return [
        ("deflection", "Peak shell deflection (m)", "shell_kinematics",
         _track_float(view, _deflection_peak, "shell_deflection", "peak_translation_m"),
         _deflection_location(view)),
        ("strength", "Peak Hashin index", "shell_kinematics",
         _peak_index(view), _strength_location(view)),
        ("stability", "First shell frequency (Hz)", "shell_kinematics",
         _first_hz(view, "shell"), "unset"),
        ("stability", "First beam frequency (Hz)", "beam_theory",
         _first_hz(view, "beam"), "unset"),
        ("fatigue", "Peak shell stress (MPa)", "shell_kinematics",
         _fatigue_peak_mpa(view, "shell"), "unset"),
    ]


def _model_record(view: _View) -> dict[str, Any]:
    header = view.run.run_header if isinstance(view.run.run_header, dict) else {}
    stored = header.get("model") if isinstance(header, dict) else None
    fallback = ModelOptions().record()
    if not isinstance(stored, dict):
        return fallback
    merged = dict(fallback)
    for stage in STAGES:
        block = stored.get(stage)
        if isinstance(block, dict) and isinstance(block.get("selected"), str):
            merged[stage] = block
    return merged


def _revisions(view: _View) -> dict[str, str]:
    header = view.run.run_header if isinstance(view.run.run_header, dict) else {}
    stored = header.get("revisions") if isinstance(header, dict) else None
    if not isinstance(stored, dict):
        return {}
    out: dict[str, str] = {}
    for name, sha in stored.items():
        if isinstance(name, str) and isinstance(sha, str) and name and sha:
            out[name] = sha
    return out


def _selected(record: Mapping[str, Any], stage: str) -> str:
    block = record.get(stage)
    if isinstance(block, dict):
        value = block.get("selected")
        if isinstance(value, str) and value in RUNGS[stage]:
            return value
    return DEFAULT_RUNGS[stage]


def _overlay_block(view: _View) -> dict[str, Any]:
    raw = view.definition.get("fidelity")
    return raw if isinstance(raw, dict) else {}


def _overlay_published(view: _View, key: str) -> float | None:
    held = _overlay_block(view).get("published")
    if not isinstance(held, dict):
        return None
    raw = held.get(key)
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        return float(raw)
    return None


def _overlay_quantity(view: _View, stage: str, rung: str, key: str) -> float | None:
    rungs = _overlay_block(view).get("rungs")
    if not isinstance(rungs, dict):
        return None
    by_stage = rungs.get(stage)
    if not isinstance(by_stage, dict):
        return None
    by_rung = by_stage.get(rung)
    if not isinstance(by_rung, dict):
        return None
    raw = by_rung.get(key)
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        return float(raw)
    return None


def _rung_value(
        view: _View, stage: str, rung: str, key: str, live: float | None,
) -> float | None:
    """Live dump value for the selected rung; overlay fills any other stored rung."""
    if live is not None:
        return live
    if not key:
        return None
    return _overlay_quantity(view, stage, rung, key)


def _definition_float(view: _View, *keys: str) -> float | None:
    for key in keys:
        raw = view.definition.get(key)
        if isinstance(raw, (int, float)) and not isinstance(raw, bool):
            return float(raw)
    return None


def _track_float(view: _View, rank: Any, track: str, key: str) -> float | None:
    group = _governing(view.groups, rank)
    if group is None:
        return None
    return _float(_track(group, track), key)


def _peak_index(view: _View) -> float | None:
    group = _governing(view.groups, _strength_rank)
    if group is None:
        return None
    stress = _track(group, "outer_ply_clpt_stress")
    indices = stress.get("failure_indices") if isinstance(stress, dict) else None
    values = indices.get("indices") if isinstance(indices, dict) else None
    if isinstance(values, dict):
        hashin = values.get("hashin")
        if isinstance(hashin, (int, float)) and not isinstance(hashin, bool):
            return float(hashin)
    return _strength_rank(group)


def _peak_stress_gap_mpa(view: _View) -> float | None:
    group = _governing(view.groups, _strength_rank)
    if group is None:
        return None
    beam = _track(group, "extreme_fibre_beam_stress")
    compared = beam.get("comparison") if isinstance(beam, dict) else None
    if not isinstance(compared, dict):
        return None
    peak = compared.get("peak_abs_difference")
    if isinstance(peak, bool) or not isinstance(peak, (int, float)):
        return None
    return float(peak) / _PA


def _first_hz(view: _View, half: str) -> float | None:
    group = _governing(view.groups, _stability_rank)
    if group is None:
        return None
    vibration = _track(group, "blade_vibration")
    values = _frequencies(vibration.get(half) if isinstance(vibration, dict) else None)
    return values[0] if values else None


def _first_rotating_hz(view: _View) -> float | None:
    """At-speed beam frequency when stored; still-air when rotation terms are none."""
    group = _governing(view.groups, _stability_rank)
    if group is None:
        return None
    vibration = _track(group, "blade_vibration")
    rotating = _frequencies(vibration.get("beam_rotating") if isinstance(vibration, dict) else None)
    if rotating:
        return rotating[0]
    return _first_hz(view, "beam")


def _shell_buckling_factor(view: _View) -> float | None:
    group = _governing(view.groups, _stability_rank)
    if group is None:
        return None
    buckle = _track(group, "buckling")
    return _first_factor(buckle.get("shell") if isinstance(buckle, dict) else None)


def _fatigue_peak_mpa(view: _View, half: str) -> float | None:
    block = view.fatigue.get(half)
    if not isinstance(block, dict):
        return None
    peak = _float(block, "peak_stress_pa")
    return None if peak is None else peak / _PA


def _load_float(view: _View, *keys: str) -> float | None:
    for group in view.groups:
        load = group.leader.load
        if not isinstance(load, dict):
            continue
        for key in keys:
            value = _float(load, key)
            if value is not None:
                return value
    return None


def _published_hz(view: _View, half: str) -> float | None:
    for miss in view.run.misses:
        if not isinstance(miss, dict):
            continue
        track = miss.get("track")
        if track not in (None, "blade_vibration", f"{half}_vibration"):
            continue
        keys = [f"published_{half}_hz", "published_frequency_hz"]
        if half == "beam":
            keys.append("published_hz")
        for key in keys:
            raw = miss.get(key)
            if isinstance(raw, (int, float)) and not isinstance(raw, bool):
                return float(raw)
        stored = miss.get("published")
        if isinstance(stored, dict):
            raw = stored.get(half, stored.get("hz"))
            if isinstance(raw, (int, float)) and not isinstance(raw, bool):
                return float(raw)
        if isinstance(stored, (int, float)) and not isinstance(stored, bool):
            return float(stored)
    return None


def _deflection_location(view: _View) -> str:
    group = _governing(view.groups, _deflection_peak)
    if group is None:
        return "unset"
    shell = _track(group, "shell_deflection")
    stations = _column(shell, "stations_m")
    translation = _matrix(shell, "translation_m")
    if stations is None or translation is None:
        return "unset"
    at = int(np.argmax(_resultant(translation)))
    return f"station {_sig(float(stations[at]))} m"


def _strength_location(view: _View) -> str:
    group = _governing(view.groups, _strength_rank)
    if group is None:
        return "unset"
    stress = _track(group, "outer_ply_clpt_stress")
    indices = stress.get("failure_indices") if isinstance(stress, dict) else None
    if not isinstance(indices, dict):
        return "unset"
    critical = _critical(indices, stress)
    if critical is None:
        return "unset"
    return f"element {critical['element']}"


def _series_cut(view: _View) -> bool:
    """True when the governing deflection has no spanwise stations."""
    group = _governing(view.groups, _deflection_peak)
    if group is None:
        return False
    return _column(_track(group, "shell_deflection"), "stations_m") is None


def _critical_station(view: _View) -> str:
    group = _governing(view.groups, _deflection_peak)
    if group is None:
        return ""
    shell = _track(group, "shell_deflection")
    stations = _column(shell, "stations_m")
    translation = _matrix(shell, "translation_m")
    if stations is None or translation is None:
        return ""
    at = int(np.argmax(_resultant(translation)))
    return f"The critical station is {_sig(float(stations[at]))} m."


def _beam_sentence(note: Mapping[str, Any]) -> str:
    parts = ["The beam model is the published ElastoDyn stiffness."]
    adjustments = note.get("adjustments_applied")
    if isinstance(adjustments, dict):
        flap = adjustments.get("AdjFlSt")
        edge = adjustments.get("AdjEdSt")
        if isinstance(flap, (int, float)) and isinstance(edge, (int, float)):
            parts.append(f"AdjFlSt is {_sig(float(flap))} and AdjEdSt is {_sig(float(edge))}.")
    role = note.get("modulus_role")
    modulus = note.get("modulus_pa")
    if isinstance(modulus, (int, float)) and not isinstance(modulus, bool):
        parts.append(f"{_sig(float(modulus) / 1.0e9)} GPa.")
    if isinstance(role, str) and role:
        parts.append(role if role.endswith(".") else f"{role}.")
    torsion = note.get("torsion")
    if isinstance(torsion, str) and torsion:
        parts.append(torsion if torsion.endswith(".") else f"{torsion}.")
    return " ".join(parts)


def _site_placeholders(view: _View) -> str:
    stored = view.run.placeholders
    if not isinstance(stored, dict):
        return ""
    named = []
    for key, label in (
            ("gravity", "gravity"),
            ("hydrostatic_pressure", "hydrostatic pressure"),
            ("centrifugal", "centrifugal load")):
        value = stored.get(key)
        if isinstance(value, str) and "placeholder" in value.lower():
            named.append(label)
    if named:
        text = named[0] if len(named) == 1 else ", ".join(named[:-1]) + " and " + named[-1]
        return (
            f"{text[0].upper()}{text[1:]} stay placeholders. "
            "The site file does not supply them.")
    label = stored.get("label")
    if isinstance(label, str) and "placeholder" in label.lower():
        return "Site loads that are placeholders stay labelled as placeholders."
    return ""


def _unsolved(view: _View) -> str:
    lines = ["## Unsolved cases", ""]
    if not view.unsolved:
        lines.append("Every case in this dump was solved.")
        return "\n".join(lines)
    lines.append(
        "Unsolved cases stay in the report with the stored reason. They are not entered as zero.")
    lines += ["", "| Case | Status | Reason |", "| --- | --- | --- |"]
    for case in view.unsolved:
        reason = case.reason or "the stored reason is empty"
        lines.append(f"| {case.id} | {case.status} | {reason} |")
    return "\n".join(lines)


def _fatigue_unset(view: _View) -> str:
    shell = view.fatigue.get("shell") if isinstance(view.fatigue.get("shell"), dict) else {}
    beam = view.fatigue.get("beam") if isinstance(view.fatigue.get("beam"), dict) else {}
    lines = ["## Fatigue life", ""]
    lines.append(
        f"Shell life_years is {_unset(shell.get('life_years'))}. "
        f"Beam life_years is {_unset(beam.get('life_years'))}.")
    lines.append(
        f"Shell cycles_n is {_unset(shell.get('cycles_n'))}. "
        f"Beam cycles_n is {_unset(beam.get('cycles_n'))}.")
    for block in (shell, beam):
        reason = block.get("reason")
        if isinstance(reason, str) and reason:
            lines.append(f"Stored reason: {reason}")
    if not shell and not beam:
        lines.append("life_years is unset. cycles_n is unset.")
    elif shell.get("life_years") is None and shell.get("cycles_n") is None:
        lines.append("No S-N exponent was supplied, and none is invented here.")
    return "\n".join(lines)


def _case_table(view: _View, track: str) -> str:
    lines = ["## Operating points", "", "Identical solved cases are one operating point."]
    if not view.groups:
        lines.append("No case was solved.")
        return "\n".join(lines)
    if track == "deflection":
        lines += [
            "",
            "| Cases | Inflow (m/s) | Shell peak (m) | Beam peak (m) | "
            "Shell over limit | Beam over limit |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
        for group in view.groups:
            shell = _track(group, "shell_deflection")
            beam = _track(group, "beam_deflection")
            shell_peak = _sig_opt(_float(shell, "peak_translation_m"))
            beam_peak = _sig_opt(_float(beam, "peak_translation_m"))
            lines.append(
                f"| {_ids(group)} | {_inflow(group)} | {shell_peak} | "
                f"{beam_peak} | {_over(shell)} | {_over(beam)} |")
    elif track == "strength":
        lines += [
            "",
            "| Cases | Stress difference (MPa) | Hashin | Max stress | Fibre | "
            "Inter-fibre | Tsai-Wu | Tsai-Hill |",
            "| --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        for group in view.groups:
            stress = _track(group, "outer_ply_clpt_stress")
            beam = _track(group, "extreme_fibre_beam_stress")
            indices = stress.get("failure_indices") if isinstance(stress, dict) else None
            values = indices.get("indices") if isinstance(indices, dict) else None
            values = values if isinstance(values, dict) else {}
            compared = beam.get("comparison") if isinstance(beam, dict) else None
            diff = compared.get("peak_abs_difference") if isinstance(compared, dict) else None
            lines.append(
                f"| {_ids(group)} | {_mpa(diff)} | {_index(values, 'hashin')} | "
                f"{_index(values, 'max_stress')} | {_index(values, 'fibre_failure')} | "
                f"{_index(values, 'inter_fibre_failure')} | {_blank(values, 'tsai_wu')} | "
                f"{_blank(values, 'tsai_hill')} |")
    elif track == "stability":
        lines += ["", "| Cases | Shell load factor | Beam load factor |", "| --- | --- | --- |"]
        for group in view.groups:
            buckle = _track(group, "buckling")
            shell_factor = _factor(
                buckle.get("shell") if isinstance(buckle, dict) else None)
            beam_factor = _factor(
                buckle.get("beam") if isinstance(buckle, dict) else None)
            lines.append(f"| {_ids(group)} | {shell_factor} | {beam_factor} |")
    else:
        lines += ["", "| Cases | Shell peak (MPa) | Beam peak (MPa) |", "| --- | --- | --- |"]
        peaks = {row["id"]: row for row in _history(
            view.fatigue.get("shell") if isinstance(view.fatigue.get("shell"), dict) else {},
            view.fatigue.get("beam") if isinstance(view.fatigue.get("beam"), dict) else {})}
        for group in view.groups:
            shell_peak = _group_peak(group, peaks, "shell")
            beam_peak = _group_peak(group, peaks, "beam")
            lines.append(f"| {_ids(group)} | {shell_peak} | {beam_peak} |")
    return "\n".join(lines)


def _index_text(stress: Mapping[str, Any]) -> str:
    indices = stress.get("failure_indices") if isinstance(stress, dict) else None
    if not isinstance(indices, dict):
        return "No failure indices are stored."
    if indices.get("miss"):
        return _miss_line("Failure indices", indices)
    values = indices.get("indices") if isinstance(indices.get("indices"), dict) else {}
    lines = []
    hashin = values.get("hashin")
    fibre = values.get("fibre_failure")
    maximum = values.get("max_stress")
    inter = values.get("inter_fibre_failure")
    if _same(hashin, fibre):
        lines.append(f"Hashin matches the fibre index ({_index(values, 'hashin')}).")
    elif hashin is not None and fibre is not None:
        lines.append(
            f"Hashin is {_index(values, 'hashin')} and the fibre index is "
            f"{_index(values, 'fibre_failure')}.")
    if _same(maximum, inter):
        lines.append(
            "Maximum stress matches the inter-fibre index "
            f"({_index(values, 'max_stress')}).")
    elif maximum is not None and inter is not None:
        lines.append(
            "Maximum stress is "
            f"{_index(values, 'max_stress')} and the inter-fibre index is "
            f"{_index(values, 'inter_fibre_failure')}.")
    if values.get("tsai_wu") is None or values.get("tsai_hill") is None:
        lines.append(
            "Tsai-Wu and Tsai-Hill stay blank. The stored indices are null because "
            "those allowables are not finite.")
    critical = _critical(indices, stress)
    if critical is None:
        lines.append(
            "The element, ply, face and station of the highest finite index are not "
            "in the stored failure record.")
    else:
        lines.append(
            f"The highest finite index is {_sig(critical['index'])} "
            f"({critical['criterion']}) on element {critical['element']}, "
            f"ply {critical['ply']}, face {critical['face']}, "
            f"at {_sig(critical['station'])} m.")
    return "\n".join(lines)


def _critical(indices: Mapping[str, Any], stress: Mapping[str, Any]) -> dict[str, Any] | None:
    stored = indices.get("critical")
    if isinstance(stored, dict) and isinstance(stored.get("index"), (int, float)):
        station = stored.get("station_m", stored.get("station"))
        if isinstance(station, (int, float)):
            return {
                "index": float(stored["index"]),
                "criterion": str(stored.get("criterion", "")),
                "element": int(stored.get("element", 0)),
                "ply": int(stored.get("ply", 0)),
                "face": str(stored.get("face", "")),
                "station": float(station),
            }
    failing = indices.get("failing")
    if not isinstance(failing, list) or not failing:
        return None
    rows = [
        row for row in failing
        if isinstance(row, dict) and isinstance(row.get("index"), (int, float))
    ]
    if not rows:
        return None
    row = max(rows, key=lambda item: float(item["index"]))
    station = _ply_station(stress, int(row["element"]), int(row["ply"]), str(row["face"]))
    if station is None:
        return None
    return {
        "index": float(row["index"]),
        "criterion": str(row.get("criterion", "")),
        "element": int(row["element"]),
        "ply": int(row["ply"]),
        "face": str(row["face"]),
        "station": station,
    }


def _ply_station(stress: Mapping[str, Any], element: int, ply: int, face: str) -> float | None:
    elements = stress.get("element_ids")
    plies = stress.get("ply_index")
    faces = stress.get("face")
    xyz = stress.get("xyz_m")
    if not isinstance(elements, list) or not isinstance(xyz, list):
        return None
    axis = int(stress.get("span_axis", 2))
    for index, eid in enumerate(elements):
        if int(eid) != element:
            continue
        if isinstance(plies, list) and index < len(plies) and int(plies[index]) != ply:
            continue
        if isinstance(faces, list) and index < len(faces) and str(faces[index]) != face:
            continue
        point = xyz[index]
        if isinstance(point, list) and len(point) > axis:
            return float(point[axis])
    return None


def _difference_sentence(compared: Mapping[str, Any] | None) -> str:
    if not isinstance(compared, dict):
        return ""
    peak = compared.get("peak_abs_difference")
    if isinstance(peak, bool) or not isinstance(peak, (int, float)):
        return ""
    return (
        f"The stored peak absolute stress difference is {_sig(float(peak) / _PA)} MPa. "
        "That difference is the ElastoDyn beam against the laminate shell.")


def _model_gap(view: _View) -> str:
    del view
    return (
        "The shell is the published laminate mesh in the model section. "
        "The beam is the published ElastoDyn stiffness in that same section, "
        "and the modulus there only splits EI.")


def _motion_table(shell: Mapping[str, Any], beam: Mapping[str, Any]) -> str:
    stations = _column(shell, "stations_m")
    assert stations is not None
    shell_edge, shell_flap, shell_twist = _shell_components(shell)
    beam_edge, beam_flap, beam_twist = _beam_components(beam, stations)
    lines = [
        "Shell flap is the stored y translation and edge is x, with the span along z. "
        "Beam flap is the stored z translation and edge is y, with the span along x. "
        "Twist is the stored section twist, or the beam rotation about the span.",
        "",
        "| Station (m) | Shell flap (m) | Shell edge (m) | Shell twist (rad) | "
        "Beam flap (m) | Beam edge (m) | Beam twist (rad) |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for i, station in enumerate(stations):
        lines.append(
            f"| {_sig(float(station))} | {_at(shell_flap, i)} | {_at(shell_edge, i)} | "
            f"{_at(shell_twist, i)} | {_at(beam_flap, i)} | {_at(beam_edge, i)} | "
            f"{_at(beam_twist, i)} |")
    return "\n".join(lines)


def _envelope_table(beam_stress: Mapping[str, Any], strain_track: str, group: _Group) -> str:
    stress = beam_stress.get("comparison")
    strain_slot = _track(group, strain_track)
    strain = strain_slot.get("comparison") if isinstance(strain_slot, dict) else None
    lines = [
        "| Station (m) | Shell stress min (MPa) | Shell stress max (MPa) | "
        "Beam stress min (MPa) | Beam stress max (MPa) | Shell strain min | Shell strain max | "
        "Beam strain min | Beam strain max |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    stations = _column(stress if isinstance(stress, dict) else {}, "stations_m")
    if stations is None:
        return "The stress envelope has no stations."
    for i, station in enumerate(stations):
        lines.append(
            f"| {_sig(float(station))} | {_env(stress, 'shell_min', i, True)} | "
            f"{_env(stress, 'shell_max', i, True)} | {_env(stress, 'beam_min', i, True)} | "
            f"{_env(stress, 'beam_max', i, True)} | {_env(strain, 'shell_min', i, False)} | "
            f"{_env(strain, 'shell_max', i, False)} | {_env(strain, 'beam_min', i, False)} | "
            f"{_env(strain, 'beam_max', i, False)} |")
    return "\n".join(lines)


def _mode_table(group: _Group) -> str:
    shell_s, shell_v = _mode_series(group, "shell")
    beam_s, beam_v = _mode_series(group, "beam")
    if shell_s is None and beam_s is None:
        return "No buckling mode lines up with the span."
    same_grid = (
        shell_s is not None and beam_s is not None
        and shell_v is not None and beam_v is not None
        and (shell_s.size != beam_s.size or not np.allclose(shell_s, beam_s)))
    if same_grid:
        beam_v = np.interp(shell_s, beam_s, beam_v)
        beam_s = shell_s
    stations = shell_s if shell_s is not None else beam_s
    lines = ["| Station (m) | Shell mode | Beam mode |", "| --- | --- | --- |"]
    for i, station in enumerate(stations):
        lines.append(f"| {_sig(float(station))} | {_at(shell_v, i)} | {_at(beam_v, i)} |")
    return "\n".join(lines)


def _frequency_table(vibration: Mapping[str, Any]) -> str:
    shell = _frequencies(vibration.get("shell") if isinstance(vibration, dict) else None)
    beam = _frequencies(vibration.get("beam") if isinstance(vibration, dict) else None)
    count = max(len(shell), len(beam))
    lines = ["| Mode | Shell (Hz) | Beam (Hz) |", "| --- | --- | --- |"]
    for i in range(count):
        lines.append(
            f"| {i + 1} | {_sig_opt(shell[i] if i < len(shell) else None)} | "
            f"{_sig_opt(beam[i] if i < len(beam) else None)} |")
    return "\n".join(lines)


def _history_table(rows: Sequence[Mapping[str, Any]]) -> str:
    lines = ["| Case | Shell peak (MPa) | Beam peak (MPa) |", "| --- | --- | --- |"]
    seen: set[str] = set()
    for row in rows:
        if row["id"] in seen:
            continue
        seen.add(str(row["id"]))
        lines.append(
            f"| {row['id']} | {_mpa(row.get('shell'))} | {_mpa(row.get('beam'))} |")
    return "\n".join(lines)


def _plot_motion(plt: Any, shell: Mapping[str, Any], beam: Mapping[str, Any],
                 station: float) -> Any:
    stations = _column(shell, "stations_m")
    if stations is None:
        return None
    shell_edge, shell_flap, shell_twist = _shell_components(shell)
    beam_edge, beam_flap, beam_twist = _beam_components(beam, stations)
    figure, axes = plt.subplots(3, 1, sharex=True, figsize=(7.2, 7.2))
    pairs = (
        (axes[0], shell_flap, beam_flap, "Flap (m)"),
        (axes[1], shell_edge, beam_edge, "Edge (m)"),
        (axes[2], shell_twist, beam_twist, "Twist (rad)"),
    )
    for axis, shell_y, beam_y, label in pairs:
        if shell_y is not None and len(shell_y) == len(stations):
            axis.plot(stations, shell_y, color=_SHELL, label="shell")
        if beam_y is not None and len(beam_y) == len(stations):
            axis.plot(stations, beam_y, color=_BEAM, label="beam")
        axis.axvline(station, color=_MARK, lw=1)
        axis.set_ylabel(label)
        axis.legend(frameon=False)
    axes[2].set_xlabel("Span (m)")
    figure.tight_layout()
    return figure


def _plot_envelopes(plt: Any, group: _Group) -> Any:
    stress = _comparison(group, "extreme_fibre_beam_stress")
    strain = _comparison(group, "extreme_fibre_beam_strain")
    if not isinstance(stress, dict) or "stations_m" not in stress:
        return None
    figure, axes = plt.subplots(2, 1, sharex=True, figsize=(7.2, 6.4))
    _fill_envelope(axes[0], stress, True, "Axial stress (MPa)")
    if isinstance(strain, dict) and "stations_m" in strain:
        _fill_envelope(axes[1], strain, False, "Axial strain")
    axes[1].set_xlabel("Span (m)")
    figure.tight_layout()
    return figure


def _fill_envelope(axis: Any, compared: Mapping[str, Any], stress: bool, label: str) -> None:
    stations = _column(compared, "stations_m")
    if stations is None:
        return
    scale = _PA if stress else 1.0
    for key, color in (("shell_min", _SHELL), ("shell_max", _SHELL),
                       ("beam_min", _BEAM), ("beam_max", _BEAM)):
        column = _column(compared, key)
        if column is None:
            continue
        values = column / scale if stress else column
        axis.plot(stations, values, color=color, label=key.replace("_", " "))
    axis.set_ylabel(label)
    axis.legend(frameon=False, fontsize=8)


def _plot_modes(plt: Any, group: _Group) -> Any:
    shell_s, shell_v = _mode_series(group, "shell")
    beam_s, beam_v = _mode_series(group, "beam")
    if shell_s is None and beam_s is None:
        return None
    figure, axis = plt.subplots(figsize=(7.2, 3.6))
    if shell_s is not None and shell_v is not None:
        axis.plot(shell_s, shell_v, color=_SHELL, label="shell")
    if beam_s is not None and beam_v is not None:
        axis.plot(beam_s, beam_v, color=_BEAM, label="beam")
    axis.set_xlabel("Span (m)")
    axis.set_ylabel("First mode")
    axis.legend(frameon=False)
    figure.tight_layout()
    return figure


def _plot_factors(plt: Any, groups: Sequence[_Group]) -> Any:
    labels, shell, beam = [], [], []
    for group in groups:
        buckle = _track(group, "buckling")
        shell_f = _first_factor(buckle.get("shell") if isinstance(buckle, dict) else None)
        beam_f = _first_factor(buckle.get("beam") if isinstance(buckle, dict) else None)
        if shell_f is None and beam_f is None:
            continue
        labels.append(_ids(group))
        shell.append(shell_f if shell_f and shell_f > 0.0 else np.nan)
        beam.append(beam_f if beam_f and beam_f > 0.0 else np.nan)
    if not labels:
        return None
    figure, axis = plt.subplots(figsize=(7.2, 3.8))
    x = np.arange(len(labels))
    axis.bar(x - 0.15, shell, width=0.3, color=_SHELL, label="shell")
    axis.bar(x + 0.15, beam, width=0.3, color=_BEAM, label="beam")
    axis.set_yscale("log")
    axis.set_xticks(x)
    axis.set_xticklabels(labels, rotation=20, ha="right")
    axis.set_ylabel("Load factor")
    axis.legend(frameon=False)
    figure.tight_layout()
    return figure


def _plot_frequencies(plt: Any, vibration: Mapping[str, Any]) -> Any:
    shell = _frequencies(vibration.get("shell") if isinstance(vibration, dict) else None)
    beam = _frequencies(vibration.get("beam") if isinstance(vibration, dict) else None)
    if not shell and not beam:
        return None
    figure, axis = plt.subplots(figsize=(7.2, 3.6))
    if shell:
        axis.plot(np.arange(1, len(shell) + 1), shell, "o-", color=_SHELL, label="shell")
    if beam:
        axis.plot(np.arange(1, len(beam) + 1), beam, "o-", color=_BEAM, label="beam")
    axis.set_xlabel("Mode")
    axis.set_ylabel("Frequency (Hz)")
    axis.legend(frameon=False)
    figure.tight_layout()
    return figure


def _plot_history(plt: Any, rows: Sequence[Mapping[str, Any]]) -> Any:
    if not rows:
        return None
    figure, axis = plt.subplots(figsize=(7.2, 3.6))
    x = np.arange(len(rows))
    shell = [np.nan if row.get("shell") is None else float(row["shell"]) / _PA for row in rows]
    beam = [np.nan if row.get("beam") is None else float(row["beam"]) / _PA for row in rows]
    axis.bar(x - 0.15, shell, width=0.3, color=_SHELL, label="shell")
    axis.bar(x + 0.15, beam, width=0.3, color=_BEAM, label="beam")
    axis.set_xticks(x)
    axis.set_xticklabels([str(row["id"]) for row in rows], rotation=20, ha="right")
    axis.set_ylabel("Peak stress (MPa)")
    axis.legend(frameon=False)
    figure.tight_layout()
    return figure


class _Group:
    def __init__(self, cases: list[Any]) -> None:
        self.cases = cases

    @property
    def leader(self) -> Any:
        return self.cases[0]


def _groups(run: MatrixRun) -> list[_Group]:
    order: list[str] = []
    buckets: dict[str, list[Any]] = {}
    for case in run.run_cases:
        key = json.dumps(case.tracks, sort_keys=True, default=str)
        if key not in buckets:
            order.append(key)
            buckets[key] = []
        buckets[key].append(case)
    return [_Group(buckets[key]) for key in order]


def _governing(groups: Sequence[_Group], rank: Any) -> _Group | None:
    scored = [(rank(group), group) for group in groups]
    scored = [(score, group) for score, group in scored if score is not None]
    if not scored:
        return groups[0] if groups else None
    return max(scored, key=lambda item: item[0])[1]


def _deflection_peak(group: _Group) -> float | None:
    return _float(_track(group, "shell_deflection"), "peak_translation_m")


def _strength_rank(group: _Group) -> float | None:
    stress = _track(group, "outer_ply_clpt_stress")
    indices = stress.get("failure_indices") if isinstance(stress, dict) else None
    values = indices.get("indices") if isinstance(indices, dict) else None
    if isinstance(values, dict):
        finite = [float(value) for value in values.values() if isinstance(value, (int, float))]
        if finite:
            return max(finite)
    beam = _track(group, "extreme_fibre_beam_stress")
    compared = beam.get("comparison") if isinstance(beam, dict) else None
    if isinstance(compared, dict) and isinstance(compared.get("peak_abs_difference"), (int, float)):
        return float(compared["peak_abs_difference"])
    return None


def _stability_rank(group: _Group) -> float | None:
    buckle = _track(group, "buckling")
    factor = _first_factor(buckle.get("shell") if isinstance(buckle, dict) else None)
    if factor is None or factor <= 0.0:
        return None
    return -factor


def _track(group: _Group, name: str) -> dict[str, Any]:
    value = group.leader.tracks.get(name)
    return value if isinstance(value, dict) else {}


def _ids(group: _Group) -> str:
    return ", ".join(case.id for case in group.cases)


def _inflow(group: _Group) -> str:
    value = group.leader.inflow_m_s
    return "unset" if value is None else _sig(float(value))


def _miss(value: Mapping[str, Any]) -> bool:
    solved = "stations_m" in value or "peak_translation_m" in value
    return bool(value.get("miss")) and not solved


def _miss_line(label: str, value: Mapping[str, Any]) -> str:
    reason = value.get("reason") if isinstance(value, Mapping) else None
    if not isinstance(reason, str) or not reason:
        reason = "the stored reason is empty"
    return f"{label} was not solved. Stored reason: {reason}"


def _peak_line(shell: Mapping[str, Any], beam: Mapping[str, Any]) -> str:
    return (
        f"Stored shell peak {_sig_opt(_float(shell, 'peak_translation_m'))} m. "
        f"Stored beam peak {_sig_opt(_float(beam, 'peak_translation_m'))} m.")


def _ratio_at(stations: np.ndarray, shell: np.ndarray, beam: Mapping[str, Any], station: float,
              ) -> float | None:
    beam_stations = _column(beam, "stations_m")
    translation = _matrix(beam, "translation_m")
    if beam_stations is None or translation is None:
        return None
    beam_r = _resultant(translation)
    if beam_stations.size == 1:
        other = float(beam_r[0])
    else:
        other = float(np.interp(station, beam_stations, beam_r))
    if other == 0.0:
        return None
    here = float(np.interp(station, stations, shell))
    return here / other


def _shell_components(
        shell: Mapping[str, Any],
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    translation = _matrix(shell, "translation_m")
    twist = _column(shell, "twist_rad")
    if translation is None:
        return None, None, twist
    if translation.ndim == 1 or translation.shape[1] == 1:
        return None, translation.ravel(), twist
    axis = int(shell.get("axis", 2))
    edge_i, flap_i = (0, 1) if axis == 2 else (1, 2)
    edge = translation[:, edge_i] if translation.shape[1] > edge_i else None
    flap = translation[:, flap_i] if translation.shape[1] > flap_i else None
    return edge, flap, twist


def _beam_components(beam: Mapping[str, Any], stations: np.ndarray,
                     ) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    translation = _matrix(beam, "translation_m")
    twist = _column(beam, "twist_rad")
    if twist is None:
        rotation = _matrix(beam, "rotation_rad")
        if rotation is not None and rotation.ndim == 2 and rotation.shape[1] >= 1:
            twist = rotation[:, 0]
    if translation is None:
        return None, None, twist
    if translation.ndim == 1 or translation.shape[1] < 3:
        return None, translation.ravel(), twist
    beam_stations = _column(beam, "stations_m")
    edge = translation[:, 1]
    flap = translation[:, 2]
    if beam_stations is not None and beam_stations.size != stations.size:
        edge = np.interp(stations, beam_stations, edge)
        flap = np.interp(stations, beam_stations, flap)
        if twist is not None and twist.size == beam_stations.size:
            twist = np.interp(stations, beam_stations, twist)
    return edge, flap, twist


def _mode_series(group: _Group, half: str) -> tuple[np.ndarray | None, np.ndarray | None]:
    buckle = _track(group, "buckling")
    block = buckle.get(half)
    if not isinstance(block, dict):
        return None, None
    span = block.get("span")
    if isinstance(span, dict):
        stations = _column(span, "stations_m")
        amplitude = _column(span, "amplitude")
        if stations is not None and amplitude is not None and stations.size == amplitude.size:
            return stations, amplitude
    if "modes" not in block:
        return None, None
    vector = _mode_vector(block["modes"])
    if vector is None:
        return None, None
    name = "shell_deflection" if half == "shell" else "beam_deflection"
    stations = _column(_track(group, name), "stations_m")
    if stations is None:
        return None, None
    if vector.size == stations.size:
        return stations, vector
    if vector.size == stations.size * 6:
        nodal = vector.reshape(-1, 6)
        column = 1 + int(np.argmax(np.max(np.abs(nodal[:, 1:3]), axis=0)))
        return stations, nodal[:, column]
    return None, None


def _mode_vector(modes: Any) -> np.ndarray | None:
    array = np.asarray(modes, dtype=float)
    if array.size == 0 or not np.all(np.isfinite(array)):
        return None
    if array.ndim == 1:
        return array
    if array.ndim != 2:
        return None
    if array.shape[0] == 1:
        return array.ravel()
    if array.shape[1] == 1:
        return array.ravel()
    return array[:, 0] if array.shape[0] >= array.shape[1] else array[0]


def _frequencies(block: Any) -> list[float]:
    if not isinstance(block, dict):
        return []
    values = block.get("frequencies_hz")
    if not isinstance(values, list):
        return []
    return [float(value) for value in values if isinstance(value, (int, float))]


def _history_length(block: Mapping[str, Any]) -> int:
    stored = block.get("n_history")
    if isinstance(stored, int):
        return stored
    history = block.get("history")
    return len(history) if isinstance(history, list) else 0


def _history(shell: Mapping[str, Any], beam: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    for source, key in ((shell, "shell"), (beam, "beam")):
        history = source.get("history") if isinstance(source, dict) else None
        if not isinstance(history, list):
            continue
        for item in history:
            if not isinstance(item, dict) or "case_id" not in item:
                continue
            row = rows.setdefault(str(item["case_id"]), {"id": str(item["case_id"])})
            if isinstance(item.get("peak_stress_pa"), (int, float)):
                row[key] = float(item["peak_stress_pa"])
    return list(rows.values())


def _group_peak(group: _Group, peaks: Mapping[str, Mapping[str, Any]], half: str) -> str:
    values = [peaks[case.id][half] for case in group.cases
              if case.id in peaks and isinstance(peaks[case.id].get(half), float)]
    if not values:
        return "unset"
    return _mpa(values[0])


def _comparison(group: _Group, name: str) -> Any:
    slot = _track(group, name)
    return slot.get("comparison") if isinstance(slot, dict) else None


def _factor_line(label: str, block: Any) -> str:
    if not isinstance(block, dict):
        return f"{label} buckling is not stored."
    if block.get("miss"):
        return _miss_line(f"{label} buckling", block)
    factor = _first_factor(block)
    if factor is None:
        return f"{label} buckling has no load factor."
    return f"{label} load factor {_sig(factor)}."


def _first_factor(block: Any) -> float | None:
    if not isinstance(block, dict):
        return None
    values = block.get("load_factors")
    if isinstance(values, list) and values and isinstance(values[0], (int, float)):
        return float(values[0])
    if isinstance(values, (int, float)):
        return float(values)
    return None


def _factor(block: Any) -> str:
    if isinstance(block, dict) and block.get("miss"):
        return "unsolved"
    factor = _first_factor(block)
    return "unset" if factor is None else _sig(factor)


def _rotor_sentence(group: _Group | None) -> str:
    if group is None:
        return "Rotor assembly is not stored."
    rotor = _track(group, "rotor_vibration")
    vibration = _track(group, "blade_vibration")
    n_blades = None
    repeated = True
    for half in ("shell", "beam"):
        blade = _frequencies(vibration.get(half) if isinstance(vibration, dict) else None)
        block = rotor.get(half) if isinstance(rotor, dict) else None
        if not isinstance(block, dict):
            repeated = False
            continue
        n_blades = block.get("n_blades", n_blades)
        rotor_hz = _frequencies(block)
        if not blade or not isinstance(n_blades, int):
            repeated = False
            continue
        if sorted(blade * n_blades) != sorted(rotor_hz):
            repeated = False
    if repeated and isinstance(n_blades, int):
        return (
            f"Rotor assembly repeats each blade frequency once per blade "
            f"({n_blades} blades). The modes are not recomputed.")
    return "The stored rotor frequencies are not the blade frequencies repeated once per blade."


def _frequency_gate(view: _View) -> str:
    compared = [miss for miss in view.run.misses if miss.get("track") == "blade_vibration"]
    if not compared:
        return (
            "No published frequency is stored, so the 2% gate has nothing to compare.")
    return "The stored frequency comparison is in the matrix-run misses."


def _first_frequencies(vibration: Mapping[str, Any]) -> str:
    shell = _frequencies(vibration.get("shell") if isinstance(vibration, dict) else None)
    beam = _frequencies(vibration.get("beam") if isinstance(vibration, dict) else None)
    if not shell and not beam:
        return ""
    if shell and beam:
        return (
            f"The first shell frequency is {_sig(shell[0])} Hz "
            f"and the first beam frequency is {_sig(beam[0])} Hz.")
    if shell:
        return f"The first shell frequency is {_sig(shell[0])} Hz."
    return f"The first beam frequency is {_sig(beam[0])} Hz."


def _rpm_sentence(view: _View) -> str:
    speeds = [case.rotor_speed_rad_s for case in view.run.run_cases
              if isinstance(case.rotor_speed_rad_s, (int, float)) and case.rotor_speed_rad_s > 0.0]
    if not speeds:
        return ""
    rpm = float(speeds[0]) * 30.0 / np.pi
    hz = float(speeds[0]) / (2.0 * np.pi)
    vibration = _track(view.groups[0], "blade_vibration") if view.groups else {}
    shell = _frequencies(vibration.get("shell") if isinstance(vibration, dict) else None)
    beam = _frequencies(vibration.get("beam") if isinstance(vibration, dict) else None)
    lowest = min([*shell, *beam], default=None)
    below = lowest is not None and hz < lowest
    sentence = f"The stored rotor speed is {_sig(rpm)} rpm ({hz:.2f} Hz)."
    if below:
        sentence += " It is below every retained mode."
    return sentence


def _length_limit(view: _View) -> tuple[float | None, float | None]:
    for group in view.groups:
        shell = _track(group, "shell_deflection")
        length = _float(shell, "blade_length_m")
        limit = _float(shell, "limit_m")
        if length is not None or limit is not None:
            return length, limit
    return None, None


def _bem_error(run: MatrixRun) -> str:
    timings = run.timings if isinstance(run.timings, dict) else {}
    errors = timings.get("stage_errors")
    if isinstance(errors, dict) and isinstance(errors.get("bem"), str):
        return errors["bem"]
    for case in run.cases:
        if "did not converge" in case.reason:
            return case.reason
    return ""


def _figure(view: _View, track: str, caption: str) -> str:
    path = view.peak_figure(track)
    if path is None:
        return "The peak chart is not in the media folder."
    return _image(path, caption)


def _image(path: Path, caption: str) -> str:
    return f"![{caption}]({path})"


def _resultant(translation: np.ndarray) -> np.ndarray:
    array = np.asarray(translation, dtype=float)
    if array.ndim == 1:
        return np.abs(array)
    return np.linalg.norm(array, axis=1)


def _matrix(value: Mapping[str, Any], key: str) -> np.ndarray | None:
    raw = value.get(key)
    if not isinstance(raw, list) or not raw:
        return None
    array = np.asarray(raw, dtype=float)
    if array.size == 0 or not np.all(np.isfinite(array)):
        return None
    return array


def _column(value: Mapping[str, Any] | None, key: str) -> np.ndarray | None:
    if not isinstance(value, Mapping):
        return None
    raw = value.get(key)
    if not isinstance(raw, list) or not raw:
        return None
    array = np.asarray(raw, dtype=float).ravel()
    if array.size == 0 or not np.all(np.isfinite(array)):
        return None
    return array


def _float(value: Mapping[str, Any], key: str) -> float | None:
    raw = value.get(key)
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return None
    return float(raw)


def _at(column: np.ndarray | None, index: int) -> str:
    if column is None or index >= column.size:
        return "unset"
    return _sig(float(column[index]))


def _env(block: Any, key: str, index: int, stress: bool) -> str:
    column = _column(block if isinstance(block, Mapping) else None, key)
    if column is None or index >= column.size:
        return "unset"
    value = float(column[index])
    if stress:
        value /= _PA
    return _sig(value)


def _over(block: Mapping[str, Any]) -> str:
    if "miss" not in block:
        return "unset"
    return "yes" if bool(block.get("miss")) else "no"


def _index(values: Mapping[str, Any], key: str) -> str:
    raw = values.get(key)
    if raw is None:
        return "blank"
    if isinstance(raw, (int, float)):
        return _sig(float(raw))
    return "blank"


def _blank(values: Mapping[str, Any], key: str) -> str:
    raw = values.get(key)
    if raw is None:
        return "blank"
    if isinstance(raw, (int, float)):
        return _sig(float(raw))
    return "blank"


def _mpa(value: Any) -> str:
    if not isinstance(value, (int, float)):
        return "unset"
    return _sig(float(value) / _PA)


def _stress(value: Any) -> str:
    return "unset" if not isinstance(value, (int, float)) else f"{_mpa(value)} MPa"


def _unset(value: Any) -> str:
    if value is None:
        return "unset"
    if isinstance(value, (int, float)):
        return _sig(float(value))
    return "unset"


def _sig(value: float) -> str:
    number = float(value)
    text = f"{number:.3g}"
    if "e" not in text and "." not in text and 10.0 <= abs(number) < 100.0:
        text = f"{number:.1f}"
    return text.replace("e-0", "e-").replace("e+0", "e+")


def _sig_opt(value: float | None) -> str:
    return "unset" if value is None else _sig(value)


def _same(left: Any, right: Any) -> bool:
    if not isinstance(left, (int, float)) or not isinstance(right, (int, float)):
        return False
    return float(left) == float(right)


def _stem(blade: str) -> str:
    cleaned = "".join(ch.lower() if ch.isalnum() else "-" for ch in blade).strip("-")
    return cleaned or "blade"


def _pyplot() -> Any:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    return plt
