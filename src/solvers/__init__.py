"""Solver runners and adapters.

shell-fem is the production solver for the kernel mesh
(:mod:`tidalshell.solvers.shellfem`). Nastran, MYSTRAN and CalculiX stay the
benchmark set (:mod:`tidalshell.solvers.runner`). Gmsh stays the comparison
remesher. One blade and one load case share
:class:`tidalshell.results.record.ResultRecord`.

:mod:`tidalshell.solvers.contract` is the interface every solver adapter shares, and
:mod:`tidalshell.solvers.shell` the shell family on it (shell-fem, CalculiX, Nastran,
moved from shell-fem). The plan that brings the blade decks, the section codes and
OpenFAST onto it is ``docs/solver_adapters.md``.
"""
