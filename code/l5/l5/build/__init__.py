"""Build step: geometry state (sheet pixels) -> IFC4, and the IFC read-back.

``ifc_writer.build_ifc`` writes the IFC; ``ifc_reader.read_back`` reads a built IFC back.  The
reference-state constructor (``l5.build.state_from_map``) is a separate module that this package
init does not import, so importing the build step never touches reference data.
"""
from .ifc_writer import BuildResult, build_ifc, load_params  # noqa: F401
from .ifc_reader import read_back  # noqa: F401
