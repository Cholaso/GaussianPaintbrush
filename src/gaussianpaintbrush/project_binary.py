"""Version 2 portable project container and NumPy-only Gaussian export.

ZIP64 container, JSON manifest, typed little-endian NPY arrays, no pickle.
Arrays stream in bounded chunks; loads adopt their allocated arrays directly.
Publication uses a flushed/fsynced sibling file followed by atomic replacement.
"""

from dataclasses import asdict
import json
import os
from pathlib import Path
import tempfile
import zipfile

import numpy as np
import pyvista as pv

from .gaussian import AlignmentMode, ConstructionStrategy
from .curvature import AdaptationSettings
from .mesh import SurfaceMesh
from .painting import BrushSettings
from .renderer import RepresentationMode
from .storage import GaussianStore, PlacementStore, GAUSSIAN_DTYPE, PLACEMENT_DTYPE, CHUNK_SIZE

FORMAT = "gaussianpaintbrush-project"
VERSION = 2
MAX_ARRAY_BYTES = 8*1024**3
MAX_MANIFEST_BYTES = 16*1024**2


def _notify(progress, stage, current, total):
    if progress:
        progress(stage, current, total)


def _array_label(name):
    return {"mesh/vertices.npy": "mesh vertices", "mesh/triangles.npy": "mesh triangles",
            "gaussians.npy": "Gaussian records", "originals.npy": "original placements",
            "placements.npy": "placement settings", "offsets.npy": "placement ranges"}.get(
                name, name.removesuffix(".npy").replace("_", " "))


def _write_array(archive, name, array, progress=None):
    array = np.asarray(array)
    with archive.open(name, "w", force_zip64=True) as stream:
        np.lib.format.write_array_header_2_0(stream, dict(
            descr=np.lib.format.dtype_to_descr(array.dtype), fortran_order=False, shape=array.shape))
        stage = "Saving "+_array_label(name)
        _notify(progress, stage, 0, len(array))
        for start in range(0, len(array), CHUNK_SIZE):
            contiguous = np.ascontiguousarray(array[start:start+CHUNK_SIZE])
            stream.write(memoryview(contiguous).cast("B"))
            _notify(progress, stage, min(start+CHUNK_SIZE, len(array)), len(array))


def _atomic_archive(path, writer):
    path = Path(path).expanduser()
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w+b", dir=path.parent,
                prefix=f".{path.name}.", suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            with zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as archive:
                writer(archive)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def save_binary_project(path, project, *, progress=None):
    _notify(progress, "Validating mathematical data", 0, 1)
    groups = PlacementStore.from_groups(project.groups)
    # The same validator serves legacy and compact project representations.
    from .project import ProjectData
    state = ProjectData(project.surface, groups, project.brush, project.strategy,
                        project.adaptation, project.representation, project.alignment, project.camera)
    state.validate()
    payload_bytes = sum(array.nbytes for array in (project.surface.vertices, project.surface.triangles,
        groups.gaussians.records, groups.originals.records, groups.metadata, groups.offsets))
    if payload_bytes > MAX_ARRAY_BYTES:
        raise ValueError("Project exceeds the documented 8 GiB numerical payload limit.")
    manifest = dict(format=FORMAT, version=VERSION, gaussian_layout=1, placement_layout=1,
        gaussian_count=len(groups.gaussians), placement_count=len(groups),
        vertex_count=len(project.surface.vertices), triangle_count=len(project.surface.triangles),
        gaussian_next_identifier=groups.gaussians._next_id,
        original_next_identifier=groups.originals._next_id,
        limitation_sets=groups.limitation_sets,
        brush=asdict(project.brush), strategy=project.strategy.value,
        adaptation=asdict(project.adaptation), representation=project.representation.value,
        alignment=project.alignment.value, camera=project.camera)
    manifest_text = json.dumps(manifest, allow_nan=False, separators=(",", ":"))
    if len(manifest_text.encode("utf-8")) > MAX_MANIFEST_BYTES:
        raise ValueError("Project manifest exceeds the documented 16 MiB limit.")

    def write(archive):
        archive.writestr("manifest.json", manifest_text)
        for name, array in (("mesh/vertices.npy", np.asarray(project.surface.vertices, dtype="<f8")),
                            ("mesh/triangles.npy", np.asarray(project.surface.triangles, dtype="<i8")),
                            ("gaussians.npy", groups.gaussians.records),
                            ("originals.npy", groups.originals.records),
                            ("placements.npy", groups.metadata), ("offsets.npy", groups.offsets)):
            _write_array(archive, name, array, progress)
    _atomic_archive(path, write)
    _notify(progress, "Project saved", 1, 1)


def _read_json(archive, name):
    info = archive.getinfo(name)
    if info.file_size > MAX_MANIFEST_BYTES:
        raise ValueError("Project manifest exceeds its size limit.")
    def nonfinite(value):
        raise ValueError(f"Nonfinite JSON value: {value}")
    with archive.open(name) as stream:
        return json.load(stream, parse_constant=nonfinite)


def _read_array(archive, name, shape, dtype, progress=None):
    dtype = np.dtype(dtype)
    expected = int(np.prod(shape, dtype=object))*dtype.itemsize
    if expected > MAX_ARRAY_BYTES:
        raise ValueError("Project array exceeds the documented 8 GiB array limit.")
    with archive.open(name) as stream:
        version = np.lib.format.read_magic(stream)
        if version == (1, 0):
            header_shape, fortran, header_dtype = np.lib.format.read_array_header_1_0(stream)
        elif version == (2, 0):
            header_shape, fortran, header_dtype = np.lib.format.read_array_header_2_0(stream)
        else:
            raise ValueError("Unsupported numerical array version.")
        if header_shape != shape or header_dtype != dtype or header_dtype.hasobject or fortran:
            raise ValueError(f"Unexpected numerical layout for {name}.")
        if archive.getinfo(name).file_size != stream.tell()+expected:
            raise ValueError(f"Truncated or oversized numerical array: {name}.")
        array = np.empty(shape, dtype=dtype)
        output = memoryview(array).cast("B")
        position = 0
        stage = "Loading "+_array_label(name)
        _notify(progress, stage, 0, expected)
        while position < expected:
            block = stream.read(min(4*1024**2, expected-position))
            if not block:
                raise ValueError(f"Truncated numerical array: {name}.")
            output[position:position+len(block)] = block
            position += len(block)
            _notify(progress, stage, position, expected)
        return array


def load_binary_project(path, *, progress=None):
    from .project import ProjectData
    try:
        with zipfile.ZipFile(Path(path).expanduser()) as archive:
            names = archive.namelist()
            required = {"manifest.json", "mesh/vertices.npy", "mesh/triangles.npy", "gaussians.npy",
                        "originals.npy", "placements.npy", "offsets.npy"}
            if set(names) != required or len(names) != len(required):
                raise ValueError("Project container has missing, duplicate or unknown entries.")
            manifest = _read_json(archive, "manifest.json")
            if (manifest["format"] != FORMAT or type(manifest["version"]) is not int
                    or manifest["version"] != VERSION or manifest["gaussian_layout"] != 1
                    or manifest["placement_layout"] != 1):
                raise ValueError("Unsupported binary project format/version/layout.")
            counts = [manifest[name] for name in
                      ("gaussian_count", "placement_count", "vertex_count", "triangle_count")]
            if any(type(count) is not int or count < 0 for count in counts):
                raise ValueError("Invalid project counts.")
            n, p, v, t = counts
            if not v or not t or p > n or (p == 0 and n != 0):
                raise ValueError("Invalid project mesh/placement counts.")
            expected_bytes = (n+p)*GAUSSIAN_DTYPE.itemsize+p*PLACEMENT_DTYPE.itemsize+(p+1)*8+(v+t)*24
            if expected_bytes > MAX_ARRAY_BYTES:
                raise ValueError("Project exceeds the documented 8 GiB numerical payload limit.")
            vertices = _read_array(archive, "mesh/vertices.npy", (v, 3), "<f8", progress)
            triangles = _read_array(archive, "mesh/triangles.npy", (t, 3), "<i8", progress)
            if (not np.isfinite(vertices).all() or np.any(triangles < 0) or np.any(triangles >= v)):
                raise ValueError("Invalid embedded mesh.")
            _notify(progress, "Preparing embedded mesh caches", 0, 1)
            surface = SurfaceMesh(pv.PolyData.from_regular_faces(vertices, triangles))
            groups = PlacementStore()
            finals = _read_array(archive, "gaussians.npy", (n,), GAUSSIAN_DTYPE, progress)
            originals = _read_array(archive, "originals.npy", (p,), GAUSSIAN_DTYPE, progress)
            groups.gaussians = GaussianStore._adopt_array(finals, manifest["gaussian_next_identifier"])
            groups.originals = GaussianStore._adopt_array(originals, manifest["original_next_identifier"])
            groups._metadata = _read_array(archive, "placements.npy", (p,), PLACEMENT_DTYPE, progress)
            groups._offsets = _read_array(archive, "offsets.npy", (p+1,), "<i8", progress)
            groups._count = p
            limitations = manifest["limitation_sets"]
            if (not isinstance(limitations, list) or any(not isinstance(value, list) or
                    any(not isinstance(message, str) for message in value) for value in limitations)):
                raise ValueError("Invalid placement limitation messages.")
            groups._limitation_sets = [tuple(value) for value in limitations]
            groups._limitation_lookup = {value: index for index, value in enumerate(groups._limitation_sets)}
            project = ProjectData(surface, groups, BrushSettings(**manifest["brush"]),
                ConstructionStrategy(manifest["strategy"]), AdaptationSettings(**manifest["adaptation"]),
                RepresentationMode(manifest["representation"]), AlignmentMode(manifest["alignment"]),
                manifest["camera"])
            _notify(progress, "Validating mathematical data", 0, 1)
            project.validate()
            _notify(progress, "Project loaded", 1, 1)
            return project
    except (zipfile.BadZipFile, KeyError, TypeError, IndexError, OverflowError, EOFError) as error:
        raise ValueError(f"Malformed binary project: {error}") from error


def export_binary_gaussians(path, samples, *, progress=None):
    store = samples if isinstance(samples, GaussianStore) else GaussianStore()
    if store is not samples:
        store.extend(samples)
    metadata = dict(format="gaussianpaintbrush-gaussians", version=2, count=len(store),
        coordinates="right-handed mesh world coordinates, unchanged mesh units",
        orientation="R columns are local axes in world coordinates; x_world=centre+R@x_local",
        scales="linear positive standard deviations [su,sv,epsilon]",
        covariance="Sigma=R@diag(scales**2)@R.T; derive it from stored orientation/scales",
        colour="RGB display values in [0,1], no colour-space conversion or spherical harmonics",
        opacity="direct peak alpha in [0,1], not logits",
        normal_thickness="third standard deviation is preserved even though planar rendering omits it")
    def write(archive):
        _write_array(archive, "metadata.npy", np.frombuffer(json.dumps(metadata).encode("utf-8"), dtype=np.uint8))
        records = store.records
        for name, field in (("centres", "centre"), ("orientations", "orientation"), ("colours", "colour"),
                            ("opacities", "peak_opacity"), ("group_ids", "group_id"), ("identifiers", "identifier")):
            _write_array(archive, name+".npy", records[field], progress)
        with archive.open("scales.npy", "w", force_zip64=True) as stream:
            np.lib.format.write_array_header_2_0(stream, dict(descr="<f8", fortran_order=False, shape=(len(store), 3)))
            for start in range(0, len(store), CHUNK_SIZE):
                chunk = records[start:start+CHUNK_SIZE]
                scales = np.column_stack((chunk["su"], chunk["sv"], chunk["epsilon"]))
                stream.write(memoryview(scales).cast("B"))
                _notify(progress, "Saving scales", min(start+CHUNK_SIZE, len(store)), len(store))
    _atomic_archive(path, write)
