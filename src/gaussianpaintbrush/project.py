"""Project validation, streaming legacy JSON, binary dispatch and Gaussian export."""

from dataclasses import asdict, dataclass, fields
import json
import os
from pathlib import Path
import tempfile
import zipfile

import numpy as np
import pyvista as pv

from .construction import PlacementGroup, PlacementRequest
from .curvature import AdaptationSettings
from .gaussian import AlignmentMode, ConstructionStrategy, Gaussian
from .geometry import finite_array
from .mesh import SurfaceMesh
from .painting import BrushSettings
from .renderer import RepresentationMode
from .storage import PlacementStore

FORMAT = "gaussianpaintbrush-project"
VERSION = 1


@dataclass
class ProjectData:
    surface: SurfaceMesh
    groups: list[PlacementGroup] | PlacementStore
    brush: BrushSettings
    strategy: ConstructionStrategy
    adaptation: AdaptationSettings
    representation: RepresentationMode = RepresentationMode.COMBINED
    alignment: AlignmentMode = AlignmentMode.SURFACE_ALIGNED
    camera: dict | None = None

    @property
    def gaussians(self):
        if isinstance(self.groups, PlacementStore):
            return self.groups.gaussians
        return [sample for group in self.groups for sample in group.gaussians]

    def validate(self):
        if isinstance(self.groups, PlacementStore):
            self.groups.validate(self.surface.vertices, self.surface.triangles, self.surface.data.length)
        for index, group in enumerate(() if isinstance(self.groups, PlacementStore) else self.groups):
            if not group.gaussians:
                raise ValueError("A placement group must contain final primitives.")
            if len(group.gaussians) > group.request.adaptation.max_children:
                raise ValueError("Placement group exceeds its saved child budget.")
            if any(sample.strategy != group.request.strategy for sample in group.gaussians):
                raise ValueError("Final construction strategies must match their placement request.")
            for sample in (group.request.original, *group.gaussians):
                if sample.group_id != index:
                    raise ValueError("Placement group IDs must match their ordered group.")
                if sample.triangle_index >= len(self.surface.triangles):
                    raise ValueError("Gaussian triangle index is outside the mesh.")
                triangle = self.surface.vertices[self.surface.triangles[sample.triangle_index]]
                if not np.allclose(sample.barycentric @ triangle, sample.centre,
                                   atol=1e-8*self.surface.data.length, rtol=1e-12):
                    raise ValueError("Gaussian centre disagrees with its mesh association.")
            if not all(isinstance(message,str) for message in group.limitations):
                raise ValueError("Placement limitations must be text.")
        if self.camera is not None:
            pose = finite_array(self.camera["pose"], (3,3))
            if np.linalg.norm(pose[0]-pose[1]) == 0 or np.linalg.norm(pose[2]) == 0:
                raise ValueError("Invalid camera pose.")
            if np.linalg.norm(np.cross(pose[0]-pose[1],pose[2])) == 0:
                raise ValueError("Camera up vector is parallel to view direction.")
            if type(self.camera["parallel_projection"]) is not bool:
                raise ValueError("Camera projection must be boolean.")
            for name in ("parallel_scale", "view_angle"):
                value = self.camera[name]
                if not np.isfinite(value) or value <= 0:
                    raise ValueError(f"Invalid camera {name}.")
            if self.camera["view_angle"] >= 180:
                raise ValueError("Invalid camera view angle.")


def gaussian_record(sample):
    result = {}
    for field in fields(Gaussian):
        value = getattr(sample, field.name)
        if isinstance(value, np.ndarray):
            value = value.tolist()
        elif isinstance(value, np.integer):
            value = int(value)
        result[field.name] = value
    return result


def project_record(project):
    project.validate()
    return dict(format=FORMAT, version=VERSION,
        mesh=dict(vertices=project.surface.vertices.tolist(), triangles=project.surface.triangles.tolist()),
        placements=[dict(original=gaussian_record(group.request.original),
            strategy=group.request.strategy.value, adaptation=asdict(group.request.adaptation),
            gaussians=[gaussian_record(sample) for sample in group.gaussians],
            limitations=list(group.limitations)) for group in project.groups],
        brush=asdict(project.brush), strategy=project.strategy.value,
        adaptation=asdict(project.adaptation), representation=project.representation.value,
        alignment=project.alignment.value, camera=project.camera)


def _atomic_json(path, data=None, *, writer=None):
    path = Path(path).expanduser()
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix=f".{path.name}.", suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            if writer is None:
                json.dump(data,stream,allow_nan=False,separators=(",",":"))
            else:
                writer(stream)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary,path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def _stream_records(stream, header, key, records, count, progress, stage):
    """Stream compatibility JSON without an entire collection of dictionaries."""
    stream.write("{")
    for index, (name, value) in enumerate(header.items()):
        if index: stream.write(",")
        json.dump(name, stream); stream.write(":")
        json.dump(value, stream, allow_nan=False, separators=(",", ":"))
    if header: stream.write(",")
    json.dump(key, stream); stream.write(":[")
    for index, record in enumerate(records):
        if index: stream.write(",")
        json.dump(record, stream, allow_nan=False, separators=(",", ":"))
        if progress and index % 2048 == 0:
            progress(stage, index, count)
    stream.write("]}")
    if progress: progress(stage, count, count)


def save_project(path, project, *, progress=None):
    if not str(path).lower().endswith(".json"):
        from .project_binary import save_binary_project
        return save_binary_project(path, project, progress=progress)
    project.validate()
    header = dict(format=FORMAT, version=VERSION,
        mesh=dict(vertices=project.surface.vertices.tolist(), triangles=project.surface.triangles.tolist()),
        brush=asdict(project.brush), strategy=project.strategy.value,
        adaptation=asdict(project.adaptation), representation=project.representation.value,
        alignment=project.alignment.value, camera=project.camera)
    records = (dict(original=gaussian_record(group.request.original),
        strategy=group.request.strategy.value, adaptation=asdict(group.request.adaptation),
        gaussians=[gaussian_record(sample) for sample in group.gaussians],
        limitations=list(group.limitations)) for group in project.groups)
    _atomic_json(path, writer=lambda stream: _stream_records(stream, header, "placements", records,
        len(project.groups), progress, "Saving legacy placements"))


def load_project(path, *, progress=None) -> ProjectData:
    if zipfile.is_zipfile(Path(path).expanduser()):
        from .project_binary import load_binary_project
        return load_binary_project(path, progress=progress)
    def invalid_constant(value):
        raise ValueError(f"Nonfinite JSON number: {value}")

    try:
        with Path(path).expanduser().open(encoding="utf-8") as stream:
            data = json.load(stream,parse_constant=invalid_constant)
        if data["format"] != FORMAT or type(data["version"]) is not int or data["version"] != VERSION:
            raise ValueError("Unsupported native project format/version.")
        vertices = np.asarray(data["mesh"]["vertices"],dtype=float)
        raw_triangles = np.asarray(data["mesh"]["triangles"])
        if (vertices.ndim != 2 or vertices.shape[1] != 3 or len(vertices) == 0
                or not np.all(np.isfinite(vertices)) or raw_triangles.ndim != 2
                or raw_triangles.shape[1] != 3 or len(raw_triangles) == 0
                or not np.issubdtype(raw_triangles.dtype,np.integer)
                or np.any(raw_triangles < 0) or np.any(raw_triangles >= len(vertices))):
            raise ValueError("Invalid embedded triangle mesh.")
        surface = SurfaceMesh(pv.PolyData.from_regular_faces(vertices,raw_triangles))
        groups = []
        for record in data["placements"]:
            request = PlacementRequest(Gaussian(**record["original"]),
                ConstructionStrategy(record["strategy"]), AdaptationSettings(**record["adaptation"]))
            groups.append(PlacementGroup(request,tuple(Gaussian(**s) for s in record["gaussians"]),
                                         tuple(record["limitations"])))
        project = ProjectData(surface,groups,BrushSettings(**data["brush"]),
            ConstructionStrategy(data["strategy"]),AdaptationSettings(**data["adaptation"]),
            RepresentationMode(data["representation"]),AlignmentMode(data["alignment"]),data["camera"])
        project.validate()
        return project
    except (KeyError,TypeError,IndexError,OverflowError,RecursionError) as error:
        raise ValueError(f"Malformed native project: {error}") from error


def export_gaussians(path, samples, *, progress=None):
    """Custom mathematical primitives; not a standard 3DGS interchange format."""
    if str(path).lower().endswith(".npz"):
        from .project_binary import export_binary_gaussians
        return export_binary_gaussians(path, samples, progress=progress)
    records = (dict(centre=sample.centre.tolist(),orientation=sample.orientation.tolist(),
        scales=[sample.su,sample.sv,sample.epsilon],covariance=sample.covariance.tolist(),
        colour=list(sample.colour),opacity=sample.peak_opacity,group_id=sample.group_id)
        for sample in samples)
    metadata = dict(coordinate_system="right-handed mesh world coordinates; no actor transforms",
        units="same as embedded/imported mesh; no assumed physical unit",
        rotation="R columns are local axes in world coordinates; x_world=centre+R@x_local",
        scales="positive standard deviations [su,sv,epsilon], not radii or log scales",
        covariance="Sigma=R@diag(scales**2)@R.T",
        colour="RGB display values in [0,1]; no colour-space conversion",
        opacity="peak alpha in [0,1]; not probability density or integrated mass",
        gaussian_count=len(samples))
    header = dict(format="gaussianpaintbrush-gaussians", version=1, metadata=metadata)
    _atomic_json(path, writer=lambda stream: _stream_records(stream, header, "gaussians", records,
        len(samples), progress, "Exporting JSON Gaussians"))
