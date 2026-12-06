"""Reproducible production rendering, native persistence and application checks.

uv run python tools/benchmark_production.py --counts 1000 10000 100000 500000 1000000 3000000 5000000 --output docs/production-performance.json

Every synthetic primitive has a real prepared-mesh triangle/barycentric/normal
association and its own saved original placement. Default persistence validation
actually saves, reloads, exports and opens/paints the one-million-record project.
Large artifacts live under .test-tmp and are removed after validation unless kept.
"""

import argparse
from contextlib import closing
import ctypes
from dataclasses import asdict
import gc
import hashlib
import json
from pathlib import Path
import platform
import time

import numpy as np
from OpenGL import GL
import pyvista as pv

from gaussianpaintbrush.app import Application
from gaussianpaintbrush.curvature import AdaptationSettings
from gaussianpaintbrush.gaussian import ConstructionStrategy
from gaussianpaintbrush.mesh import procedural_mesh
from gaussianpaintbrush.painting import BrushSettings
from gaussianpaintbrush.project import ProjectData, save_project, load_project, export_gaussians
from gaussianpaintbrush.renderer import GaussianRenderer, RepresentationMode
from gaussianpaintbrush.storage import GaussianStore, PlacementStore, GAUSSIAN_DTYPE, STRATEGIES, CHUNK_SIZE


def process_memory():
    if platform.system() != "Windows":
        return None
    class Memory(ctypes.Structure):
        _fields_ = [("size", ctypes.c_ulong), ("faults", ctypes.c_ulong)] + [
            (name, ctypes.c_size_t) for name in
            ("peak_working", "working", "peak_paged_pool", "paged_pool", "peak_nonpaged_pool",
             "nonpaged_pool", "pagefile", "peak_pagefile", "private")]
    memory = Memory(); memory.size = ctypes.sizeof(memory)
    kernel = ctypes.windll.kernel32
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    psapi = ctypes.windll.psapi
    psapi.GetProcessMemoryInfo.argtypes = (ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong)
    if psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(memory), memory.size):
        return dict(working_set_bytes=memory.working, private_bytes=memory.private,
                    process_lifetime_peak_working_set_bytes=memory.peak_working)
    return None


def synthetic_project(surface, count, scene, seed=5115):
    """Uniform triangle-area sampling, float64 math and bounded temporary arrays."""
    groups = PlacementStore()
    groups.gaussians.reserve(count); groups.originals.reserve(count); groups.reserve(count)
    triangles = surface.vertices[surface.triangles]
    areas = np.linalg.norm(np.cross(triangles[:, 1]-triangles[:, 0], triangles[:, 2]-triangles[:, 0]), axis=1)
    if scene == "overlap":
        areas *= triangles[:, :, 2].mean(axis=1) > .6*surface.vertices[:, 2].max()
    probabilities = areas/areas.sum()
    rng = np.random.default_rng(seed)
    for start in range(0, count, CHUNK_SIZE):
        size = min(CHUNK_SIZE, count-start)
        indices = rng.choice(len(triangles), size=size, p=probabilities)
        root = np.sqrt(rng.random(size))
        split = rng.random(size)
        barycentric = np.column_stack((1-root, root*(1-split), root*split))
        normals = np.einsum("ni,nij->nj", barycentric, surface.vertex_normals[surface.triangles[indices]])
        normals /= np.linalg.norm(normals, axis=1)[:, None]
        reference = np.eye(3)[np.argmin(np.abs(normals), axis=1)]
        u = np.cross(reference, normals); u /= np.linalg.norm(u, axis=1)[:, None]
        v = np.cross(normals, u)
        records = np.zeros(size, dtype=GAUSSIAN_DTYPE)
        records["centre"] = np.einsum("ni,nij->nj", barycentric, triangles[indices])
        records["orientation"] = np.stack((u, v, normals), axis=2)
        records["su"], records["sv"], records["epsilon"] = .004, .002, .0001
        records["colour"] = .2+.35*(normals+1)
        records["peak_opacity"] = .65
        records["triangle_index"] = indices
        records["barycentric"] = barycentric
        records["reference_normal"] = normals
        records["group_id"] = np.arange(start, start+size)
        records["strategy"] = STRATEGIES.index(ConstructionStrategy.SURFACE_ALIGNED)
        groups.gaussians.append_records(records)
        groups.originals.append_records(records, validate=False)
    groups._metadata[:count] = (STRATEGIES.index(ConstructionStrategy.SURFACE_ALIGNED), .005, 16, 4, 0)
    groups._offsets[:count+1] = np.arange(count+1)
    groups._count = count
    return ProjectData(surface, groups, BrushSettings(.004, aspect_ratio=.5, opacity=.65),
        ConstructionStrategy.SURFACE_ALIGNED, AdaptationSettings(), RepresentationMode.GAUSSIANS_ONLY,
        camera=dict(pose=[[0., 0., 3.], [0., 0., 0.], [0., 1., 0.]], parallel_projection=False,
                    parallel_scale=1.2, view_angle=45.))


def mathematical_digest(project):
    digest = hashlib.sha256()
    for array in (project.groups.gaussians.records, project.groups.originals.records,
                  project.groups.metadata, project.groups.offsets,
                  project.surface.vertices, project.surface.triangles):
        for start in range(0, len(array), CHUNK_SIZE):
            digest.update(memoryview(np.ascontiguousarray(array[start:start+CHUNK_SIZE])).cast("B"))
    settings = dict(brush=asdict(project.brush), adaptation=asdict(project.adaptation),
                    strategy=project.strategy.value, representation=project.representation.value,
                    alignment=project.alignment.value, camera=project.camera,
                    limitation_sets=project.groups.limitation_sets)
    digest.update(json.dumps(settings, sort_keys=True).encode())
    return digest.hexdigest()


def summary(times):
    return dict(frames=len(times), duration_s=float(np.sum(times)), mean_fps=float(len(times)/np.sum(times)),
                median_ms=float(np.median(times)*1000), p95_ms=float(np.percentile(times, 95)*1000),
                p99_ms=float(np.percentile(times, 99)*1000))


def completed_frame(plotter):
    started = time.perf_counter()
    plotter.render()
    GL.glFinish()
    return time.perf_counter()-started


def indirect_count(renderer):
    from gaussianpaintbrush.gpu_renderer import saved_gl_state
    # Explicit benchmark-only readback after synchronization. The interactive
    # renderer uses indirect drawing and asynchronous counters instead.
    with saved_gl_state():
        GL.glBindBuffer(GL.GL_COPY_READ_BUFFER, renderer._backend._resources.command)
        result = GL.glGetBufferSubData(GL.GL_COPY_READ_BUFFER, 0, 16)
    return int(np.frombuffer(result, dtype=np.uint32)[1])


def verify_persistence(project, workdir, *, application_check=True, keep=False):
    path = workdir/"million.gpaint"
    export = workdir/"million.npz"
    before = mathematical_digest(project)
    started = time.perf_counter(); save_project(path, project); save_s = time.perf_counter()-started
    size = path.stat().st_size
    started = time.perf_counter(); restored = load_project(path); load_s = time.perf_counter()-started
    after = mathematical_digest(restored)
    if after != before:
        raise AssertionError("Native project mathematical/placement round trip changed data.")
    started = time.perf_counter(); export_gaussians(export, restored.gaussians); export_s = time.perf_counter()-started
    with np.load(export, allow_pickle=False) as data:
        metadata = json.loads(data["metadata"].tobytes())
        assert metadata["count"] == len(project.gaussians)
        for name, field in (("centres", "centre"), ("orientations", "orientation"), ("colours", "colour"),
                            ("opacities", "peak_opacity"), ("group_ids", "group_id"), ("identifiers", "identifier")):
            np.testing.assert_array_equal(data[name], project.gaussians.records[field])
        np.testing.assert_array_equal(data["scales"], np.column_stack((project.gaussians.records["su"],
            project.gaussians.records["sv"], project.gaussians.records["epsilon"])))
    result = dict(count=len(project.gaussians), placement_count=len(project.groups), save_s=save_s,
                  load_s=load_s, export_s=export_s, project_bytes=size, export_bytes=export.stat().st_size,
                  complete_roundtrip_sha256=after, export_all_attributes_equal=True)
    del restored; gc.collect()
    if application_check:
        app = Application(off_screen=True)
        app.plotter.window_size = (800, 600)
        app.plotter.show(auto_close=False, interactive=False)
        try:
            started = time.perf_counter()
            if not app.load_project(path):
                raise AssertionError(app.status_message)
            GL.glFinish()
            result["application_open_completed_s"] = time.perf_counter()-started
            assert len(app.gaussians) == len(project.gaussians)
            assert mathematical_digest(app.project_data()) == before
            started = time.perf_counter()
            placed = app.place(400, 300)
            GL.glFinish()
            if placed is None:
                raise AssertionError("Painting after large-project reload missed the mesh.")
            assert len(app.gaussians) == len(project.gaussians)+1
            assert len(app.placements) == len(project.groups)+1
            result["first_paint_after_reload_completed_ms"] = (time.perf_counter()-started)*1000
            result["application_rendering_statistics"] = app.gaussian_renderer.get_statistics()
            assert result["application_rendering_statistics"]["error"] is None
            result["application_load_render_paint_verified"] = True
        finally:
            app.release_resources(); app.plotter.close()
    if not keep:
        path.unlink(); export.unlink()
    return result


def benchmark(args):
    started = time.perf_counter()
    surface = procedural_mesh(args.shape)
    report = dict(platform=platform.platform(), processor=platform.processor(),
        python=platform.python_version(), numpy=np.__version__, pyvista=pv.__version__,
        mesh_prepare_s=time.perf_counter()-started,
        protocol=dict(resolution=args.resolution, seed=5115, shape=args.shape,
            scenes="triangle-area sphere distribution and concentrated positive-z cap",
            standard_deviations=[.004, .002, .0001], peak_opacity=.65,
            approximate_near_front_sigma_pixels=[2.60735, 1.30368],
            warmup_frames=3, measured_frames=args.frames,
            camera="perspective 45 degrees, (0,0,3) to origin, moving +2 degrees azimuth/frame",
            completion="glFinish after every frame; FPS is completed frames / measured wall time",
            vsync="offscreen, no intentional limiter, driver override unknown",
            quality="rectangular 3 sigma; GPU centre-depth radix ordering; frustum/zero-alpha/degenerate culling; optional thresholds disabled",
            visibility="GPU accepted frustum candidates, before opaque-mesh occlusion; counter readback outside timing",
            gpu_memory="allocated attribute/order/scratch buffers, excludes driver overhead",
            count_limit="requested counts tested, unsupported device limits fail explicitly"),
        benchmarks=[], persistence=[])
    args.workdir.mkdir(parents=True, exist_ok=True)
    for count in args.counts:
        for scene in ("surface", "overlap"):
            started = time.perf_counter()
            project = synthetic_project(surface, count, scene)
            generation = time.perf_counter()-started
            with closing(pv.Plotter(off_screen=True, window_size=tuple(args.resolution))) as plotter:
                plotter.set_background("black")
                plotter.render_window.SetMultiSamples(0)
                plotter.camera_position = [(0, 0, 3), (0, 0, 0), (0, 1, 0)]
                plotter.camera.view_angle = 45
                plotter.camera.clipping_range = (.1, 10)
                plotter.show(auto_close=False, interactive=False)
                renderer = GaussianRenderer(plotter, backend="gpu")
                try:
                    started = time.perf_counter(); renderer.add_many(project.gaussians)
                    conversion = time.perf_counter()-started
                    started = time.perf_counter(); renderer.initialize(); GL.glFinish()
                    upload = time.perf_counter()-started
                    for _ in range(3): completed_frame(plotter)
                    result = dict(count=count, placements=len(project.groups), scene=scene,
                        mathematical_generation_s=generation, render_conversion_s=conversion,
                        initial_upload_completed_s=upload,
                        authoritative_array_bytes=project.groups.allocated_bytes,
                        process_memory=process_memory(), renderer=renderer.get_statistics()["renderer"])
                    for moving in (False, True):
                        times = []
                        for _ in range(args.frames):
                            if moving: plotter.camera.Azimuth(2)
                            times.append(completed_frame(plotter))
                        assert renderer.get_statistics()["error"] is None, renderer.get_statistics()
                        values = summary(times)
                        values["gpu_draw_last_completed_ms"] = renderer.get_statistics()["gpu_draw_ms"]
                        values["submitted_visible_candidates"] = indirect_count(renderer)
                        values["culled"] = count-values["submitted_visible_candidates"]
                        result["moving" if moving else "static"] = values
                        print(json.dumps(dict(stage="frames", count=count, scene=scene, moving=moving, **values)), flush=True)
                    before_stats = renderer.get_statistics()
                    amount = min(1000, count)
                    extra = GaussianStore(); extra.append_records(project.gaussians.records[:amount])
                    started = time.perf_counter(); renderer.add_many(extra); renderer.initialize(); GL.glFinish()
                    result["append_with_growth_completed_ms"] = (time.perf_counter()-started)*1000
                    result["append_attribute_upload_bytes"] = renderer.get_statistics()["attribute_upload_bytes"]-before_stats["attribute_upload_bytes"]
                    result["first_frame_after_growth_ms"] = completed_frame(plotter)*1000
                    started = time.perf_counter(); renderer.add_many(extra); renderer.initialize(); GL.glFinish()
                    result["headroom_append_completed_ms"] = (time.perf_counter()-started)*1000
                    result["first_frame_after_headroom_ms"] = completed_frame(plotter)*1000
                    result["statistics_after_append"] = renderer.get_statistics()
                    screenshot = plotter.screenshot()
                    result["framebuffer_nonblack_pixels"] = int(np.count_nonzero(np.any(screenshot, axis=2)))
                    assert result["framebuffer_nonblack_pixels"] > 0
                    assert renderer.get_statistics()["error"] is None
                    report["benchmarks"].append(result)
                    print(json.dumps(dict(stage="complete", count=count, scene=scene)), flush=True)
                finally:
                    renderer.release_resources()
            if count == args.persist_count and scene == "surface":
                print(json.dumps(dict(stage="persistence", count=count)), flush=True)
                report["persistence"].append(verify_persistence(project, args.workdir,
                    application_check=not args.no_application_check, keep=args.keep_artifacts))
            del project, renderer
            gc.collect()
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--counts", type=int, nargs="+", default=[1000, 10000, 100000, 500000, 1000000, 3000000, 5000000])
    parser.add_argument("--frames", type=int, default=60)
    parser.add_argument("--resolution", type=int, nargs=2, default=[1920, 1080])
    parser.add_argument("--shape", choices=["sphere", "torus"], default="sphere")
    parser.add_argument("--persist-count", type=int, default=1000000)
    parser.add_argument("--no-application-check", action="store_true")
    parser.add_argument("--keep-artifacts", action="store_true")
    parser.add_argument("--workdir", type=Path, default=Path(".test-tmp/production-benchmark"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.frames < 2 or min(args.counts) < 1 or min(args.resolution) < 1:
        parser.error("Positive counts/resolution and at least two frames are required.")
    benchmark(args)


if __name__ == "__main__":
    main()
