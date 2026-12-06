"""R1 framebuffer experiments and synchronized renderer benchmarks.

uv run --extra gpu-prototype python tools/investigate_renderer.py --output docs/rendering-r1.json
The application continues to use its original renderer. This tool never writes
projects or changes system GPU preferences. Images can be retained with --images.
"""

import argparse
from contextlib import closing
from dataclasses import replace
import json
from pathlib import Path
import time
import tracemalloc

import numpy as np
import pyvista as pv
from OpenGL import GL

from gaussianpaintbrush.gaussian import Gaussian
from gaussianpaintbrush.mesh import procedural_mesh
from gaussianpaintbrush.renderer import GaussianRenderer

try:
    from tools.rendering_prototypes import PlanarGLPrototype, pack_surfels, vtk_gaussians, query_nanoseconds
except ModuleNotFoundError:
    from rendering_prototypes import PlanarGLPrototype, pack_surfels, vtk_gaussians, query_nanoseconds


def setup_plotter(size=(201, 201)):
    plotter = pv.Plotter(off_screen=True, window_size=size)
    plotter.set_background("black")
    plotter.render_window.SetMultiSamples(0)
    # We need conventional ordered alpha, not VTK's weighted-average OIT.
    if hasattr(plotter.renderer, "SetUseOIT"):
        plotter.renderer.SetUseOIT(False)
    plotter.camera_position = [(0, 0, 2), (0, 0, 0), (0, 1, 0)]
    plotter.enable_parallel_projection()
    plotter.camera.parallel_scale = .5025
    plotter.camera.clipping_range = (.01, 10)
    plotter.show(interactive=False, auto_close=False)
    return plotter


def frame(plotter):
    plotter.render()
    GL.glFinish()
    return plotter.screenshot().astype(float) / 255


def semantic_experiments(images=None):
    results = {}
    for backend in ("planar-gl", "vtk-anisotropic"):
        with closing(setup_plotter()) as plotter:
            prototype = PlanarGLPrototype(plotter) if backend == "planar-gl" else None
            actor = None

            def render(centres, frames, scales, colours, opacity):
                nonlocal actor, prototype
                if backend == "planar-gl":
                    if prototype is not None:
                        prototype.close()
                    prototype = PlanarGLPrototype(plotter)
                    prototype.append(pack_surfels(centres, frames, scales, colours, opacity))
                else:
                    if actor is not None:
                        plotter.remove_actor(actor, render=False)
                    # Experiments rotate about y: exact active wxyz conversion.
                    angles = np.arctan2(frames[:, 0, 2], frames[:, 0, 0])
                    quats = np.column_stack((np.cos(angles/2), np.zeros(len(angles)),
                                             np.sin(angles/2), np.zeros(len(angles))))
                    actor, _ = vtk_gaussians(centres, quats, scales, colours, opacity)
                    plotter.add_actor(actor, reset_camera=False, render=False)
                result = frame(plotter)
                if prototype is not None and prototype.errors:
                    raise RuntimeError(prototype.errors)
                return result

            origin = np.zeros((1, 3))
            identity = np.eye(3)[None]
            scales = np.array([[.1, .05, .001]])
            white = np.ones((1, 3))
            image = render(origin, identity, scales, white, [.6])
            offsets = np.arange(0, 59, 2)
            expected = .6 * np.exp(-.5 * (offsets / 20)**2)
            report = {"falloff_max_error": float(np.max(np.abs(image[100, 100+offsets, 0]-expected))),
                      "peak": image[100, 100].tolist(),
                      "support_outside": image[100, 162].tolist()}
            angle = np.pi/3
            rotation = np.array([[np.cos(angle), 0, np.sin(angle)], [0, 1, 0],
                                 [-np.sin(angle), 0, np.cos(angle)]])[None]
            image = render(origin, rotation, scales, white, [.6])
            mask = image[:, :, 0] > .2
            report["tilted_width_height_ratio"] = float(mask[100].sum() / mask[:, 100].sum())
            # Plane z=0 crosses a tilted white surfel. Left half is behind mesh,
            # right half is in front: centre-depth imposters cannot express it.
            mesh_actor = plotter.add_mesh(pv.Plane(i_resolution=1, j_resolution=1),
                                          color="black", lighting=False, reset_camera=False, render=False)
            # A y rotation of -60 degrees, opposite tilt along tangent u.
            tilted = rotation.transpose(0, 2, 1)
            image = render(origin, tilted, scales, white, [.8])
            report["mesh_crossing_left"] = float(image[100, 90, 0])
            report["mesh_crossing_right"] = float(image[100, 110, 0])
            if images:
                from PIL import Image
                images.mkdir(parents=True, exist_ok=True)
                Image.fromarray(np.rint(255*image).astype(np.uint8)).save(images / f"{backend}-mesh-crossing.png")
            behind = origin.copy(); behind[:, 2] = -.1
            image = render(behind, identity, scales, white, [.8])
            report["behind_opaque_mesh_max"] = float(image.max())
            plotter.remove_actor(mesh_actor, render=False)
            # Deliberately insert front blue before back red. Expected sorted
            # premultiplied result at the centre: red=.5*(1-.25), blue=.25.
            image = render(np.array([[0, 0, .1], [0, 0, -.1]]),
                           np.repeat(identity, 2, axis=0), np.repeat(scales, 2, axis=0),
                           np.array([[0, 0, 1], [1, 0, 0]]), [.25, .5])
            report["overlap_rgb"] = image[100, 100].tolist()
            report["overlap_expected_rgb"] = [.375, 0, .25]
            plotter.camera_position = [(0, 0, -2), (0, 0, 0), (0, 1, 0)]
            report["reverse_camera_overlap_rgb"] = frame(plotter)[100, 100].tolist()
            report["reverse_camera_expected_rgb"] = [.5, 0, .125]
            plotter.camera_position = [(0, 0, 2), (0, 0, 0), (0, 1, 0)]
            # Nearly edge-on remains finite and narrows. Exact edge-on degenerates
            # to no covered samples for a planar surface (thickness not drawn).
            edge = np.array([[[0, 0, 1], [0, 1, 0], [-1, 0, 0]]], dtype=float)
            image = render(origin, edge, scales, white, [.8])
            report["edge_on_lit_pixels"] = int(np.count_nonzero(image[:, :, 0]))
            # Perspective and hardware near-plane clipping of a tilted quad.
            plotter.disable_parallel_projection()
            plotter.camera.clipping_range = (1.98, 10)
            image = render(origin, rotation, scales, white, [.8])
            report["near_plane_lit_pixels"] = int(np.count_nonzero(image[:, :, 0]))
            report["near_plane_finite"] = bool(np.isfinite(image).all())
            plotter.enable_parallel_projection()
            plotter.camera.clipping_range = (.01, 10)
            image = render(np.array([[.51, 0, 0]]), identity, scales, white, [.8])
            report["partially_outside_lit_pixels"] = int(np.count_nonzero(image[:, :, 0]))
            if prototype is not None:
                report["gl_errors"] = prototype.errors
                prototype.close()
            results[backend] = report
    return results


def synthetic(count, scene, seed=5115):
    """Packed derived data; no million-element Python Gaussian-object list.

    Uniform sphere area, outward tangent frames, fixed projected footprint near
    the front. Overlap scene concentrates centres onto a smaller spherical cap.
    No visibility/opacity culling. Both sides are submitted in Gaussian-only mode.
    """
    rng = np.random.default_rng(seed)
    normal = rng.normal(size=(count, 3))
    if scene == "overlap":
        normal[:, :2] *= .15
        normal[:, 2] = np.abs(normal[:, 2]) + .5
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    axis = np.eye(3)[np.argmin(np.abs(normal), axis=1)]
    tangent_u = np.cross(axis, normal)
    tangent_u /= np.linalg.norm(tangent_u, axis=1)[:, None]
    tangent_v = np.cross(normal, tangent_u)
    frames = np.stack((tangent_u, tangent_v, normal), axis=2)
    scales = np.broadcast_to([.004, .002, .0001], (count, 3))
    colours = .15 + .8 * (normal + 1) / 2
    return pack_surfels(normal, frames, scales, colours, np.full(count, .65))


def summary(values):
    return {"measured_frames": len(values), "measured_duration_s": float(np.sum(values)),
            "median_ms": float(np.median(values)*1000),
            "p95_ms": float(np.percentile(values, 95)*1000),
            "p99_ms": float(np.percentile(values, 99)*1000),
            "mean_fps": float(len(values)/np.sum(values))}


def benchmark(counts, frames, resolution, backends, budget_mib):
    result = []
    surface = procedural_mesh()
    for count in counts:
        for scene in ("surface", "overlap"):
            packed = synthetic(count, scene)
            for backend in backends:
                # CPU arrays alone; excludes mathematical objects, VTK/GPU copies.
                if backend == "legacy" and count*40540 > budget_mib*1024**2:
                    result.append({"backend": backend, "count": count, "scene": scene,
                                   "skipped": "legacy geometry exceeds explicit CPU-buffer budget"})
                    continue
                with closing(setup_plotter(resolution)) as plotter:
                    plotter.camera_position = [(0, 0, 3), (0, 0, 0), (0, 1, 0)]
                    plotter.disable_parallel_projection()
                    plotter.camera.view_angle = 45
                    plotter.camera.clipping_range = (.1, 10)
                    GL.glFinish()
                    prototype = None
                    item = {"backend": backend, "scene": scene, "count": count,
                            "resolution": list(resolution), "visible_count": None,
                            "culled_count": None, "submitted_count": count,
                            "gl_renderer": GL.glGetString(GL.GL_RENDERER).decode(),
                            "projected_sigma_px_near_front": [.004*resolution[1]/(4*np.tan(np.pi/8)),
                                                              .002*resolution[1]/(4*np.tan(np.pi/8))]}
                    if backend == "legacy":
                        # Actual independent immutable Gaussian records, not [one]*N.
                        source = Gaussian.from_hit(surface.hit(0, surface.vertices[surface.triangles[0]].mean(axis=0)), .004)
                        started = time.perf_counter()
                        tracemalloc.start()
                        samples = []
                        for row in packed:
                            u, v = row[1, :3].astype(float)/.004, row[2, :3].astype(float)/.002
                            normal = np.cross(u, v); normal /= np.linalg.norm(normal)
                            orientation = np.column_stack((u, v, normal)).astype(float)
                            # float32 packed axes require reorthonormalization.
                            u = orientation[:, 0]; u /= np.linalg.norm(u)
                            v = np.cross(normal, u)
                            samples.append(replace(source, centre=row[0, :3].astype(float),
                                orientation=np.column_stack((u, v, normal)), reference_normal=normal,
                                sv=.002, colour=tuple(row[3, :3]), peak_opacity=float(row[3, 3])))
                        item["object_construction_s"] = time.perf_counter()-started
                        item["object_tracemalloc_bytes"] = tracemalloc.get_traced_memory()[0]
                        tracemalloc.stop()
                        renderer = GaussianRenderer(plotter)
                        started = time.perf_counter()
                        renderer.add_many(samples)
                        item["insert_cpu_ms"] = (time.perf_counter()-started)*1000
                        item["allocated_geometry_cpu_bytes"] = sum(getattr(renderer, name).nbytes for name in
                            ("_points", "_rgba", "_connectivity", "_offsets"))
                        item["active_geometry_bytes_per_gaussian"] = 40540
                    else:
                        prototype = PlanarGLPrototype(plotter)
                        started = time.perf_counter()
                        prototype.append(packed)
                        GL.glFinish()
                        item["initial_upload_completed_ms"] = (time.perf_counter()-started)*1000
                        item["allocated_gpu_buffer_bytes"] = prototype.capacity*68
                        item["gpu_bytes_per_capacity_slot"] = 68
                    # Warm-up shader compilation, upload, sort and two frames.
                    for _ in range(3):
                        plotter.render(); GL.glFinish()
                    for moving in (False, True):
                        times, sort_times, gpu_times = [], [], []
                        query = int(GL.glGenQueries(1)[0])
                        for _ in range(frames):
                            if moving:
                                plotter.camera.Azimuth(2)
                            started = time.perf_counter()
                            if not prototype:
                                GL.glBeginQuery(GL.GL_TIME_ELAPSED, query)
                            plotter.render()
                            if not prototype:
                                GL.glEndQuery(GL.GL_TIME_ELAPSED)
                            GL.glFinish()
                            times.append(time.perf_counter()-started)
                            gpu_times.append(query_nanoseconds(prototype.draw_query if prototype else query)/1e6)
                            if prototype:
                                sort_times.append(prototype.sort_seconds*1000)
                        GL.glDeleteQueries(1, [query])
                        label = "moving" if moving else "static"
                        item[label] = summary(times)
                        timer_label = "gpu_draw_median_ms" if prototype else "gpu_stream_elapsed_median_ms"
                        item[label][timer_label] = float(np.median(gpu_times))
                        item[label]["cpu_sort_median_ms"] = float(np.median(sort_times)) if sort_times else None
                    extra = packed[:min(1000, count)]
                    started = time.perf_counter()
                    if prototype:
                        uploaded_before = prototype.uploaded_bytes
                        capacity_before = prototype.capacity
                        prototype.append(extra)
                        GL.glFinish()
                        item["incremental_attribute_upload_bytes"] = prototype.uploaded_bytes-uploaded_before
                        item["growth_happened"] = prototype.capacity != capacity_before
                        item["gpu_allocation_bytes_after_growth"] = prototype.capacity*68
                        item["growth_device_attribute_copy_bytes"] = count*64 if item["growth_happened"] else 0
                    else:
                        renderer.add_many(samples[:len(extra)])
                    item["incremental_insert_ms"] = (time.perf_counter()-started)*1000
                    started = time.perf_counter()
                    plotter.render(); GL.glFinish()
                    item["first_frame_after_append_ms"] = (time.perf_counter()-started)*1000
                    screenshot = plotter.screenshot()
                    item["framebuffer_nonblack_pixels_after_append"] = int(np.count_nonzero(np.any(screenshot, axis=2)))
                    if prototype:
                        started = time.perf_counter()
                        prototype.append(extra)
                        GL.glFinish()
                        item["headroom_append_completed_ms"] = (time.perf_counter()-started)*1000
                        item["headroom_attribute_upload_bytes"] = extra.nbytes
                        started = time.perf_counter()
                        plotter.render(); GL.glFinish()
                        item["first_frame_after_headroom_append_ms"] = (time.perf_counter()-started)*1000
                        item["gl_errors"] = prototype.errors
                        if prototype.errors:
                            raise RuntimeError(prototype.errors)
                        prototype.close()
                    else:
                        renderer.clear()
                        del samples
                    result.append(item)
                    print(json.dumps(item), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--images", type=Path)
    parser.add_argument("--counts", type=int, nargs="*", default=[1000, 10000])
    parser.add_argument("--frames", type=int, default=12)
    parser.add_argument("--resolution", type=int, nargs=2, default=[1920, 1080])
    parser.add_argument("--backends", nargs="+", choices=["legacy", "planar-gl"], default=["legacy", "planar-gl"])
    parser.add_argument("--legacy-budget-mib", type=int, default=512)
    args = parser.parse_args()
    if args.frames < 2 or any(count < 1 for count in args.counts) or min(args.resolution) < 1:
        parser.error("Use positive counts/resolution and at least two frames.")
    report = {"milestone": "R1 investigation, not production scalability acceptance",
              "semantics": semantic_experiments(args.images),
              "protocol": {"warmup_frames": 3, "measured_frames": args.frames,
                           "camera": "45 degree perspective, eye (0,0,3), target origin; azimuth +2 degrees/frame",
                           "vsync": "offscreen, no intentional frame limiter; driver override unknown",
                           "completion": "glFinish each frame; prototype GL_TIME_ELAPSED wraps only instanced draw; legacy query spans VTK render and CPU submission gaps",
                           "quality": "rectangular 3 sigma, no opacity/projected-size culling; opaque mesh absent in timing scenes",
                           "dataset": "seed 5115, radius-one sphere; overlap compresses x/y and uses positive-z cap",
                           "save_load": "not benchmarked: production object/JSON path unchanged"}}
    print(json.dumps(report, indent=2), flush=True)
    report["benchmarks"] = benchmark(args.counts, args.frames, tuple(args.resolution),
                                     args.backends, args.legacy_budget_mib)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
