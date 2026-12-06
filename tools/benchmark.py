"""Reproducible targeted CPU/readback measurements, not an FPS benchmark.

uv run python tools/benchmark.py --output docs/performance.json
The reference generator below retains the pre-optimization numerical algorithm.
Both generators write the same preallocated arrays and are checked for equality.
"""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import platform
import statistics
import time

import numpy as np
import pyvista as pv

from gaussianpaintbrush.construction import PlacementRequest, construct_group
from gaussianpaintbrush.curvature import AdaptationSettings
from gaussianpaintbrush.gaussian import AlignmentMode, ConstructionStrategy, Gaussian
from gaussianpaintbrush.mesh import procedural_mesh
from gaussianpaintbrush.renderer import GaussianRenderer, _U, _V


def legacy_generate(batch,samples):
    for index,sample in enumerate(samples):
        u,v,n = sample.effective_orientation(batch.mode).T
        qu,qv = _U*sample.su,_V*sample.sv
        origin = sample.centre+.02*min(sample.su,sample.sv)*n
        region = slice(index*len(_U),(index+1)*len(_U))
        batch._points[region] = origin+qu[:,None]*u+qv[:,None]*v
        batch._rgba[region,:3] = np.rint(255*np.asarray(sample.colour))
        batch._rgba[region,3] = np.rint(255*sample.tangent_opacity(qu,qv))


def median_time(function,repeats):
    times = []
    for _ in range(repeats):
        start = time.perf_counter(); function(); times.append(time.perf_counter()-start)
    return statistics.median(times)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--count",type=int,default=1000)
    parser.add_argument("--repeats",type=int,default=5)
    parser.add_argument("--output",type=Path)
    args = parser.parse_args()
    if args.count < 1 or args.repeats < 1: parser.error("Count/repeats must be positive.")
    started = time.perf_counter(); surface = procedural_mesh(); preprocessing = time.perf_counter()-started
    samples = [Gaussian.from_hit(surface.hit(i%len(surface.triangles),surface.vertices[
        surface.triangles[i%len(surface.triangles)]].mean(axis=0)),.04) for i in range(args.count)]
    plotter = pv.Plotter(off_screen=True,window_size=(800,600))
    try:
        plotter.add_mesh(surface.data)
        batch = GaussianRenderer(plotter)
        batch._points = np.empty((args.count*len(_U),3))
        batch._rgba = np.empty((args.count*len(_U),4),dtype=np.uint8)
        legacy_generate(batch,samples)
        expected_points,expected_rgba = batch._points.copy(),batch._rgba.copy()
        def optimized():
            batch._write_positions(samples); batch._write_colours(samples)
        optimized()
        np.testing.assert_allclose(batch._points,expected_points,atol=1e-14)
        np.testing.assert_array_equal(batch._rgba,expected_rgba)
        before = median_time(lambda:legacy_generate(batch,samples),args.repeats)
        after = median_time(optimized,args.repeats)
        started = time.perf_counter(); batch.add_many(samples); insertion = time.perf_counter()-started
        alignment = median_time(lambda:batch.set_alignment(samples,AlignmentMode.FIXED_ORIENTATION),args.repeats)
        batch.set_alignment(samples,AlignmentMode.SURFACE_ALIGNED)
        plotter.show(interactive=False,auto_close=False)
        plotter.screenshot()
        readback = median_time(lambda:plotter.screenshot(),args.repeats)
        request = PlacementRequest(replace(samples[0],su=.08,sv=.08),
            ConstructionStrategy.CURVATURE_ADAPTIVE_SUBDIVISION,AdaptationSettings(.005,16,4))
        placement = median_time(lambda:construct_group(surface,request),args.repeats)
        group = construct_group(surface,request)
        result = dict(platform=platform.platform(),processor=platform.processor(),
            python=platform.python_version(),numpy=np.__version__,pyvista=pv.__version__,
            graphics=plotter.render_window.ReportCapabilities().splitlines()[:3],
            count=args.count,repeats=args.repeats,resolution=[800,600],
            mesh_prepare_s=preprocessing,generation_before_s=before,generation_after_s=after,
            batch_insert_s=insertion,alignment_median_s=alignment,
            screenshot_readback_median_s=readback,subdivision_placement_median_s=placement,
            subdivision_count=len(group.gaussians),subdivision_limitations=list(group.limitations),
            notes="CPU generator medians write identical preallocated float64/RGBA arrays; screenshot readback is not FPS or GPU frame time.")
        output = json.dumps(result,indent=2)
        if args.output:
            args.output.parent.mkdir(parents=True,exist_ok=True)
            args.output.write_text(output+"\n",encoding="utf-8")
        print(output)
    finally:
        plotter.close()


if __name__ == "__main__": main()
