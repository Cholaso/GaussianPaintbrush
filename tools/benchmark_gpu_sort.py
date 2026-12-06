"""Validate GPU radix ordering and measure completed sorting at requested counts."""

import argparse
from contextlib import closing
import json
from pathlib import Path
import time

import numpy as np
import pyvista as pv
from OpenGL import GL

from gaussianpaintbrush.gpu_sort import GpuRadixSort


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--counts", type=int, nargs="+", default=[1, 255, 256, 257, 10000, 1000000])
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    results = []
    with closing(pv.Plotter(off_screen=True, window_size=(32, 32))) as plotter:
        plotter.show(auto_close=False, interactive=False)
        sorter = GpuRadixSort()
        buffer = int(GL.glGenBuffers(1))
        try:
            for count in args.counts:
                rng = np.random.default_rng(5115)
                pairs = np.column_stack((rng.integers(0, 2**32, count, dtype=np.uint32),
                                         np.arange(count, dtype=np.uint32)))
                pairs[::7, 0] = 123  # ties must remain stable across groups
                expected = pairs[np.argsort(pairs[:, 0], kind="stable")]
                sorter.reserve(count)
                timings = []
                for repeat in range(args.repeats+1):
                    GL.glBindBuffer(GL.GL_SHADER_STORAGE_BUFFER, buffer)
                    GL.glBufferData(GL.GL_SHADER_STORAGE_BUFFER, pairs.nbytes, pairs, GL.GL_DYNAMIC_DRAW)
                    GL.glFinish()
                    started = time.perf_counter()
                    sorter.sort(buffer, count)
                    GL.glFinish()
                    if repeat:
                        timings.append((time.perf_counter()-started)*1000)
                GL.glBindBuffer(GL.GL_COPY_READ_BUFFER, buffer)
                actual = GL.glGetBufferSubData(GL.GL_COPY_READ_BUFFER, 0, pairs.nbytes)
                np.testing.assert_array_equal(np.frombuffer(actual, dtype=np.uint32).reshape(-1, 2), expected)
                result = dict(count=count, stable_correct=True, median_completed_ms=float(np.median(timings)),
                              scratch_bytes=sorter.allocated_bytes)
                results.append(result)
                print(json.dumps(result), flush=True)
            report = dict(renderer=GL.glGetString(GL.GL_RENDERER).decode(),
                          version=GL.glGetString(GL.GL_VERSION).decode(),
                          repeats=args.repeats, results=results)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
        finally:
            sorter.close()
            GL.glDeleteBuffers(1, [buffer])


if __name__ == "__main__":
    main()
