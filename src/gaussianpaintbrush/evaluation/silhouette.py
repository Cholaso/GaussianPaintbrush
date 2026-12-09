"""Optional offscreen silhouette measurements using the production GPU renderer."""

from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class SilhouetteSettings:
    views: int = 8
    width: int = 384
    height: int = 384
    threshold: float = .05
    margin_fraction: float = .25

    def __post_init__(self):
        if any(type(value) is not int or value < 1 for value in (self.views, self.width, self.height)):
            raise ValueError("Camera count and image dimensions must be positive integers.")
        if not 0 < self.threshold <= 1:
            raise ValueError("Silhouette threshold must be in (0, 1].")
        if not np.isfinite(self.margin_fraction) or self.margin_fraction < 0:
            raise ValueError("Silhouette margin must be finite and nonnegative.")


def compare_masks(reference, gaussian):
    reference, gaussian = np.asarray(reference, dtype=bool), np.asarray(gaussian, dtype=bool)
    if reference.shape != gaussian.shape or reference.ndim != 2:
        raise ValueError("Expected two equally sized two-dimensional masks.")
    reference_area = int(reference.sum())
    intersection = int(np.count_nonzero(reference & gaussian))
    missing = reference_area - intersection
    excess = int(gaussian.sum()) - intersection
    union = reference_area + excess
    return {
        "reference_pixels": reference_area, "gaussian_pixels": intersection + excess,
        "intersection_pixels": intersection, "union_pixels": union,
        "missing_pixels": missing, "excess_pixels": excess,
        "iou": intersection / union if union else None,
        "missing_fraction": missing / reference_area if reference_area else None,
        "excess_fraction": excess / reference_area if reference_area else None,
    }


def camera_views(surface, settings):
    lower, upper = surface.vertices.min(axis=0), surface.vertices.max(axis=0)
    target = lower + (upper - lower) / 2
    radius = (.5 + settings.margin_fraction) * surface.data.length
    distance = 4 * radius
    scale = radius / min(1., settings.width / settings.height)
    cameras = []
    for index in range(settings.views):
        # One point per Fibonacci latitude stratum, away from poles and the
        # exact equatorial plane so a flat baseline also works with one view.
        z = 1 - 2 * (index + .375) / settings.views
        angle = (index + .25) * np.pi * (3 - np.sqrt(5))
        radial = np.sqrt(1 - z*z)
        direction = np.array([radial * np.cos(angle), radial * np.sin(angle), z])
        cameras.append({
            "position": (target + distance * direction).tolist(), "target": target.tolist(),
            "up": [0., 0., 1.], "projection": "parallel", "parallel_scale": scale,
            "clipping_range": [distance - 2*radius, distance + 2*radius],
        })
    return cameras


class GpuSilhouettes:
    """Reuse one context and the reference masks for a complete dataset comparison."""

    def __init__(self, surface, settings):
        self.surface = surface
        self.settings = settings
        self.cameras = camera_views(surface, settings)
        self.resources = ExitStack()

    def __enter__(self):
        import pyvista as pv
        from OpenGL import GL
        from ..renderer import GaussianRenderer

        try:
            self.plotter = pv.Plotter(off_screen=True, window_size=(self.settings.width, self.settings.height))
            self.resources.callback(self.plotter.close)
            self.plotter.set_background("black")
            self.plotter.render_window.SetMultiSamples(0)
            self.mesh = self.plotter.add_mesh(self.surface.data, color="white", lighting=False,
                                              reset_camera=False, render=False)
            self.plotter.show(interactive=False, auto_close=False)
            self.plotter.render_window.MakeCurrent()
            self.device = {}
            for name, constant in (("vendor", GL.GL_VENDOR), ("renderer", GL.GL_RENDERER),
                                   ("version", GL.GL_VERSION)):
                value = GL.glGetString(constant)
                if value is None:
                    raise RuntimeError("No active offscreen OpenGL context.")
                self.device[name] = value.decode(errors="replace")
            self.renderer = GaussianRenderer(self.plotter, backend="gpu")
            self.resources.callback(self.renderer.release_resources)
            self.reference = [self._mask(camera) for camera in self.cameras]
            if not any(mask.any() for mask in self.reference):
                raise RuntimeError("The reference mesh is blank in all silhouette views.")
            self.mesh.visibility = False
        except Exception:
            self.resources.close()
            raise
        return self

    def __exit__(self, *_):
        self.resources.close()

    def _mask(self, camera):
        self.plotter.camera_position = (camera["position"], camera["target"], camera["up"])
        self.plotter.enable_parallel_projection()
        self.plotter.camera.parallel_scale = camera["parallel_scale"]
        self.plotter.camera.clipping_range = camera["clipping_range"]
        self.plotter.render()
        image = self.plotter.screenshot(return_img=True)
        return image[:, :, 0] >= np.ceil(self.settings.threshold * 255)

    def evaluate(self, records, image_dir=None):
        from ..storage import CHUNK_SIZE, GaussianStore

        # White RGB over black measures composited opacity and removes paint hue
        # from mask extraction. Stored geometry and alpha remain authoritative.
        white = GaussianStore()
        white.reserve(len(records))
        for start in range(0, len(records), CHUNK_SIZE):
            chunk = records[start:start + CHUNK_SIZE].copy()
            chunk["colour"] = 1.
            white.append_records(chunk, validate=False)
        self.renderer.replace_gaussians(white)
        details = []
        for index, (camera, reference) in enumerate(zip(self.cameras, self.reference)):
            mask = self._mask(camera)
            error = self.renderer.get_statistics()["error"]
            if error:
                raise RuntimeError(str(error))
            details.append({"view": index, **compare_masks(reference, mask)})
            if image_dir is not None:
                _save_masks(Path(image_dir), index, reference, mask)
        ious = np.array([view["iou"] for view in details if view["iou"] is not None])
        return {
            "status": "measured", "backend": "production OpenGL GaussianRenderer", "device": self.device,
            "views": details, "iou_views": len(ious), "mean_iou": float(ious.mean()) if len(ious) else None,
            "std_iou": float(ious.std()) if len(ious) else None,
            "min_iou": float(ious.min()) if len(ious) else None,
        }


def _save_masks(directory, index, reference, gaussian):
    from PIL import Image

    directory.mkdir(parents=True, exist_ok=True)
    stem = f"view-{index:03d}"
    for name, mask in (("mesh", reference), ("gaussian", gaussian)):
        Image.fromarray(mask.astype(np.uint8) * 255).save(directory / f"{stem}-{name}.png")
    rgb = np.zeros((*reference.shape, 3), dtype=np.uint8)
    rgb[reference & gaussian] = [220, 220, 220]
    rgb[reference & ~gaussian] = [64, 158, 245]
    rgb[gaussian & ~reference] = [244, 143, 76]
    Image.fromarray(rgb).save(directory / f"{stem}-comparison.png")
