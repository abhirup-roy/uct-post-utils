import pathlib
from typing import Callable, Optional
import numpy as np
import skimage
import stl


def _stack_bmps(
    bmp_dir: str | pathlib.Path, sort_function: Optional[Callable] = None
) -> np.ndarray:
    if isinstance(bmp_dir, str):
        bmp_dir = pathlib.Path(bmp_dir)

    if not sort_function:

        def key(x):
            return int(x.stem.split("_")[-1])
    else:
        if not callable(sort_function):
            raise ValueError("sort_function must be a callable function.")
        key = sort_function

    bmp_files = sorted(bmp_dir.glob("*.bmp"), key=key)
    if not bmp_files:
        raise ValueError(f"No BMP files found in directory: {bmp_dir}")

    # Load the first image to get dimensions
    first_image = skimage.io.imread(bmp_files[0])
    height, width = first_image.shape
    depth = len(bmp_files)

    # uint to hold 0 -- 255
    volume_data = np.zeros((depth, height, width), dtype=np.uint8)

    for i, fname in enumerate(bmp_files):
        img = skimage.io.imread(fname, as_gray=True)

        # Ensure the image is in uint8 format
        if img.dtype != np.uint8:
            img = (img * 255).astype(np.uint8)

        volume_data[i, :, :] = img

    volume_data[i, :, :] = img

    return volume_data


def _marching_cubes(
    volume_data: np.ndarray, threshold: float, spacing: tuple
) -> stl.mesh.Mesh:

    verts, faces, normals, values = skimage.measure.marching_cubes(
        volume_data, level=threshold, spacing=spacing
    )

    stl_mesh = stl.mesh.Mesh(np.zeros(faces.shape[0], dtype=stl.mesh.Mesh.dtype))

    stl_mesh.vectors[:] = verts[faces]

    return stl_mesh


def bmp2mesh(
    bmp_dir: str | pathlib.Path,
    threshold: float,
    spacing: Optional[tuple] = (1.0, 1.0, 1.0),
    sort_function: Optional[Callable] = None,
    save_path: Optional[str | pathlib.Path] = None,
) -> stl.mesh.Mesh:
    volume_data = _stack_bmps(bmp_dir, sort_function)
    mesh = _marching_cubes(volume_data, threshold, spacing)

    if save_path:
        mesh.save(save_path)

    return mesh


# def _get_batch_sizes(dir_: str | pathlib.Path) -> int:
#     if isinstance(dir_, str):
#         dir_ = pathlib.Path(dir_)
    
#     if not dir_.exists():
#         raise ValueError(f"Directory does not exist: {dir_}")
