import os
import warnings
import textwrap
import psutil
import subprocess as sub
import pathlib
from typing import Optional
import numpy as np
import pyvista as pv
from tqdm import trange

def _read_lstl(file_path: str | pathlib.Path) -> np.memmap:


    if isinstance(file_path, str):
        file_path = pathlib.Path(file_path)
    elif isinstance(file_path, pathlib.Path):
        pass
    else:
        raise ValueError("file_path must be a string or pathlib.Path object.")
    
    if not file_path.is_file():
        raise FileNotFoundError(f"File not found: {file_path}")
    elif file_path.suffix.lower() != ".stl":
        raise ValueError(f"Invalid file type: {file_path.suffix}. Expected .stl")
    

    fsize = os.path.getsize(file_path)
    total_mem = psutil.virtual_memory().total

    if fsize < total_mem:
        warnings.warn(textwrap.fill(
            f"The file size ({fsize} bytes) is smaller than the available system memory ({total_mem} bytes). "
            "Consider using an in-memory approach for faster access if you have enough RAM. "
        ))

    # headers are 80B
    # n_triangles are 4B
    # each facet is 50B

    n_faces = (fsize - 84) // 50

    facet_dtypes = np.dtype([
        ('normal', 'f4', (3,)),
        ('vertices', 'f4', (3,3)),
        ('attr_byte_count', 'u2')
    ])

    mm = np.memmap(file_path, dtype=facet_dtypes, mode='r', offset=84, shape=(n_faces,))

    return mm


def _mmap2pv(mm: np.memmap, n_blocks: int) -> pv.MultiBlock:
    
    blocks = pv.MultiBlock()
    chunk_size = len(mm) // n_blocks
    # Extract Z coordinate of first vertex of every triangle for sorting
    z_coords = mm['vertices'][:, 0, 2]
    sorted_indices = np.argsort(z_coords)

    for i in trange(n_blocks, desc="Processing STL blocks"):
        start = i * chunk_size
        end = (i + 1) * chunk_size if i < n_blocks - 1 else len(mm)

        idx_chunk = sorted_indices[start:end]
        subset = mm[idx_chunk]
        n_tris = len(subset)

        verts_reshaped = subset['vertices'].reshape(-1, 3)
        faces = np.empty((n_tris, 4), dtype=np.int64)
        faces[:, 0] = 3
        faces[:, 1:] = np.arange(n_tris * 3).reshape(-1, 3)

        block_mesh = pv.PolyData(verts_reshaped, faces.ravel())
        blocks.append(block_mesh)
    
    return blocks

def _get_gpu_vram() -> int:
    try:
        command = "nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits"
        free_ram_mb = int(sub.check_output(command.split()).decode().strip())
        return free_ram_mb * 1024 * 1024
    except:
        return None


def _get_opt_blocks(filepath: str | pathlib.Path) -> int:
    fsize = os.path.getsize(filepath)
    n_faces = (fsize - 84) // 50

    ram_avail = psutil.virtual_memory().available
    vram_avail = _get_gpu_vram()

    est_bytes_tri = 300  # very conservative estimate
    total_est_mem = n_faces * est_bytes_tri
    limit = ram_avail * 0.75  # use 75% of available RAM for safety
    if vram_avail:
        limit = min(limit, vram_avail * 0.5)  # use 50% of available VRAM if detected for smooth rendering
    
    n_blocks = int(np.ceil(total_est_mem / limit))
    n_blocks = max(1, min(n_blocks, 100))  # cap between 1 and 100 blocks for sanity

    print(f"Auto-calculated optimal blocks: {n_blocks}")

    return n_blocks



def load_lstl(file_path: str | pathlib.Path, n_blocks: Optional[int] = None) -> pv.MultiBlock:
    
    if not n_blocks:
        n_blocks = _get_opt_blocks(file_path)

    mm = _read_lstl(file_path)
    blocks = _mmap2pv(mm, n_blocks)

    return blocks

