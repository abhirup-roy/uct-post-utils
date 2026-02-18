import pathlib
import tempfile
from typing import Callable, Optional
import numpy as np
import skimage
import stl
from tqdm import tqdm  # Add tqdm import


def _stack_bmps(
    bmp_dir: str | pathlib.Path, sort_function: Optional[Callable] = None, step_size: Optional[int] = None, chunk_size: Optional[int] = None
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


    backing_file = tempfile.NamedTemporaryFile(dir=bmp_dir, suffix=".volume_cache")

    volume_data = np.memmap(
        backing_file.name, dtype=np.uint8, mode="w+", shape=(depth, height, width)
    )

    volume_data._backing_file = backing_file

    # Wrap the file loading loop with tqdm
    for i, fname in enumerate(tqdm(bmp_files, desc="Stacking BMPs")):
        img = skimage.io.imread(fname, as_gray=True)

        # Ensure the image is in uint8 format
        if img.dtype != np.uint8:
            img = (img * 255).astype(np.uint8)

        volume_data[i, :, :] = img

        # Periodically flush changes to disk to keep RAM usage low
        if i % 10 == 0:
            volume_data.flush()

    return volume_data



def _process_chunk(
    volume_chunk: np.ndarray,
    threshold: float,
    spacing: tuple,
    offset: tuple,
    step_size: int = 1,
) -> Optional[stl.mesh.Mesh]:
    """
    Process a single chunk of the volume and return a mesh positioned correctly in global space.
    """
    # If the chunk is entirely empty or entirely full, no surface exists
    if np.all(volume_chunk < threshold) or np.all(volume_chunk > threshold):
        return None

    try:
        verts, faces, _, _ = skimage.measure.marching_cubes(
            volume_chunk, level=threshold, spacing=spacing, step_size=step_size
        )
    except (RuntimeError, ValueError):
        # Can happen if chunk is empty or weird edge cases
        return None

    # Adjust vertices by the global offset of this chunk
    # offset is in voxels, spacing is in units/voxel
    # The verts returned by skimage are already scaled by spacing
    
    # We need to add the physical offset (index * spacing)
    physical_offset = np.array(offset) * np.array(spacing)
    verts += physical_offset

    # Create the mesh object
    data = np.zeros(faces.shape[0], dtype=stl.mesh.Mesh.dtype)
    chunk_mesh = stl.mesh.Mesh(data, remove_empty_areas=False)
    chunk_mesh.vectors[:] = verts[faces]

    return chunk_mesh


def bmp2mesh(
    bmp_dir: str | pathlib.Path,
    threshold: float,
    save_path: Optional[str | pathlib.Path] = None, # Fixed types mismatch
    spacing: tuple = (1.0, 1.0, 1.0),               # Fixed types mismatch
    sort_function: Optional[Callable] = None,
    step_size: Optional[int] = None,
    chunk_size: Optional[int] = None,
) -> None:
    """
    Convert a directory of BMP images to an STL mesh by processing in chunks.

    :param step_size: Step size in voxels. If None, estimated based on XY resolution.
                      (1 for <2000px, 2 for larger).
    :param chunk_size: Number of Z-slices to process at once. If None, estimated based 
                       on XY resolution to keep chunk memory ~100MB.
    :param save_path: Path to save the final STL file. Required.
    """
    if not save_path:
        raise ValueError("save_path is required for chunked processing to avoid OOM.")
        
    save_path = pathlib.Path(save_path)

    volume_data = _stack_bmps(bmp_dir, sort_function)
    
    depth, height, width = volume_data.shape
    

    step_size = 1 if step_size is None else step_size

    if chunk_size is None:
        pixels_per_slice = height * width
        target_voxels = 100 * 1024 * 1024  # 100 million voxels ~ 100MB
        
        calculated_size = max(1, target_voxels // pixels_per_slice)
        chunk_size = min(500, max(10, calculated_size))
        print(f"Auto-calculated chunk_size={chunk_size} slices based on resolution.")
        
    meshes = []
    overlap = step_size 
    
    print(f"Processing volume {depth}x{height}x{width} (step={step_size})...")

    # Use a tqdm bar for the chunk processing loop
    # We calculate the total iterations based on depth and chunk_size
    with tqdm(total=depth, desc="Processing chunks", unit="slice") as pbar:
        z_start = 0
        while z_start < depth:
            z_end = min(z_start + chunk_size, depth)
            
            # We need to read slightly past z_end to get the overlap layer
            # unless we are at the very end of the volume
            read_z_end = min(z_end + overlap, depth)
            
            # Actual data slice logic...
            # Note: We must slice using indices relative to the FULL volume.
            chunk_data = volume_data[z_start:read_z_end, :, :]
            offset = (z_start, 0, 0)
            
            chunk_mesh = _process_chunk(
                chunk_data, 
                threshold, 
                spacing, 
                offset=offset, # Pass offset explicitly
                step_size=step_size
            )
            
            if chunk_mesh and chunk_mesh.data.size > 0:
                meshes.append(chunk_mesh)
            
            # Update progress bar by the actual amount processed (minus overlap handling)
            pbar.update(z_end - z_start)
            z_start += chunk_size
            
    if not meshes:
        print("No surface generated (threshold might be too high/low).")
        return

    print("Combining meshes...")
    total_faces = sum(len(m.data) for m in meshes)
    combined_data = np.zeros(total_faces, dtype=stl.mesh.Mesh.dtype)
    combined_mesh = stl.mesh.Mesh(combined_data, remove_empty_areas=False)
    
    current_idx = 0
    # Add a tqdm bar for the combination step too, as it can be slow for huge files
    for m in tqdm(meshes, desc="Merging meshes"):
        faces_count = len(m.data)
        combined_mesh.data[current_idx : current_idx + faces_count] = m.data
        current_idx += faces_count
        # clear memory eagerly
        m.data = np.array([], dtype=stl.mesh.Mesh.dtype) 

    # Clean up meshes list to free pointers
    meshes.clear()

    print(f"Saving combined mesh to {save_path}...")
    combined_mesh.save(str(save_path))
    print("Done.")
