"""Convert generated SAM3D NPZ meshes into textured SAPIEN visual assets."""

from pathlib import Path
import shutil

import numpy as np


def convert_npz(npz_path, output_dir):
    """Write OBJ/MTL plus texture, returning OBJ path and collision bounds.

    NPZ vertices are already in metres and scale-baked by the asset builder.
    """
    source = Path(npz_path)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    target = output / f"{source.stem}.obj"
    data = np.load(source)
    vertices = data["verts"]
    faces = data["faces"]
    uvs = data["uvs"]
    texture_source = Path(str(data["tex"])) if "tex" in data and str(data["tex"]) else None
    texture = output / f"{source.stem}_albedo.png"
    # NPZ 에 적힌 절대 경로는 결과 폴더를 옮기면 끊긴다. 빌더는 텍스처를 NPZ 옆에도 둔다.
    if not (texture_source and texture_source.is_file()):
        beside = source.with_name(f"{source.stem}_albedo.png")
        texture_source = beside if beside.is_file() else None
    if texture_source and texture_source.is_file():
        shutil.copy2(texture_source, texture)
    else:
        texture = None

    mtl = output / f"{source.stem}.mtl"
    if texture:
        mtl.write_text(f"newmtl material0\nKd 1 1 1\nmap_Kd {texture.name}\n")
    with target.open("w") as stream:
        if texture:
            stream.write(f"mtllib {mtl.name}\nusemtl material0\n")
        for v in vertices:
            stream.write(f"v {v[0]:.8f} {v[1]:.8f} {v[2]:.8f}\n")
        if texture and len(uvs) == len(vertices):
            for uv in uvs:
                stream.write(f"vt {uv[0]:.8f} {uv[1]:.8f}\n")
            for f in faces + 1:
                stream.write(f"f {f[0]}/{f[0]} {f[1]}/{f[1]} {f[2]}/{f[2]}\n")
        else:
            for f in faces + 1:
                stream.write(f"f {f[0]} {f[1]} {f[2]}\n")
    bounds = np.stack([vertices.min(0), vertices.max(0)])
    return target, bounds
