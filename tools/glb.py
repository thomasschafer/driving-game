"""Write plain GLB files from numpy arrays, in three.js axes (x east or forward, y up, z = -y)."""
import json
import struct

import numpy as np

UP = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], "f4")


def write(path, nodes, materials):
    """nodes: [{name, translation?, parts: {material: {position, normal, uv?, uv1?, colour?, index}}}]; materials: {name: glTF material}."""
    blob, views, accessors, meshes, out_nodes = bytearray(), [], [], [], []
    names = list(materials)

    def accessor(array, kind, target, component, bounds=False):
        data = array.tobytes()
        blob.extend(b"\0" * (-len(blob) % 4))
        views.append(dict(buffer=0, byteOffset=len(blob), byteLength=len(data), target=target))
        blob.extend(data)
        acc = dict(bufferView=len(views) - 1, componentType=component, count=len(array), type=kind)
        if bounds:
            acc.update(min=array.min(0).tolist(), max=array.max(0).tolist())
        accessors.append(acc)
        return len(accessors) - 1

    for node in nodes:
        primitives = []
        for material, part in node["parts"].items():
            index = np.ascontiguousarray(part["index"], "u4").reshape(-1)
            if not len(index):
                continue
            attributes = dict(POSITION=accessor((part["position"] @ UP.T).astype("f4"), "VEC3", 34962, 5126, True),
                              NORMAL=accessor((part["normal"] @ UP.T).astype("f4"), "VEC3", 34962, 5126))
            for key, name, kind in (("uv", "TEXCOORD_0", "VEC2"), ("uv1", "TEXCOORD_1", "VEC2"), ("colour", "COLOR_0", "VEC4"), ("light", "COLOR_1", "VEC4")):
                if key in part:
                    attributes[name] = accessor(np.ascontiguousarray(part[key], "f4"), kind, 34962, 5126)
            primitives.append(dict(attributes=attributes, indices=accessor(index, "SCALAR", 34963, 5125), material=names.index(material)))
        meshes.append(dict(name=node["name"], primitives=primitives))
        entry = dict(name=node["name"], mesh=len(meshes) - 1)
        if "translation" in node:
            entry["translation"] = (UP @ np.array(node["translation"], "f4")).tolist()
        out_nodes.append(entry)
    doc = dict(asset=dict(version="2.0"), scene=0, scenes=[dict(nodes=list(range(len(out_nodes))))], nodes=out_nodes, meshes=meshes,
               materials=[dict(name=k, **materials[k]) for k in names], accessors=accessors, bufferViews=views, buffers=[dict(byteLength=len(blob))])
    text = json.dumps(doc, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 4)
    blob.extend(b"\0" * (-len(blob) % 4))
    with open(path, "wb") as f:
        f.write(struct.pack("<4sII", b"glTF", 2, 28 + len(text) + len(blob)) + struct.pack("<I4s", len(text), b"JSON") + text
                + struct.pack("<I4s", len(blob), b"BIN\0") + bytes(blob))
