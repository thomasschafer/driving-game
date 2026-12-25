"""Render out/car.npz with Cycles from fixed viewpoints: preview.py OUT.png [view,view...] [width] [samples]."""
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

ROOT = Path(__file__).resolve().parents[2]
MATERIALS = {  # base colour, metallic, roughness, clearcoat, emission strength
    "paint": ((.030, .058, .120), .55, .34, 1, 0), "gloss": ((.004, .004, .005), 0, .06, 1, 0), "trim": ((.012, .012, .013), 0, .6, 0, 0),
    "wiper": ((.004, .004, .004), 0, .8, 0, 0), "satin": ((.012, .012, .013), 0, .32, 0, 0), "brake_glow": ((.10, .004, .004), 0, .2, 1, 0), "chrome": ((.75, .76, .78), 1, .12, 0, 0), "glass": None, "glass_dark": None, "lamp_dark": ((.010, .009, .010), 0, .08, 1, 0),
    "tail_glow": ((.85, .0, .0), 0, .3, 1, .8), "head_glow": ((1, .97, .92), 0, .3, 1, 5), "reflector": ((.25, .004, .004), 0, .15, 1, 0),
    "gap": ((.002, .002, .002), 0, .9, 0, 0), "mirror": ((.8, .8, .8), 1, .02, 0, 0), "lining": ((.05, .05, .052), 0, .9, 0, 0),
    "cloth": ((.10, .10, .105), 0, .8, 0, 0), "plate_rear": ((.80, .56, .02), 0, .4, 0, 0), "plate_front": ((.8, .8, .78), 0, .4, 0, 0),
    "tyre": ((.012, .012, .012), 0, .72, 0, 0), "rim_black": ((.006, .006, .007), 0, .16, 1, 0), "rim_bright": ((.62, .63, .65), 1, .24, 0, 0),
    "lens": None, "indicator": ((.05, .048, .045), 0, .16, 1, 0), "reverse": ((.10, .10, .11), 0, .16, 1, 0), "screen": ((.004, .005, .007), 0, .12, 0, 0), "blade": ((.62, .63, .65), 1, .24, 0, 0),
    "plate_text": ((.004, .004, .004), 0, .5, 0, 0), "disc": ((.25, .25, .26), 1, .38, 0, 0),
}
VIEWS = {
    "press": ((-14.5, 0, 1.15), (0, 0, .86), 160),  # camera position, target, focal length
    "rear": ((-8.4, .15, 1.25), (0, 0, .88), 75), "rear34": ((-6.6, 3.7, 1.75), (-.35, .1, .78), 58), "front34": ((6.3, 4.1, 1.75), (.3, .1, .75), 58),
    "side": ((-.1, 17, 1.0), (-.1, 0, .86), 105), "front": ((8.4, 0, 1.3), (0, 0, .85), 75), "chase": ((-7.4, .0, 2.35), (0, 0, 1.0), 42),
    "tail": ((-5.4, 1.5, 1.35), (-2.4, .35, 1.02), 75),
}


def material(name):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    if MATERIALS[name] is None:
        tint = {"glass_dark": .16, "glass": .55, "lens": .85}[name]
        mix, clear, gloss = (m.node_tree.nodes.new(n) for n in ("ShaderNodeMixShader", "ShaderNodeBsdfTransparent", "ShaderNodeBsdfGlossy"))
        fresnel = m.node_tree.nodes.new("ShaderNodeFresnel")
        fresnel.inputs[0].default_value, gloss.inputs["Roughness"].default_value = 1.5, .01
        clear.inputs[0].default_value = (tint, tint, tint * 1.04, 1)
        links = m.node_tree.links
        links.new(fresnel.outputs[0], mix.inputs[0]), links.new(clear.outputs[0], mix.inputs[1]), links.new(gloss.outputs[0], mix.inputs[2])
        links.new(mix.outputs[0], m.node_tree.nodes["Material Output"].inputs[0])
        return m
    colour, metal, rough, coat, glow = MATERIALS[name]
    b.inputs["Base Color"].default_value = (*colour, 1)
    b.inputs["Metallic"].default_value, b.inputs["Roughness"].default_value = metal, rough
    b.inputs["Coat Weight"].default_value, b.inputs["Coat Roughness"].default_value = coat, .02
    b.inputs["Emission Color"].default_value, b.inputs["Emission Strength"].default_value = (*colour, 1), glow
    return m


def main():
    out, views = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else "rear,rear34,side,front34").split(",")
    width, samples = int(sys.argv[3]) if len(sys.argv) > 3 else 800, int(sys.argv[4]) if len(sys.argv) > 4 else 48
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    data = np.load(ROOT / "out" / "car.npz")
    mats = {}
    for key in [k for k in data.files if k.endswith("|t")]:
        group, label, _ = key.split("|")
        # These only stand in for other parts in the game.
        if group in ("shadow", "wheel_blur"):
            continue
        v, n, t = (data[f"{group}|{label}|{c}"] for c in "vnt")
        mesh = bpy.data.meshes.new(key)
        mesh.from_pydata(v.tolist(), [], t.tolist())
        mesh.shade_smooth()
        mesh.normals_split_custom_set_from_vertices(n.tolist())
        mats.setdefault(label, material(label))
        mesh.materials.append(mats[label])
        places = [(0, 0, 0, 0)] if group == "body" else [(sx * float(data["axle"]), sy * (float(data["track"]) / 2 - .01), float(data["wheel_z"]), sy) for sx in (1, -1) for sy in (1, -1)]
        for x, y, z, facing in places:
            o = bpy.data.objects.new(key, mesh)
            o.location, o.rotation_euler = (x, y, z), (0, 0, math.pi if facing < 0 and group == "wheel" else 0)
            if group == "hub":
                o.scale.y = facing
            scene.collection.objects.link(o)
    bpy.ops.mesh.primitive_plane_add(size=200)
    ground = bpy.data.materials.new("ground")
    ground.use_nodes = True
    ground.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (.16, .155, .15, 1)
    ground.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = .85
    bpy.context.object.data.materials.append(ground)
    world = bpy.data.worlds.new("w")
    scene.world = world
    world.use_nodes = True
    sky = world.node_tree.nodes.new("ShaderNodeTexSky")
    sky.sun_elevation, sky.sun_rotation, sky.sun_intensity = math.radians(38), math.radians(215), .5
    world.node_tree.links.new(sky.outputs[0], world.node_tree.nodes["Background"].inputs[0])
    world.node_tree.nodes["Background"].inputs[1].default_value = .10
    scene.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "METAL"
    prefs.get_devices()
    for d in prefs.devices:
        d.use = True
    scene.cycles.device, scene.cycles.samples, scene.cycles.use_denoising = "GPU", samples, True
    scene.view_settings.view_transform = "AgX"
    scene.render.resolution_x, scene.render.resolution_y = width, int(width * .62)
    camera = bpy.data.objects.new("c", bpy.data.cameras.new("c"))
    scene.collection.objects.link(camera)
    scene.camera = camera
    for view in views:
        position, target, focal = VIEWS[view]
        camera.location, camera.data.lens = position, focal
        camera.rotation_euler = (Vector(target) - Vector(position)).to_track_quat("-Z", "Y").to_euler()
        scene.render.filepath = str(Path(out).with_suffix("")) + f"_{view}.png"
        bpy.ops.render.render(write_still=True)


main()
