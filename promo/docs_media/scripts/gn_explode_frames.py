import bpy
ng = bpy.data.node_groups["TF Exploding Emitter"]
N = ng.nodes
spec = (("1. Split the sphere into pieces, each with a start velocity", (0.25, 0.35, 0.55), lambda x: x < -600),
        ("2. Simulation zone: after Delay the pieces fly, fall and stop on the floor", (0.3, 0.45, 0.3), lambda x: -600 <= x < 1000),
        ("3. Sloppy Fire attributes: tf_fuel burns out, tf_velocity, tf_particles burst", (0.55, 0.35, 0.2), lambda x: x >= 1000))
nodes = [n for n in N if n.type not in ("FRAME", "GROUP_INPUT", "GROUP_OUTPUT")]
for label, col, test in spec:
    fr = N.new("NodeFrame"); fr.label = label; fr.label_size = 28; fr.use_custom_color = True; fr.color = col; fr.shrink = True
    for n in nodes:
        if test(n.location.x):
            loc = n.location.copy(); n.parent = fr; n.location = loc
print("FR", len([n for n in N if n.type == "FRAME"]))
