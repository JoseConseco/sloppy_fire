import bpy
ng = bpy.data.node_groups["TF Exploding Emitter"]
fr = [n for n in ng.nodes if n.type == "FRAME"]
fr.sort(key=lambda f: f.label)
for f, (lab, col) in zip(fr, (("1. Pieces, each with a start velocity", (0.2, 0.24, 0.32)),
                              ("2. Simulation: the pieces fly and fall", (0.2, 0.28, 0.2)),
                              ("3. Sloppy Fire attributes", (0.32, 0.24, 0.17)))):
    f.label = lab; f.color = col; f.label_size = 24
for n in ng.nodes:
    if n.type == "GROUP_OUTPUT" or (n.parent is not None and n.parent.label.startswith("3.")):
        n.location_absolute = (n.location_absolute[0] + 250, n.location_absolute[1]) if hasattr(n, "location_absolute") else n.location
print("FR2", [f.label for f in fr], hasattr(ng.nodes[0], "location_absolute"))
