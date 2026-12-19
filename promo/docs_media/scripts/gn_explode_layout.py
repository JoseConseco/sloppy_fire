import bpy
ng = bpy.data.node_groups["TF Exploding Emitter"]
N = ng.nodes
X0, DX = 1300, 190
pos = {"Math.008": (0, -260), "Math.009": (1, -260), "Math.010": (2, -260), "Math.011": (3, -260), "Math.012": (4, -260),
       "Math.013": (0, -520), "Math.014": (0, -700), "Math.015": (1, -560), "Math.016": (2, -560),
       "Named Attribute.001": (3, -560),
       "Store Named Attribute.002": (2.2, 100), "Store Named Attribute.003": (3.5, 100), "Store Named Attribute.004": (4.8, 100)}
for k, (c, y) in pos.items():
    N[k].location_absolute = (X0 + c * DX, y)
N["Math.009"].label = "share burnt"; N["Math.010"].label = "1 - share"; N["Math.012"].label = "not below 0"
N["Math.013"].label = "after the blast"; N["Math.014"].label = "first 0.2 s"; N["Math.015"].label = "both"
N["Named Attribute.001"].label = "piece velocity"
go = next(n for n in N if n.type == "GROUP_OUTPUT"); go.location_absolute = (X0 + 6.2 * DX, 100)
print("LAY ok")
