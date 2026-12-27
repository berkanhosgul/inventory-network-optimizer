"""Where should 1 to 5 warehouses stand? Exact p-median model on real store demand.
Demand shares come from real sales (results/city_demand.csv). Distances are straight lines between city centres."""
import math
from itertools import combinations

import numpy as np
import pandas as pd

CITIES = {  # Ecuador: latitude, longitude
    "Quito": (-0.18, -78.47), "Guayaquil": (-2.19, -79.89), "Cuenca": (-2.90, -79.00), "Santo Domingo": (-0.25, -79.17),
    "Ambato": (-1.25, -78.62), "Machala": (-3.26, -79.96), "Cayambe": (0.04, -78.15), "Manta": (-0.96, -80.71),
    "Latacunga": (-0.93, -78.62), "Esmeraldas": (0.96, -79.65), "Babahoyo": (-1.80, -79.53), "Daule": (-1.86, -79.98),
    "Loja": (-3.99, -79.20), "Libertad": (-2.23, -80.91), "Guaranda": (-1.59, -79.00), "El Carmen": (-0.27, -79.46),
    "Quevedo": (-1.03, -79.46), "Riobamba": (-1.67, -78.65), "Ibarra": (0.35, -78.12), "Puyo": (-1.49, -78.00),
    "Salinas": (-2.21, -80.96), "Playas": (-2.63, -80.39),
}


def km(a, b):
    (la1, lo1), (la2, lo2) = CITIES[a], CITIES[b]
    p1, p2, dl = math.radians(la1), math.radians(la2), math.radians(lo2 - lo1)
    return 6371 * math.acos(min(1, math.sin(p1) * math.sin(p2) + math.cos(p1) * math.cos(p2) * math.cos(dl)))


def best_sites(share, n):
    """share: demand share per city. Tries every set of n cities. Returns (sites, average km per unit, assignment)."""
    names = list(share.index)
    D = np.array([[km(a, b) for b in names] for a in names])
    w = share.values / share.values.sum()
    best = min(combinations(range(len(names)), n), key=lambda c: float(w @ D[:, c].min(axis=1)))
    near = D[:, best].argmin(axis=1)
    a = pd.DataFrame({"city": names, "share": w, "warehouse": [names[best[j]] for j in near], "km": D[:, best].min(axis=1)})
    return [names[i] for i in best], float((a["share"] * a["km"]).sum()), a


def options(share, most=5):
    rows, plans = [], {}
    for n in range(1, most + 1):
        s, d, plans[n] = best_sites(share, n)
        rows.append({"warehouses": n, "cities": ", ".join(s), "average km per unit": round(d, 1)})
    t = pd.DataFrame(rows)
    t["less distance than one, %"] = (100 * (1 - t["average km per unit"] / t["average km per unit"].iloc[0])).round(1)
    return t, plans
