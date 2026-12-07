#!/usr/bin/env python3
"""Controle des parties fragiles d'un STL : ouverture morphologique sur une grille de voxels.
EXPERIMENTAL (2026-12-07) : pas encore integre a publier.py ; fausses alertes encore observees
(colonnes verticales sur le berger santon) en cours de correction.

Le maillage etanche est voxelise (~0,08 mm, rayons verticaux Embree) ; la matiere ou ne passe pas une
boule de 0,8 mm de diametre est plus fine que 0,8 mm (une mesure par rayons voyait du "fin" au bord de
toute forme). Les zones fines sont regroupees, mesurees et localisees, puis classees :
  - tres fragile : epaisseur < 0,5 mm (casse probable en resine, impossible en filament)
  - fragile      : 0,5 a 0,8 mm (a manipuler avec soin, supports soigneux)

  python outils/epaisseur.py figurine.stl [--carte carte.png] [--json rapport.json]

Necessite : trimesh, embreex (pip install embreex), scipy, matplotlib (pour la carte).
"""
import argparse
import json
import pathlib

TRES_FRAGILE, FRAGILE = 0.5, 0.8          # mm
DEPASSEMENT = 0.4                         # mm : une partie fine plus courte n'est pas fragile


def voxeliser(mesh, pitch):
    """Grille booleenne de l'interieur du maillage : un rayon vertical par colonne (Embree, toutes les
    intersections) et nombre d'enroulement (+1 en entrant, -1 en sortant) plutot que la parite, qui
    s'inverse quand Embree rate un triangle pres d'une arete. Une colonne dont le compte ne revient
    pas a zero est reprise de ses voisines."""
    import numpy as np
    from trimesh.ray.ray_pyembree import RayMeshIntersector
    low, high = mesh.bounds
    low = low - 2 * pitch
    shape = np.ceil((high + 2 * pitch - low) / pitch).astype(int)
    xs = low[0] + (np.arange(shape[0]) + 0.5) * pitch
    ys = low[1] + (np.arange(shape[1]) + 0.5) * pitch
    gx, gy = np.meshgrid(xs, ys, indexing='ij')
    origins = np.c_[gx.ravel(), gy.ravel(), np.full(gx.size, low[2] - pitch)]
    loc, ray, tri = RayMeshIntersector(mesh).intersects_location(
        origins, np.tile([0.0, 0, 1], (len(origins), 1)), multiple_hits=True)
    nz = mesh.face_normals[tri, 2]
    keep = np.abs(nz) > 1e-6                                          # faces verticales : rasantes
    ray, z, step = ray[keep], loc[keep, 2], np.where(nz[keep] < 0, 1, -1)
    order = np.lexsort((z, ray))
    ray, z, step = ray[order], z[order], step[order]
    # meme rayon, meme sens, meme hauteur : un seul passage compte (arete partagee)
    dup = np.r_[False, (np.diff(ray) == 0) & (np.diff(z) < pitch * 1e-3) & (step[1:] == step[:-1])]
    ray, z, step = ray[~dup], z[~dup], step[~dup]
    grid = np.zeros(shape, dtype=bool)
    bad = np.zeros(shape[:2], dtype=bool)
    starts = np.r_[0, np.flatnonzero(np.diff(ray)) + 1]
    for a, b in zip(starts, np.r_[starts[1:], len(ray)]):
        i, j = np.unravel_index(ray[a], shape[:2])
        wind = np.cumsum(step[a:b])
        if wind[-1] != 0 or wind.min() < 0:
            bad[i, j] = True
            continue
        hz = z[a:b]
        for k in np.flatnonzero((wind > 0) & np.r_[True, wind[:-1] <= 0]):   # entrees dans la matiere
            out = k + np.argmax(wind[k:] <= 0)
            k0 = int(np.ceil((hz[k] - low[2]) / pitch - 0.5))
            k1 = int(np.floor((hz[out] - low[2]) / pitch - 0.5))
            if k1 >= k0:
                grid[i, j, k0:k1 + 1] = True
    for i, j in np.argwhere(bad):                                     # colonnes douteuses
        near = [grid[x, y] for x, y in ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1))
                if 0 <= x < shape[0] and 0 <= y < shape[1] and not bad[x, y]]
        if near:
            grid[i, j] = np.sum(near, axis=0) * 2 > len(near)
    return grid, low


def analyse(stl, samples=60000, seed=0, max_cells=700):
    """Ouverture morphologique : la matiere ou ne passe pas une boule de FRAGILE mm de diametre est
    plus fine que FRAGILE. Les zones fines sont regroupees, mesurees (epaisseur = 2 x rayon de la plus
    grande boule inscrite) et localisees."""
    import numpy as np
    import trimesh
    from scipy import ndimage

    mesh = trimesh.load_mesh(stl, process=True)
    pitch = max(0.08, float(mesh.extents.max()) / max_cells)
    grid, low = voxeliser(mesh, pitch)
    # rayon de boule inscrite (centre du voxel -> paroi : la paroi passe a mi-chemin du voxel vide)
    inside = (ndimage.distance_transform_edt(grid).astype(np.float32) - 0.5) * pitch
    radius = FRAGILE / 2
    centres = inside >= radius
    # Distance a la matiere "epaisse" (ouverte) : dilater par une boule de rayon r retranche r a la
    # distance. Un coin vif d'une partie epaisse laisse une lamelle qui depasse d'a peine 0,17 mm
    # (angle droit) ; une vraie partie fine depasse de plus de DEPASSEMENT mm.
    if centres.any():
        depth = ndimage.distance_transform_edt(~centres).astype(np.float32) * pitch - radius
    else:
        depth = np.full(grid.shape, np.inf, np.float32)
    del centres
    thin = grid & (depth > 0)
    labels, count = ndimage.label(thin, structure=np.ones((3, 3, 3)))
    zones, keep = [], np.zeros(count + 1, bool)
    size = mesh.extents
    if count:
        index = np.arange(1, count + 1)
        voxels = ndimage.sum(np.ones_like(labels, dtype=np.int32), labels, index)
        half = ndimage.maximum(inside, labels, index)                 # demi-epaisseur max de la zone
        reach = ndimage.maximum(depth, labels, index)                 # depassement hors matiere epaisse
        for lab, n, h, d in zip(index, voxels, half, reach):
            volume = n * pitch ** 3
            if d < DEPASSEMENT or volume < 0.05:                       # coin vif, grain isole
                continue
            keep[lab] = True
            pos = (np.argwhere(labels == lab) + 0.5) * pitch + low
            centre = pos.mean(axis=0)
            rel = (centre - mesh.bounds[0]) / np.maximum(size, 1e-9)
            epaisseur = 2 * float(h)
            zones.append(dict(
                niveau='très fragile' if epaisseur < TRES_FRAGILE else 'fragile',
                epaisseur_max_mm=round(epaisseur, 2), longueur_mm=round(float(d), 1),
                volume_mm3=round(float(volume), 2),
                centre_mm=[round(float(c), 1) for c in centre],
                hauteur_mm=[round(float(pos[:, 2].min()), 1), round(float(pos[:, 2].max()), 1)],
                endroit=_endroit(rel)))
        zones.sort(key=lambda z: (z['niveau'] != 'très fragile', -z['volume_mm3']))
    thin_kept = keep[labels]
    thin_volume = float(thin_kept.sum() * pitch ** 3)
    total_volume = float(grid.sum() * pitch ** 3)
    very = sum(1 for z in zones if z['niveau'] == 'très fragile')
    verdict = ('solide' if not zones else
               'fragile' if very or thin_volume > 0.02 * total_volume else 'à surveiller')
    points, _ = trimesh.sample.sample_surface(mesh, samples, seed=seed)
    thin_points = (np.argwhere(thin_kept) + 0.5) * pitch + low
    thin_half = inside[thin_kept]
    return dict(stl=str(stl), pas_mm=round(pitch, 3), volume_mm3=round(total_volume, 1),
                volume_fin_mm3=round(thin_volume, 2), part_fine=round(thin_volume / max(total_volume, 1e-9), 4),
                verdict=verdict, seuils_mm=dict(tres_fragile=TRES_FRAGILE, fragile=FRAGILE), zones=zones,
                _points=points, _thin=thin_points, _thin_thickness=2 * thin_half)


def _endroit(rel):
    """Position lisible d'une zone (rel : coordonnees relatives 0-1 dans la boite englobante ;
    la figurine regarde vers -Y, donc sa gauche est vers +X)."""
    hauteur = 'en haut' if rel[2] > 0.7 else 'au milieu' if rel[2] > 0.3 else 'en bas'
    cote = 'à gauche' if rel[0] > 0.62 else 'à droite' if rel[0] < 0.38 else 'au centre'
    face = 'devant' if rel[1] < 0.35 else 'derrière' if rel[1] > 0.65 else ''
    return ' '.join(x for x in (hauteur, cote, face) if x)


def carte(rapport, png, titre=''):
    """Image face + profil : surface en gris, matiere fragile en orange, tres fragile en rouge."""
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    p, q, t = rapport['_points'], rapport['_thin'], rapport['_thin_thickness']
    fig, axes = plt.subplots(1, 2, figsize=(10, 6.5))
    for ax, (i, depth, sign, nom) in zip(axes, ((0, 1, -1, 'Face'), (1, 0, 1, 'Profil'))):
        order = np.argsort(sign * p[:, depth])
        ax.scatter(p[order, i], p[order, 2], s=0.3, c='#b9bcb8', linewidths=0)
        for mask, colour, label in ((t >= TRES_FRAGILE, '#f39c12', 'fragile (0,5 - 0,8 mm)'),
                                    (t < TRES_FRAGILE, '#d62728', 'très fragile (< 0,5 mm)')):
            ax.scatter(q[mask, i], q[mask, 2], s=1.5, c=colour, linewidths=0, label=label)
        ax.set_aspect('equal'); ax.set_title(nom); ax.set_xlabel('mm'); ax.set_ylabel('hauteur (mm)')
    axes[0].legend(loc='lower left', fontsize=8, markerscale=5, frameon=True)
    fig.suptitle(f"{titre or 'Parties fragiles'} : {rapport['verdict']}", fontsize=12)
    fig.tight_layout()
    fig.savefig(png, dpi=110)
    plt.close(fig)


def resume(rapport, limite=4):
    """Texte francais pour la fiche produit."""
    if rapport['verdict'] == 'solide':
        return ("Aucune partie de moins de 0,8 mm d'épaisseur détectée : la figurine est robuste à "
                "l'impression.")
    lignes = []
    for z in rapport['zones'][:limite]:
        lignes.append(f"- {z['niveau']} {z['endroit']} (hauteur {z['hauteur_mm'][0]:g} à {z['hauteur_mm'][1]:g} mm) : "
                      f"{z['epaisseur_max_mm']:g} mm d'épaisseur au plus, {z['volume_mm3']:g} mm³")
    reste = len(rapport['zones']) - limite
    if reste > 0:
        lignes.append(f'- et {reste} petite(s) zone(s) de plus (voir la carte de fragilité)')
    conseil = ('Conseil : imprimer en résine, figurine inclinée, avec des supports sous ces zones ; '
               'retirer les supports délicatement.')
    return '\n'.join([f"Verdict : {rapport['verdict']} ({rapport['part_fine'] * 100:.1f} % du volume "
                      f"fait moins de 0,8 mm d'épaisseur).", *lignes, conseil])


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('stl', type=pathlib.Path)
    parser.add_argument('--carte', type=pathlib.Path)
    parser.add_argument('--json', type=pathlib.Path)
    parser.add_argument('--echantillons', type=int, default=60000)
    args = parser.parse_args()
    rapport = analyse(args.stl, args.echantillons)
    if args.carte:
        carte(rapport, args.carte, args.stl.stem)
    public = {k: v for k, v in rapport.items() if not k.startswith('_')}
    if args.json:
        args.json.write_text(json.dumps(public, indent=2, ensure_ascii=False))
    print(resume(rapport))


if __name__ == '__main__':
    main()
