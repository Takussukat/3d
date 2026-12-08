#!/usr/bin/env python3
"""Remplit les STL deja publies (peau creuse d'avant le 2026-12-07) et republie le dataset.

Pour chaque dataset `<user>/figurines-AAAA-MM-JJ` : telechargement, puis pour chaque figurine
`<slug>__figurine.stl` creuse : remplissage (solidify du kernel), allegement a 2,5 M triangles,
reparation (make_manifold), socle (add_base, meme diametre que la fiche), controle des parties
fragiles (carte, section Solidite de la fiche, index.json). Une figurine qui reste creuse apres
remplissage (murs en feuille : maison ouverte) est retiree du dataset. Nouvelle version du dataset.

  python outils/remplir_publies.py yassineblhr/figurines-2026-11-24 [...] --travail /chemin [--dry-run]

Necessite : kaggle, trimesh, scipy, fast-simplification, manifold3d, embreex, matplotlib.
"""
import argparse
import ast
import gc
import json
import pathlib
import re
import shutil
import subprocess
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
KERNEL_FUNCTIONS = ('solidify', 'rasterize_surface', 'surface_nets', 'mesh_adjacency', 'mesh_vertex_normals',
                    'blend_toward', 'mesh_stats', 'pair_half_edges', 'split_vertices', 'split_pinched_edges',
                    'make_manifold', 'close_small_holes', 'add_base')


def kernel_namespace():
    """Fonctions CPU du kernel, sans executer le reste de main.py."""
    import numpy as np
    tree = ast.parse((ROOT / 'kernel' / 'main.py').read_text(encoding='utf-8'))
    ns = dict(time=time, gc=gc, np=np)
    body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in KERNEL_FUNCTIONS]
    exec(compile(ast.Module(body, []), 'kernel', 'exec'), ns)
    return ns


def kaggle(*args, check=True):
    result = subprocess.run(['kaggle', *args], capture_output=True, text=True)
    if check and result.returncode != 0:
        raise RuntimeError(f'kaggle {" ".join(args)} : {result.stdout[-400:]} {result.stderr[-400:]}')
    return result.stdout + result.stderr


def fill(ns, stl, diameter, folder, log):
    """Remplit une figurine ; ecrit les deux STL. Renvoie un dict d'infos."""
    import numpy as np
    import trimesh
    import fast_simplification
    skin = trimesh.load_mesh(stl, process=True)
    hull = float(skin.convex_hull.volume)
    if abs(float(skin.volume)) >= 0.03 * hull:
        return dict(deja_plein=True)
    extents = skin.extents.copy()
    v, f, info = ns['solidify'](np.asarray(skin.vertices, np.float64), np.asarray(skin.faces, np.int64))
    del skin
    gc.collect()
    if len(f) > 2_500_000:
        v, f = fast_simplification.simplify(v.astype(np.float32), f.astype(np.int32), target_count=2_500_000)
    solid, repair = ns['make_manifold'](np.asarray(v, np.float64), np.asarray(f, np.int64))
    del v, f
    gc.collect()
    if solid.volume < 0:
        solid.invert()
    solid, holes = ns['close_small_holes'](solid)
    info.update(reparation=repair, trous=holes, volume_final_mm3=round(float(solid.volume), 1),
                volume_valide=bool(solid.is_volume),
                ecart_dimensions_mm=round(float(np.abs(solid.extents - extents).max()), 3))
    log(f'  rempli : {info}')
    if not solid.is_volume or info['ecart_dimensions_mm'] > 0.3:
        raise RuntimeError(f'remplissage non valide : {info}')
    solid.export(stl)
    if diameter:
        ns['BASE_STL'] = stl.with_name(stl.name.replace('__figurine.stl', '__figurine-socle.stl'))
        base = ns['add_base'](solid, diameter)
        info['socle'] = base
        if not base['ok']:
            ns['BASE_STL'].unlink(missing_ok=True)
            log(f'  socle non valide, retire : {base}')
    return info


def update_fiche(path, slug, mesh_stl, resume):
    import trimesh
    text = path.read_text(encoding='utf-8')
    mesh = trimesh.load_mesh(mesh_stl, process=True)
    text = re.sub(r'- Maillage : .*', f'- Maillage : {len(mesh.faces):,} triangles'.replace(',', ' ')
                  + f', étanche : {"oui" if mesh.is_watertight else "NON"}'
                  + f', volume de matière : {abs(mesh.volume) / 1000:.1f} cm³', text, count=1)
    text = re.sub(r'## Solidité \(contrôle des parties fragiles\)\n.*?(?=\n## )', '', text, flags=re.S)
    section = ('## Solidité (contrôle des parties fragiles)\n\n' + resume + '\n'
               f'Carte : `{slug}__fragilite.png` (orange : 0,5 à 0,8 mm ; rouge : moins de 0,5 mm).\n'
               'Fichiers STL remplis le 2026-12-08 : les versions précédentes étaient des coques creuses '
               'non imprimables.\n\n')
    text = text.replace('## Fichiers', section + '## Fichiers', 1)
    path.write_text(text, encoding='utf-8')


def process(ref, work, dry_run, log):
    folder = work / ref.split('/')[-1]
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    log(f'{ref} : telechargement')
    kaggle('datasets', 'download', ref, '-p', str(folder), '--unzip')
    kaggle('datasets', 'metadata', ref, '-p', str(folder))
    meta_path = folder / 'dataset-metadata.json'
    meta = json.loads(meta_path.read_text()).get('info', {})         # format de lecture -> format d'envoi
    meta_path.write_text(json.dumps(dict(id=ref, title=meta.get('title', ref.split('/')[-1]),
                                         subtitle=meta.get('subtitle', ''), description=meta.get('description', ''),
                                         licenses=meta.get('licenses') or [dict(name='other')]), ensure_ascii=False))
    index_path = folder / 'index.json'
    index = json.loads(index_path.read_text()) if index_path.is_file() else []
    changed, removed = [], []
    for stl in sorted(folder.glob('*__figurine.stl')):
        slug = stl.name.split('__')[0]
        fiche = folder / f'{slug}__fiche.md'
        text = fiche.read_text(encoding='utf-8') if fiche.is_file() else ''
        m = re.search(r'socle rond de ([0-9.]+) mm', text)
        diameter = float(m.group(1)) if m else (40.0 if (folder / f'{slug}__figurine-socle.stl').is_file() else 0)
        log(f'{slug} : socle {diameter:g} mm')
        started = time.time()
        # Un processus par figurine : la memoire (5 a 8 Go au pic) est rendue entre deux.
        result_path = folder / f'_{slug}.json'
        for phase in ('--une', '--controle'):           # remplissage puis controle, chacun a part
            run = subprocess.run([sys.executable, __file__, phase, str(stl), str(diameter), str(result_path)])
            if run.returncode != 0:
                break
        if run.returncode != 0 or not result_path.is_file():
            raise RuntimeError(f'{slug} : echec du remplissage (code {run.returncode})')
        result = json.loads(result_path.read_text())
        result_path.unlink()
        log(f"  solidite : {result['verdict']} ({time.time() - started:.0f} s)")
        if result['verdict'] == 'creux':
            for leftover in folder.glob(f'{slug}__*'):
                leftover.unlink()
            index = [item for item in index if item.get('slug') != slug]
            removed.append(slug)
            continue
        for item in index:
            if item.get('slug') == slug:
                item['fragilite'] = result['fragilite']
                item['rempli'] = not result['info'].get('deja_plein', False)
        rapport = result
        changed.append((slug, rapport['verdict']))
        gc.collect()
    index_path.write_text(json.dumps(index, indent=2, ensure_ascii=False))
    log(f'{ref} : {changed}, retirees {removed}')
    if not dry_run:
        out = kaggle('datasets', 'version', '-p', str(folder), '-m',
                     'STL remplis (les precedents etaient des coques creuses), controle des parties fragiles')
        log(f'{ref} : nouvelle version {out.strip()[-200:]}')
        shutil.rmtree(folder, ignore_errors=True)
    return changed, removed


def one(phase, stl, diameter, result_path):
    """Une figurine (processus a part) : remplissage, socle, controle, carte, fiche."""
    sys.path.insert(0, str(HERE))
    import epaisseur
    stl = pathlib.Path(stl)
    folder, slug = stl.parent, stl.name.split('__')[0]

    def log(message):
        print(time.strftime('%H:%M:%S'), message, flush=True)

    if phase == '--une':
        info = fill(kernel_namespace(), stl, float(diameter), folder, log)
        pathlib.Path(result_path).write_text(json.dumps(dict(info=info), default=str))
        return
    result = json.loads(pathlib.Path(result_path).read_text())
    main = folder / f'{slug}__figurine-socle.stl'
    main = main if main.is_file() else stl
    rapport = epaisseur.analyse(main)
    if rapport['verdict'] != 'creux':
        epaisseur.carte(rapport, folder / f'{slug}__fragilite.png', slug)
        fiche = folder / f'{slug}__fiche.md'
        if fiche.is_file():
            update_fiche(fiche, slug, main, epaisseur.resume(rapport))
    fragilite = {k: v for k, v in rapport.items() if not k.startswith('_') and k != 'stl'}
    result.update(verdict=rapport['verdict'], fragilite=fragilite)
    pathlib.Path(result_path).write_text(json.dumps(result, default=str, ensure_ascii=False))


def main():
    if len(sys.argv) == 5 and sys.argv[1] in ('--une', '--controle'):
        return one(*sys.argv[1:])
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('datasets', nargs='+')
    parser.add_argument('--travail', type=pathlib.Path, required=True)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    def log(message):
        print(time.strftime('%H:%M:%S'), message, flush=True)

    for ref in args.datasets:
        try:
            process(ref, args.travail, args.dry_run, log)
        except Exception as error:
            log(f'{ref} : ECHEC {error!r}'[:600])


if __name__ == '__main__':
    main()
