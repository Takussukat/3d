"""STL Factory : texte ou image -> modele 3D STL repare (Kaggle, GPU T4).

Chaque etape tourne dans son propre processus pour liberer la memoire GPU :
  bootstrap : cree le venv, installe les dependances, enchaine les etapes
  image     : texte -> image de reference (SDXL) ; sautee si une image est fournie
  infer     : image -> maillage (TRELLIS.2, cascade 512 -> 1024) -> STL brut
  repair    : nettoyage CuMesh + controle de derive -> STL repare
"""
import faulthandler
import gc
import inspect
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import time
import traceback
import unicodedata

# Ligne remplacee par stl_factory.py au moment du push. Ne pas modifier le marqueur.
JOB = {}  # @@JOB@@

DEFAULTS = dict(
    mode='text',                 # 'text' ou 'image'
    prompt=None,                 # description de l'objet (anglais conseille)
    name=None,                   # nom des fichiers de sortie
    size_mm=100.0,               # plus grande dimension du STL
    seed=42,
    image_model='stabilityai/stable-diffusion-xl-base-1.0',
    image_steps=30,
    guidance=7.0,
    simplify_faces=None,         # plafond de triangles ; None = 3 M en 1024, 6 M en 1536
    project_back=0.9,            # recolle les sommets remailles sur la surface TRELLIS (0 = non)
    plein=True,                  # remplit la peau double du remeshing (sinon STL creux, ~0,01 mm de paroi)
    fermeture_mm=0.8,            # fentes plus etroites que 2 x fermeture bouchees (bords de manteau ouverts)
    interieur=True,              # remplit aussi l'interieur ouvert par un trou de la peau (bas de robe, tutu)
    epaisseur_min_mm=0.6,        # feuilles plus fines (voiles de tutu, bords de cape) epaissies a ~cette valeur (0 = non)
    nettete=3.0,                 # traits nets : accentue rainures et aretes de la forme, lisse les facettes (0 = non)
    details_image_mm=0.12,       # details fins de l'image de reference reportes sur la face visible (0 = non)
    debruitage=True,             # debruitage qui garde les aretes : grain, dents de scie, peau d'orange
    faces_finales=2_500_000,     # STL allege pour la vente (~125 Mo au lieu de ~290) ; 0 = tout garder
    relief_mm=0.0,               # > 0 : relief fin guide par la texture TRELLIS (amplitude max en mm)
    relief_gate=0.1,             # seuil doux du relief (0 = tout le grain, 0.3 = plaques lisses mais moins de detail)
    resolution=1024,             # 1024 ou 1536 (cascade 1536 : memes modeles, details plus fins)
    stop_after=None,             # 'image' : s'arrete apres reference.png (test SDXL)
    style='objet',               # 'objet' ou 'miniature' (voir STYLES)
    base_mm=None,                # diametre du socle rond ; None = valeur du style, 0 = sans socle
    variants=1,                  # > 1 : N images (graines seed, seed+1...) + planche, sans 3D
    argile=False,                # passe argile : reference regeneree en argile grise (meme forme, sans peinture)
    argile_force=0.75,           # force img2img de la passe argile (plus haut = moins de peinture, forme moins fidele)
    argile_controle=0.7,         # poids de la profondeur (ControlNet) qui tient la forme
    argile_essais=[],            # forces supplementaires, images gardees pour comparaison seulement
)
JOB = {**DEFAULTS, **JOB, **json.loads(os.environ.get('STL_JOB', '{}'))}


def slugify(text):
    text = unicodedata.normalize('NFKD', text or '').encode('ascii', 'ignore').decode()
    text = re.sub(r'[^a-z0-9]+', '-', text.lower()).strip('-')
    return text[:40].strip('-') or 'objet'


SLUG = slugify(JOB['name'] or JOB['prompt'])
SIZE = float(JOB['size_mm'])
SIZE_TAG = f'{SIZE:g}mm'
RESOLUTION = int(JOB['resolution'])
if RESOLUTION not in (1024, 1536):
    raise ValueError(f'resolution {RESOLUTION} : 1024 ou 1536 seulement')
# En 1536, TRELLIS produit ~15 M de triangles : un plafond de 3 M en jetait ~80 %.
MAX_FACES = int(JOB['simplify_faces'] or (6_000_000 if RESOLUTION == 1536 else 3_000_000))
REVISION = '75fbf0183001ed9876c8dbb35de6b68552ee08bd'
ENCODER_BYTES = 1212559808
CHUNK = 65536
BACKGROUND_MODEL = 'ZhengPeng7/BiRefNet'   # licence MIT, usage commercial autorise

ROOT = pathlib.Path('/kaggle/temp/stl-factory')
# Environnement Python du venv (source unique : installation en ligne et preparation hors ligne).
TORCH_PACKAGES = ['torch==2.6.0', 'torchvision==0.21.0', 'xformers==0.0.29.post3']
PIP_PACKAGES = [
    'transformers==4.57.1', 'accelerate', 'diffusers>=0.30,<0.36', 'pillow', 'opencv-python-headless',
    'easydict', 'tqdm', 'scipy', 'trimesh', 'safetensors', 'huggingface_hub<1', 'einops', 'timm',
    'plyfile', 'zstandard', 'imageio', 'imageio-ffmpeg', 'matplotlib', 'kornia', 'rtree',
    'pymeshfix==0.17.1', 'manifold3d',
    'git+https://github.com/EasternJournalist/utils3d.git@9a4eb15e4021b67b12c460c7057d642626897ec8']
# Modeles telecharges pour le mode hors ligne : depot -> fichiers utiles (motifs).
TRELLIS_REPO = 'microsoft/TRELLIS.2-4B'
TRELLIS_CKPTS = ['ss_flow_img_dit_1_3B_64_bf16', 'shape_dec_next_dc_f16c32_fp16',
                 'slat_flow_img2shape_dit_1_3B_512_bf16', 'slat_flow_img2shape_dit_1_3B_1024_bf16',
                 'slat_flow_imgshape2tex_dit_1_3B_1024_bf16', 'tex_dec_next_dc_f16c32_fp16']
OFFLINE_MODELS = {
    TRELLIS_REPO: ['pipeline.json'] + [f'ckpts/{c}.{e}' for c in TRELLIS_CKPTS for e in ('json', 'safetensors')],
    'microsoft/TRELLIS-image-large': [f'ckpts/ss_dec_conv3d_16l8_fp16.{e}' for e in ('json', 'safetensors')],
    'stabilityai/stable-diffusion-xl-base-1.0': [
        'model_index.json', 'scheduler/*', 'tokenizer/*', 'tokenizer_2/*', '*/config.json',
        'unet/diffusion_pytorch_model.fp16.safetensors', 'text_encoder/model.fp16.safetensors',
        'text_encoder_2/model.fp16.safetensors'],
    'madebyollin/sdxl-vae-fp16-fix': ['config.json', 'diffusion_pytorch_model.safetensors'],
    'ZhengPeng7/BiRefNet': ['*.json', '*.py', 'model.safetensors'],
}
ENV_TAR = next(pathlib.Path('/kaggle/input').rglob('stl-factory-env.tar'), None) \
    if pathlib.Path('/kaggle/input').is_dir() else None
MODELS_DIR = next((p.parent for p in pathlib.Path('/kaggle/input').rglob('offline-models.json')), None) \
    if pathlib.Path('/kaggle/input').is_dir() else None
LOCAL_MODELS = ROOT / 'models'             # copie locale des modeles hors ligne (voir copy_models)
if MODELS_DIR:
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')


def model_path(repo):
    """Dossier du modele en mode hors ligne (la copie locale si elle est complete, sinon l'entree
    Kaggle), sinon l'identifiant Hugging Face."""
    if MODELS_DIR:
        for base in (LOCAL_MODELS, MODELS_DIR):
            if (base / 'offline-models.json').is_file() and (base / repo).is_dir():
                return str(base / repo)
    return repo


def watch_loading(seconds=300):
    """Ecrit la pile de chaque thread dans le journal toutes les 5 min tant que le chargement dure
    (annule par faulthandler.cancel_dump_traceback_later) : si une etape cale, comme le mode hors
    ligne au chargement des modeles le 2026-11-24 (cause non trouvee), le journal montre ou."""
    faulthandler.dump_traceback_later(seconds, repeat=True)

OUT = pathlib.Path('/kaggle/working') / SLUG
OUT.mkdir(parents=True, exist_ok=True)
REFERENCE = OUT / 'reference.png'
RAW_STL = OUT / f'{SLUG}-{SIZE_TAG}.stl'
REPAIRED_STL = OUT / f'{SLUG}-repaired-{SIZE_TAG}.stl'

os.environ.update(ATTN_BACKEND='xformers', SPARSE_ATTN_BACKEND='xformers',
                  CUDA_VISIBLE_DEVICES='0', PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True',
                  HF_HOME=str(ROOT / 'hf'), PYTHONUNBUFFERED='1', OPENBLAS_NUM_THREADS='1')

# Suffixe et negatif ajoutes au prompt. Objectif : un objet unique, centre, entier, sur fond
# neutre (ce que TRELLIS.2 reconstruit le mieux). SDXL ne lit que 77 tokens (75 utiles) : le
# sujet vient en premier, et les suffixes sont courts (miniature : 31 tokens, il reste ~44 pour
# le sujet). Un depassement est signale dans status.json (prompt_tokens).
STYLES = dict(
    objet=dict(
        base_mm=0,
        suffix=(', single object, centered, full view, entire object visible, '
                'isolated on plain white background, soft studio lighting, '
                'detailed 3D sculpture, matte material'),
        negative=('multiple objects, cropped, cut off, out of frame, text, watermark, logo, '
                  'busy background, scenery, floor, harsh shadows, blurry, low quality, people')),
    # Figurine de jeu : sculpture grise (la forme se lit sans couleurs parasites), proportions
    # heroiques, details epais ; le negatif ecarte ce qui casse a l'impression (meches, fumee,
    # chaines) et le socle (on ajoute le notre).
    miniature=dict(
        base_mm=25,
        suffix=(', 32mm tabletop miniature, grey resin sculpt, bold silhouette, crisp engraved details, '
                'fine surface texture, full body, front view, centered, plain grey background, '
                'studio lighting'),
        negative=('base, pedestal, scenery, multiple figures, cropped, cut off feet, '
                  'thin loose hair strands, wispy fur, floating particles, smoke, fire, chains, '
                  'transparent, glowing, painted colors, photo, text, watermark, blurry, lowres, '
                  'deformed hands, extra limbs, extra arms, extra hands, harsh shadows')),
)
# Figurines de Noel : objets de decoration et de collection (pas de jeu), style mignon et stylise,
# sans neige qui tombe ni guirlandes lumineuses (inimprimables). Socle rond de 40 mm par defaut.
STYLES['noel'] = dict(
    base_mm=40,
    suffix=(', christmas collectible figurine, grey resin sculpt, charming stylized proportions, '
            'bold silhouette, crisp sculpted details, full body, front view, centered, '
            'plain grey background, studio lighting'),
    negative=('base, pedestal, scenery, multiple figures, cropped, cut off, thin loose strands, '
              'floating particles, snowfall, smoke, glowing lights, transparent, painted colors, photo, '
              'text, watermark, blurry, lowres, deformed hands, extra limbs, extra arms, extra hands, '
              'harsh shadows'))
# Essai du 2026-12-12 : la matiere en tete du prompt (SDXL pese plus les premiers mots) ; sur 120 variantes
# du style noel, 4 sur 10 seulement sortaient vraiment grises, et la peinture devient un faux relief
# (transfer_image_details : le clair fait une bosse, le fonce un creux).
STYLES['noel-gris'] = dict(
    STYLES['noel'], prefix='unpainted grey resin figurine of a ',
    suffix=(', christmas collectible, monochrome grey, charming stylized proportions, bold silhouette, '
            'crisp sculpted details, full body, front view, centered, plain grey background, studio lighting'),
    negative=STYLES['noel']['negative'] + ', colorful, red, green, gold')
if JOB['style'] not in STYLES:
    raise ValueError(f"style inconnu : {JOB['style']} (choix : {', '.join(STYLES)})")
STYLE = STYLES[JOB['style']]
BASE_MM = float(STYLE['base_mm'] if JOB['base_mm'] is None else JOB['base_mm'])
BASE_STL = OUT / f'{SLUG}-socle{BASE_MM:g}-{SIZE_TAG}.stl'


# --------------------------------------------------------------------------- utilitaires

def run(args, **kwargs):
    print('+', ' '.join(map(str, args)), flush=True)
    subprocess.run(list(map(str, args)), check=True, **kwargs)


def record(status, file='status.json', **kwargs):
    result = dict(status=status, job=JOB, slug=SLUG, resolution=RESOLUTION,
                  source_revision=REVISION, **kwargs)
    (OUT / file).write_text(json.dumps(result, indent=2, default=str))
    print(json.dumps(result, default=str), flush=True)


def encoder_folder():
    """Dossier de l'encodeur DINOv3, reconnu a la taille exacte de ses poids (les modeles hors
    ligne, comme BiRefNet, ont aussi un model.safetensors a cote d'un config.json)."""
    candidates = [p.parent for p in pathlib.Path('/kaggle/input').rglob('model.safetensors')
                  if (p.parent / 'config.json').is_file() and p.stat().st_size == ENCODER_BYTES]
    if len(candidates) != 1:
        raise RuntimeError(f'Attendu un seul encodeur DINOv3 de {ENCODER_BYTES} octets en entree, '
                           f'trouve {len(candidates)}')
    folder = candidates[0]
    return folder


# --------------------------------------------------------------------------- bootstrap

def install(with_trellis=True):
    """Prepare le venv Python 3.10 (et TRELLIS.2). Hors ligne : extrait l'archive preparee par le
    kernel <user>/stl-factory-env ; sinon installe depuis Internet. Renvoie (python, env)."""
    python = ROOT / 'venv/bin/python'
    env = dict(os.environ)
    repo = ROOT / 'TRELLIS.2'
    if ENV_TAR:
        record('installing_offline', env_tar=str(ENV_TAR), models=str(MODELS_DIR))
        started = time.monotonic()
        run(['tar', '-xPf', ENV_TAR])               # chemins absolus : venv, TRELLIS.2, Python uv
        print(f'Environnement extrait en {time.monotonic() - started:.0f} s', flush=True)
        built = json.loads((ROOT / 'env.json').read_text()) if (ROOT / 'env.json').is_file() else None
        if built is None:
            print('ATTENTION : archive sans env.json (avant le 2026-12-12), paquets non verifies', flush=True)
        elif built != env_fingerprint():
            raise RuntimeError('Environnement hors ligne perime (paquets ou revision TRELLIS.2 changes) : '
                               'relancer python stl_factory.py preparer-hors-ligne')
        copy_models(with_trellis)
    else:
        ROOT.mkdir(parents=True, exist_ok=True)
        run([sys.executable, '-m', 'pip', 'install', '-q', 'uv'])
        run([sys.executable, '-m', 'uv', 'venv', '--seed', '--python', '3.10', ROOT / 'venv'])
        run([python, '-m', 'pip', 'install', '-q', *TORCH_PACKAGES,
             '--index-url', 'https://download.pytorch.org/whl/cu124'])
        run([python, '-m', 'pip', 'install', '-q', *PIP_PACKAGES])
    if with_trellis:
        wheels = []
        for prefix in ('cumesh-', 'o_voxel-', 'flex_gemm-', 'nvdiffrast-'):
            matches = list(pathlib.Path('/kaggle/input').rglob(prefix + '*.whl'))
            if len(matches) != 1:
                raise RuntimeError(f'Attendu une seule wheel {prefix}, trouve {matches}')
            wheels.extend(matches)
        run([python, '-m', 'pip', 'install', '-q', '--no-deps', '--no-index', *wheels])
        if not repo.exists():
            run(['git', 'clone', 'https://github.com/microsoft/TRELLIS.2.git', repo])
        run(['git', 'checkout', '-q', REVISION], cwd=repo)
        env['PYTHONPATH'] = str(repo)
    return python, env


def copy_models(with_trellis=True):
    """Hors ligne : copie les modeles de l'entree Kaggle vers le disque local, comme le cache Hugging
    Face du mode en ligne. Les charger directement depuis /kaggle/input (fichiers projetes en memoire,
    relus a chaque travail du lot) etait la principale difference avec le mode en ligne quand le
    chargement calait (2026-11-24). Planches seules : SDXL et son VAE suffisent."""
    if not MODELS_DIR or not (MODELS_DIR / 'offline-models.json').is_file():
        return
    repos = [repo for repo in OFFLINE_MODELS if repo != 'microsoft/TRELLIS-image-large']  # sous TRELLIS.2-4B
    if not with_trellis:
        repos = [repo for repo in repos if repo in (JOB['image_model'], 'madebyollin/sdxl-vae-fp16-fix')]
    # Modeles de texture (3,5 Go) : seulement pour --relief.
    skip = () if float(JOB['relief_mm']) > 0 else ('slat_flow_imgshape2tex_', 'tex_dec_')
    record('copying_models', repos=repos, skipped=skip)
    shutil.rmtree(LOCAL_MODELS, ignore_errors=True)
    started, total = time.monotonic(), 0
    for repo in repos:
        if not (MODELS_DIR / repo).is_dir():
            continue
        for source in sorted(p for p in (MODELS_DIR / repo).rglob('*')
                             if p.is_file() and not p.name.startswith(skip)):
            target = LOCAL_MODELS / source.relative_to(MODELS_DIR)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
            total += target.stat().st_size
        print(f'Copie {repo} : {total / 1e9:.1f} Go en {time.monotonic() - started:.0f} s', flush=True)
    shutil.copyfile(MODELS_DIR / 'offline-models.json', LOCAL_MODELS / 'offline-models.json')  # copie complete
    seconds = max(time.monotonic() - started, 1e-3)
    record('models_copied', gb=round(total / 1e9, 2), seconds=round(seconds),
           mb_per_s=round(total / 1e6 / seconds))


def env_fingerprint():
    """Ce qui definit le venv : un mode hors ligne dont l'archive differe s'arrete (archive perimee)."""
    return dict(torch=TORCH_PACKAGES, pip=PIP_PACKAGES, revision=REVISION)


def prepare_env():
    """Kernel CPU avec Internet : construit le venv et TRELLIS.2, archive pour le mode hors ligne."""
    install(with_trellis=False)
    repo = ROOT / 'TRELLIS.2'
    run(['git', 'clone', 'https://github.com/microsoft/TRELLIS.2.git', repo])
    run(['git', 'checkout', '-q', REVISION], cwd=repo)
    uv_python = subprocess.run([sys.executable, '-m', 'uv', 'python', 'dir'], capture_output=True,
                               text=True, check=True).stdout.strip()
    (ROOT / 'env.json').write_text(json.dumps(env_fingerprint()))
    target = pathlib.Path('/kaggle/working/stl-factory-env.tar')
    run(['tar', '-cPf', target, ROOT / 'venv', repo, uv_python, ROOT / 'env.json'])
    check = subprocess.run([ROOT / 'venv/bin/python', '-c',
                            'import torch, diffusers, transformers, trimesh, manifold3d, utils3d; '
                            'print(torch.__version__, torch.version.cuda)'],
                           capture_output=True, text=True)
    record('env_ready', file='summary.json', tar_gb=round(target.stat().st_size / 1e9, 2),
           uv_python=uv_python, check=(check.stdout + check.stderr).strip()[-300:])


def prepare_models():
    """Kernel CPU avec Internet : telecharge les fichiers utiles des modeles (OFFLINE_MODELS).
    Le decodeur de structure (TRELLIS-image-large) est place sous le dossier TRELLIS.2, la ou
    Pipeline.from_pretrained le cherche en local (chemin relatif de pipeline.json)."""
    from huggingface_hub import snapshot_download
    base = pathlib.Path('/kaggle/working/models')
    sizes = {}
    for repo, patterns in OFFLINE_MODELS.items():
        target = base / repo
        if repo == 'microsoft/TRELLIS-image-large':
            target = base / TRELLIS_REPO / repo
        snapshot_download(repo, allow_patterns=patterns, local_dir=target)
        shutil.rmtree(target / '.cache', ignore_errors=True)
        sizes[repo] = round(sum(f.stat().st_size for f in target.rglob('*') if f.is_file()) / 1e9, 2)
        print(repo, sizes[repo], 'Go', flush=True)
    (base / 'offline-models.json').write_text(json.dumps(dict(sizes_gb=sizes, files=OFFLINE_MODELS), indent=2))
    record('models_ready', file='summary.json', sizes_gb=sizes, total_gb=round(sum(sizes.values()), 2))


def batch_jobs():
    """Travaux a enchainer : JOB['batch'] (liste de travaux partiels) ou JOB seul."""
    common = {k: v for k, v in JOB.items() if k != 'batch'}
    return [{**common, **item} for item in JOB.get('batch') or [{}]]


def image_only(job):
    return job['stop_after'] == 'image' or int(job['variants']) > 1


def bootstrap():
    """Installe une seule fois, puis lance chaque travail dans son propre processus (etape 'job')."""
    jobs = batch_jobs()
    for job in jobs:
        if job['mode'] not in ('text', 'image'):
            raise ValueError(f"mode inconnu : {job['mode']}")
        if job['mode'] == 'text' and not job['prompt']:
            raise ValueError(f"Mode texte sans prompt : {job.get('name')}")
        if job['mode'] != 'text' and (int(job['variants']) > 1 or (image_only(job) and not job['argile'])):
            raise ValueError("variantes, ou stop_after='image' sans argile : seulement en mode texte")
    images_only = all(image_only(job) for job in jobs)
    if not images_only:
        encoder_folder()
    record('installing', batch=[job.get('name') for job in jobs])

    python, env = install(with_trellis=not images_only)

    me = pathlib.Path(__file__).resolve()
    results = []
    for job in jobs:
        started = time.monotonic()
        try:
            run([python, '-u', me], env=dict(env, STL_JOB=json.dumps(job), STL_STAGE='job'),
                timeout=4 * 3600)
            ok = True
        except subprocess.SubprocessError as exc:    # un echec n'arrete pas le lot
            print(f"Travail {job.get('name')} en echec : {exc}", flush=True)
            ok = False
        results.append(dict(name=job.get('name'), slug=slugify(job['name'] or job['prompt']),
                            ok=ok, seconds=round(time.monotonic() - started)))
    pathlib.Path('/kaggle/working/batch_summary.json').write_text(json.dumps(results, indent=2))
    print(json.dumps(dict(status='batch_finished', results=results)), flush=True)


def run_job():
    """Un travail : image(s) SDXL, puis TRELLIS.2 et reparation, chacun dans son processus."""
    python, me = sys.executable, pathlib.Path(__file__).resolve()
    env = dict(os.environ, STL_JOB=json.dumps(JOB))
    started = time.monotonic()
    if JOB['mode'] == 'image':
        name = JOB.get('input_image') or 'reference.png'
        found = list(pathlib.Path('/kaggle/input').rglob(name))
        if len(found) != 1:
            raise RuntimeError(f'Mode image : attendu un seul {name}, trouve {found}')
        shutil.copy(found[0], REFERENCE)
    clay = bool(JOB['argile']) and int(JOB['variants']) <= 1      # une seule image de reference
    if image_only(JOB):
        if JOB['mode'] == 'text':
            run([python, '-u', me], env=dict(env, STL_STAGE='image'), timeout=1800)
        if clay:
            run([python, '-u', me], env=dict(env, STL_STAGE='argile'), timeout=1800)
        record('finished', file='summary.json', stopped_after='image',
               variants=int(JOB['variants']),
               files=sorted(p.name for p in OUT.iterdir() if p.is_file()),
               total_seconds=round(time.monotonic() - started))
        return
    if JOB['mode'] == 'text':
        run([python, '-u', me], env=dict(env, STL_STAGE='image'), timeout=1800)
    if clay:
        try:                                     # essai : un echec garde l'image d'origine
            run([python, '-u', me], env=dict(env, STL_STAGE='argile'), timeout=1800)
        except subprocess.SubprocessError as exc:
            (OUT / 'argile_failed.txt').write_text(f'{exc}\nImage de reference d\'origine gardee.')
            print('Passe argile echouee ; image d\'origine gardee.', flush=True)
    # Une forme massive (ourson polaire, chalet du 2026-12-06) peut saturer les 16 Go du T4 en 1536 ou
    # ramper pendant des heures avant d'echouer. Choix du 2026-12-07 : pas de repli en 1024, la figurine
    # est abandonnee (le lot continue) ; limite de 45 min pour ne pas bruler le quota GPU.
    limit = (3600 if float(JOB['relief_mm']) > 0 else 2700) if RESOLUTION == 1536 else 10800
    run([python, '-u', me], env=dict(env, STL_STAGE='infer'), timeout=limit)
    try:
        run([python, '-u', me], env=dict(env, STL_STAGE='repair'), timeout=3600)
    except subprocess.SubprocessError as exc:
        (OUT / 'repair_failed.txt').write_text(
            f'{exc}\nLe STL brut reste disponible, NON valide pour impression.')
        print('Reparation echouee ; STL brut conserve.', flush=True)
    files = sorted(p.name for p in OUT.iterdir() if p.is_file())
    record('finished', file='summary.json', files=files,
           total_seconds=round(time.monotonic() - started),
           repaired=REPAIRED_STL.exists(), with_base=BASE_STL.exists())


# --------------------------------------------------------------------------- etape image

def make_image():
    import numpy as np
    import torch
    from diffusers import AutoencoderKL, StableDiffusionXLPipeline

    record('generating_image', model=model_path(JOB['image_model']))
    loading = time.monotonic()
    watch_loading()
    # Le VAE SDXL d'origine produit des NaN (images noires) en fp16 ; celui-ci est corrige.
    vae = AutoencoderKL.from_pretrained(model_path('madebyollin/sdxl-vae-fp16-fix'),
                                        torch_dtype=torch.float16)
    kwargs = dict(vae=vae, torch_dtype=torch.float16, use_safetensors=True)
    try:
        pipe = StableDiffusionXLPipeline.from_pretrained(model_path(JOB['image_model']), variant='fp16',
                                                         **kwargs)
    except (OSError, ValueError):
        pipe = StableDiffusionXLPipeline.from_pretrained(model_path(JOB['image_model']), **kwargs)
    pipe.to('cuda')
    faulthandler.cancel_dump_traceback_later()
    models_seconds = round(time.monotonic() - loading)
    pipe.enable_vae_slicing()
    prompt = STYLE.get('prefix', '') + JOB['prompt'].strip().rstrip('.') + STYLE['suffix']
    tokens = len(pipe.tokenizer(prompt)['input_ids']) - 2
    if tokens > 75:
        print(f'ATTENTION : prompt de {tokens} tokens, SDXL ignore tout apres le 75e', flush=True)
    seeds = [int(JOB['seed']) + i for i in range(max(1, int(JOB['variants'])))]
    images = []
    for seed in seeds:
        generator = torch.Generator('cuda').manual_seed(seed)
        image = pipe(prompt=prompt, negative_prompt=STYLE['negative'],
                     num_inference_steps=int(JOB['image_steps']),
                     guidance_scale=float(JOB['guidance']),
                     width=1024, height=1024, generator=generator).images[0]
        if np.asarray(image).max() < 10:
            raise RuntimeError(f"SDXL a produit une image noire (graine {seed}, probablement des NaN)")
        images.append(image)
        record('image_ready', full_prompt=prompt, prompt_tokens=tokens, seed=seed,
               done=len(images), total=len(seeds), models_seconds=models_seconds)
    if len(images) == 1:
        images[0].save(REFERENCE)
        return
    folder = OUT / 'variantes'
    folder.mkdir(exist_ok=True)
    for seed, image in zip(seeds, images):
        image.save(folder / f'graine-{seed}.png')
    contact_sheet(images, seeds).save(OUT / 'planche.png')
    record('variants_ready', full_prompt=prompt, prompt_tokens=tokens, seeds=seeds,
           sheet='planche.png', folder='variantes')


def contact_sheet(images, seeds, thumb=512):
    """Planche d'apercu : vignettes numerotees par graine, 3 par ligne."""
    from PIL import Image, ImageDraw, ImageFont
    columns = min(3, len(images))
    rows = -(-len(images) // columns)
    sheet = Image.new('RGB', (columns * thumb, rows * (thumb + 48)), 'white')
    draw = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.load_default(size=36)
    except TypeError:
        font = ImageFont.load_default()
    for i, (image, seed) in enumerate(zip(images, seeds)):
        x, y = (i % columns) * thumb, (i // columns) * (thumb + 48)
        sheet.paste(image.convert('RGB').resize((thumb, thumb)), (x, y + 48))
        draw.text((x + 12, y + 6), f'graine {seed}', fill='black', font=font)
    return sheet


# --------------------------------------------------------------------------- etape argile (essai)

CLAY_DEPTH = 'depth-anything/Depth-Anything-V2-Small-hf'     # licence Apache-2.0 (version Small seulement)
CLAY_CONTROLNET = 'diffusers/controlnet-depth-sdxl-1.0'      # licence OpenRAIL++, comme SDXL
COLOR_WORDS = re.compile(r'\b(red|green|blue|yellow|orange|purple|pink|white|black|brown|golden|gold|'
                         r'silver|grey|gray|colou?rful|painted)\b\s*', re.I)


def saturation(image):
    """Saturation moyenne de l'objet (pixels loin de la couleur des coins) : ~0 gris, ~0,3 peint."""
    import numpy as np
    small = image.convert('RGB').resize((256, 256))
    rgb = np.asarray(small, dtype=np.float32)
    corners = np.concatenate([rgb[:8, :8], rgb[:8, -8:], rgb[-8:, :8], rgb[-8:, -8:]]).reshape(-1, 3)
    mask = np.linalg.norm(rgb - corners.mean(0), axis=2) > 40
    hsv = np.asarray(small.convert('HSV'), dtype=np.float32)
    return round(float(hsv[..., 1][mask].mean() / 255), 3) if mask.any() else 0.0


def make_clay():
    """Passe argile : l'image de reference est regeneree en argile grise, meme forme, sans peinture.
    Profondeur estimee (Depth Anything V2 Small), puis SDXL img2img guide par cette profondeur
    (ControlNet) : la peinture (damier, taches, galons) ne devient plus un faux relief dans
    transfer_image_details. L'image peinte est gardee dans reference-peinte.png."""
    import numpy as np
    import torch
    from PIL import Image
    from diffusers import AutoencoderKL, ControlNetModel, StableDiffusionXLControlNetImg2ImgPipeline
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation

    record('clay_pass')
    source = Image.open(REFERENCE).convert('RGB').resize((1024, 1024), Image.LANCZOS)
    source.save(OUT / 'reference-peinte.png')
    processor = AutoImageProcessor.from_pretrained(model_path(CLAY_DEPTH))
    estimator = AutoModelForDepthEstimation.from_pretrained(model_path(CLAY_DEPTH)).to('cuda')
    with torch.no_grad():
        depth = estimator(**processor(images=source, return_tensors='pt').to('cuda')).predicted_depth
    depth = torch.nn.functional.interpolate(depth[:, None].float(), size=(1024, 1024), mode='bicubic',
                                            align_corners=False)[0, 0]
    depth = ((depth - depth.min()) / (depth.max() - depth.min() + 1e-6)).clamp(0, 1).cpu().numpy()
    control = Image.fromarray((np.stack([depth] * 3, -1) * 255).astype(np.uint8))
    control.save(OUT / 'argile-profondeur.png')
    del estimator
    torch.cuda.empty_cache()

    dtype = torch.float16
    try:
        controlnet = ControlNetModel.from_pretrained(model_path(CLAY_CONTROLNET), torch_dtype=dtype,
                                                     variant='fp16', use_safetensors=True)
    except (OSError, ValueError):
        controlnet = ControlNetModel.from_pretrained(model_path(CLAY_CONTROLNET), torch_dtype=dtype,
                                                     use_safetensors=True)
    vae = AutoencoderKL.from_pretrained(model_path('madebyollin/sdxl-vae-fp16-fix'), torch_dtype=dtype)
    kwargs = dict(controlnet=controlnet, vae=vae, torch_dtype=dtype, use_safetensors=True)
    try:
        pipe = StableDiffusionXLControlNetImg2ImgPipeline.from_pretrained(
            model_path(JOB['image_model']), variant='fp16', **kwargs)
    except (OSError, ValueError):
        pipe = StableDiffusionXLControlNetImg2ImgPipeline.from_pretrained(model_path(JOB['image_model']), **kwargs)
    pipe.to('cuda')
    pipe.enable_vae_slicing()
    subject = COLOR_WORDS.sub('', (JOB['prompt'] or 'christmas figurine').strip().rstrip('.'))
    prompt = (f'unpainted grey clay sculpture of {subject}, monochrome matte grey material, '
              'crisp sculpted details, soft studio lighting, plain grey background')
    negative = ('color, colorful, painted, paint, red, green, blue, yellow, gold, glossy, shiny, text, '
                'watermark, blurry, lowres, deformed, extra limbs, extra arms')
    tokens = len(pipe.tokenizer(prompt)['input_ids']) - 2
    forces = [float(JOB['argile_force'])] + [float(s) for s in JOB['argile_essais']]
    results = {}
    for strength in forces:
        generator = torch.Generator('cuda').manual_seed(int(JOB['seed']))
        image = pipe(prompt=prompt, negative_prompt=negative, image=source, control_image=control,
                     strength=strength, controlnet_conditioning_scale=float(JOB['argile_controle']),
                     num_inference_steps=int(JOB['image_steps']), guidance_scale=6.0,
                     generator=generator).images[0]
        if np.asarray(image).max() < 10:
            raise RuntimeError(f'Passe argile : image noire (force {strength:g}, probablement des NaN)')
        image.save(OUT / f'argile-{strength:g}.png')
        results[f'{strength:g}'] = saturation(image)
    shutil.copy(OUT / f'argile-{forces[0]:g}.png', REFERENCE)
    record('clay_ready', clay_prompt=prompt, clay_tokens=tokens, saturation_peinte=saturation(source),
           saturation_argile=results, force=forces[0], controle=float(JOB['argile_controle']))


# --------------------------------------------------------------------------- etape TRELLIS.2

def infer():
    import numpy as np
    import torch
    import trimesh
    from PIL import Image
    from trellis2.pipelines import Trellis2ImageTo3DPipeline
    from trellis2.pipelines.base import Pipeline
    from trellis2.pipelines import samplers
    from trellis2.modules.image_feature_extractor import DinoV3FeatureExtractor

    record('loading_models', model=model_path(TRELLIS_REPO))
    loading = time.monotonic()
    watch_loading()
    # La cascade 1024 de Microsoft utilise les modeles de forme 512 et 1024.
    relief = float(JOB['relief_mm']) > 0
    Trellis2ImageTo3DPipeline.model_names_to_load = [
        'sparse_structure_flow_model', 'sparse_structure_decoder',
        'shape_slat_flow_model_512', 'shape_slat_flow_model_1024', 'shape_slat_decoder'] + (
        ['tex_slat_flow_model_1024', 'tex_slat_decoder'] if relief else [])
    pipe = Pipeline.from_pretrained.__func__(Trellis2ImageTo3DPipeline, model_path(TRELLIS_REPO))
    cfg = pipe._pretrained_args
    for stage in ('sparse_structure', 'shape_slat') + (('tex_slat',) if relief else ()):
        spec = cfg[stage + '_sampler']
        setattr(pipe, stage + '_sampler', getattr(samplers, spec['name'])(**spec['args']))
        setattr(pipe, stage + '_sampler_params', spec['params'])
    pipe.shape_slat_normalization = cfg['shape_slat_normalization']
    pipe.tex_slat_normalization = cfg['tex_slat_normalization']
    pipe.image_cond_model = DinoV3FeatureExtractor(str(encoder_folder()))
    from trellis2.pipelines.rembg import BiRefNet
    # Detourage : BiRefNet public (licence MIT). Le modele configure par Microsoft,
    # briaai/RMBG-2.0, est sous licence non commerciale : ne pas l'utiliser pour des STL vendus.
    background_model = BACKGROUND_MODEL
    pipe.rembg_model = BiRefNet(model_path(background_model))
    pipe.low_vram = True
    pipe._device = torch.device('cuda:0')
    for name, model in pipe.models.items():
        if hasattr(model, 'convert_to'):
            model.convert_to(torch.float32 if name == 'sparse_structure_flow_model' else torch.float16)

    image = pipe.preprocess_image(Image.open(REFERENCE))
    faulthandler.cancel_dump_traceback_later()
    image.save(OUT / 'conditioning.png')
    record('preprocessed', background_model=background_model, conditioning_size=list(image.size),
           models_seconds=round(time.monotonic() - loading))
    pipe.rembg_model = None
    gc.collect()
    torch.cuda.empty_cache()
    torch.manual_seed(int(JOB['seed']))
    started = time.monotonic()
    with torch.inference_mode():
        record('encoding_image')
        cond = pipe.get_cond([image], 512)
        if not torch.isfinite(cond['cond']).all():
            raise RuntimeError('DINO a produit un conditionnement non fini')
        cond_hr = pipe.get_cond([image], 1024)
        if not torch.isfinite(cond_hr['cond']).all():
            raise RuntimeError('DINO a produit un conditionnement 1024 non fini')
        torch.cuda.empty_cache()
        record('sampling_structure')
        coords = pipe.sample_sparse_structure(cond, 32)
        if len(coords) == 0:
            raise RuntimeError('Le sampler de structure a produit zero voxel occupe')
        torch.cuda.empty_cache()
        record('sampling_shape', structure_tokens=len(coords))
        latent, actual_resolution = pipe.sample_shape_slat_cascade(
            cond, cond_hr, pipe.models['shape_slat_flow_model_512'],
            pipe.models['shape_slat_flow_model_1024'], 512, RESOLUTION, coords,
            max_num_tokens=1_000_000_000)
        if actual_resolution != RESOLUTION:
            raise RuntimeError(f'Resolution de generation inattendue : {actual_resolution}')
        torch.cuda.empty_cache()
        record('decoding_shape')
        tex_slat = None
        if relief:
            record('sampling_texture')
            tex_slat = pipe.sample_tex_slat(cond_hr, pipe.models['tex_slat_flow_model_1024'], latent)
            torch.cuda.empty_cache()
        meshes, _subs = pipe.decode_shape_slat(latent, RESOLUTION)
        vertices = meshes[0].vertices.cpu().numpy()
        faces = meshes[0].faces.cpu().numpy()
        texture = None
        if relief:
            record('decoding_texture')
            voxels = next(iter(pipe.decode_tex_slat(tex_slat, _subs)))
            # Couleurs sur la grille de la forme (origine -0.5, voxel 1/RESOLUTION), gardees en CPU.
            texture = dict(coords=voxels.coords[:, 1:].int().cpu(), feats=voxels.feats.float().cpu(),
                           shape=list(voxels.spatial_shape))
            del voxels, tex_slat
    if not np.isfinite(vertices).all() or len(faces) == 0:
        raise RuntimeError('Le decodeur a renvoye un maillage invalide ou vide')
    del latent, cond, cond_hr, coords, meshes, _subs, pipe, model
    gc.collect()
    torch.cuda.empty_cache()
    source = trimesh.Trimesh(vertices, faces, process=False)
    raw_stats = dict(vertices=len(vertices), faces=len(faces),
                     watertight=bool(source.is_watertight),
                     winding_consistent=bool(source.is_winding_consistent))
    del source
    record('remeshing', raw=raw_stats)

    # Partie geometrie de l'exporteur Microsoft, avec un remeshing par blocs pour le T4.
    import cumesh
    module = cumesh.remeshing
    module._sample_distances = sample_distances
    module._chunk_topology = chunk_topology
    bounded_source = patched_source(inspect.getsource(module))
    exec(compile(bounded_source, '<chunked-native-UDF>', 'exec'), module.__dict__)
    gpu_mesh = cumesh.CuMesh()
    gpu_mesh.init(torch.as_tensor(vertices, device='cuda', dtype=torch.float32).contiguous(),
                  torch.as_tensor(faces, device='cuda', dtype=torch.int32).contiguous())
    gpu_mesh.fill_holes(max_hole_perimeter=3e-2)
    source_v, source_f = gpu_mesh.read()
    del gpu_mesh
    bvh = cumesh.cuBVH(source_v, source_f)
    v, f = cumesh.remeshing.remesh_narrow_band_dc(
        source_v, source_f, center=torch.zeros(3, device='cuda'),
        scale=(RESOLUTION + 3) / RESOLUTION, resolution=RESOLUTION,
        band=1, project_back=0, verbose=True, bvh=bvh)
    projection = project_to_source(v, source_v, source_f, bvh, float(JOB['project_back']))
    del bvh, source_v, source_f
    gc.collect()
    torch.cuda.empty_cache()
    gpu_mesh = cumesh.CuMesh()
    gpu_mesh.init(v.contiguous(), f.contiguous())
    del v, f
    torch.cuda.empty_cache()
    gpu_mesh.simplify(MAX_FACES, verbose=True)
    v, f = gpu_mesh.read()
    del gpu_mesh
    colors, relief_info = None, None
    if texture is not None:
        colors = sample_texture(v, texture)
    v, f = v.cpu().numpy(), f.cpu().numpy()
    solid_info = None
    if JOB['plein']:                                  # la peau double du remeshing devient un volume plein
        record('remplissage', faces=len(f))
        unit = SIZE / float((v.max(0) - v.min(0)).max())                 # mm par unite TRELLIS
        try:
            nv, nf, solid_info = solidify(v.astype(np.float64) * unit, f.astype(np.int64),
                                          close=float(JOB['fermeture_mm']), interior=bool(JOB['interieur']),
                                          min_thickness=float(JOB['epaisseur_min_mm']))
        except Exception as error:                    # jamais bloquant : la peau reste, signalee
            nv = nf = None
            solid_info = dict(ok=False, error=repr(error)[:300])
        if solid_info['ok']:
            if colors is not None:                    # couleurs du sommet le plus proche
                from scipy.spatial import cKDTree
                colors = colors[cKDTree(v).query(nv / unit, workers=-1)[1]]
            v, f = nv / unit, nf
        del nv, nf
        gc.collect()
    mesh = trimesh.Trimesh(v, f, process=False)
    denoise_info = []
    if JOB['debruitage']:                             # d'abord : escaliers de voxels et grain de TRELLIS
        record('debruitage', vertices=len(mesh.vertices))
        denoise_info.append(denoise_mesh(mesh, sigma=0.35))
    sharpen_info = None
    if float(JOB['nettete']) > 0:                     # traits nets, au plus 0,06 mm
        record('nettete', vertices=len(mesh.vertices))
        sharpen_info = sharpen_geometry(mesh, float(JOB['nettete']), 0.06 * mesh.extents.max() / SIZE)
    details_info = None
    if float(JOB['details_image_mm']) > 0:            # laine, meches, gravures de l'image, face visible
        record('details_image', vertices=len(mesh.vertices))
        try:
            details_info = transfer_image_details(
                mesh, OUT / 'conditioning.png', float(JOB['details_image_mm']) * mesh.extents.max() / SIZE)
        except Exception as error:                    # jamais bloquant : la forme TRELLIS reste intacte
            details_info = dict(error=repr(error)[:300])
    if JOB['debruitage']:                             # finition legere : grain des details reportes
        denoise_info.append(denoise_mesh(mesh, sigma=0.3, normal_iterations=8, vertex_iterations=10))
    if colors is not None:
        record('relief', vertices=len(mesh.vertices))
        relief_info = apply_relief(mesh, colors, float(JOB['relief_mm']) * mesh.extents.max() / SIZE,
                                   gate=float(JOB['relief_gate']))
        mesh.visual.vertex_colors = np.c_[np.clip(colors[:, :3] * 255, 0, 255), np.full(len(colors), 255)].astype(np.uint8)
    final_info = None
    target = int(JOB['faces_finales'] or 0)
    if target and len(mesh.faces) > target:           # fichier de vente plus leger, sans perte visible
        record('allegement', faces=len(mesh.faces), target=target)
        try:
            gpu_mesh = cumesh.CuMesh()
            gpu_mesh.init(torch.as_tensor(np.asarray(mesh.vertices), device='cuda', dtype=torch.float32).contiguous(),
                          torch.as_tensor(np.asarray(mesh.faces), device='cuda', dtype=torch.int32).contiguous())
            gpu_mesh.simplify(target, verbose=True)
            v, f = gpu_mesh.read()
            del gpu_mesh
            lighter = trimesh.Trimesh(v.cpu().numpy(), f.cpu().numpy(), process=False)
            if colors is not None:                    # couleurs du .glb : sommet le plus proche
                from scipy.spatial import cKDTree
                nearest = cKDTree(mesh.vertices).query(lighter.vertices)[1]
                lighter.visual.vertex_colors = np.asarray(mesh.visual.vertex_colors)[nearest]
            final_info = dict(before=len(mesh.faces), after=len(lighter.faces))
            mesh = lighter
        except Exception as error:                    # jamais bloquant : on garde tous les triangles
            final_info = dict(error=repr(error)[:300])
        torch.cuda.empty_cache()
    # TRELLIS.2 sort deja en Z vers le haut (verifie sur un rendu : pieds en bas). Plus grande
    # dimension = SIZE mm, objet centre en X/Y et pose sur le plateau (Z min = 0).
    mesh.apply_scale(SIZE / float(mesh.extents.max()))
    low, high = mesh.bounds
    mesh.apply_translation([-(low[0] + high[0]) / 2, -(low[1] + high[1]) / 2, -low[2]])
    mesh.export(RAW_STL)
    mesh.export(OUT / f'{SLUG}.glb')                 # en couleur si la texture a ete generee
    record('mesh_ready', vertices=len(mesh.vertices), faces=len(mesh.faces), raw=raw_stats,
           max_faces=MAX_FACES, projection=projection, plein=solid_info, debruitage=denoise_info,
           nettete=sharpen_info,
           details_image=details_info, relief=relief_info, allegement=final_info,
           watertight=bool(mesh.is_watertight), winding_consistent=bool(mesh.is_winding_consistent),
           bounds_mm=mesh.bounds.tolist(), elapsed_seconds=time.monotonic() - started,
           peak_cuda_allocated_gb=torch.cuda.max_memory_allocated() / 1024**3,
           stl=RAW_STL.name, print_ready=False)


def sample_texture(vertices, texture):
    """Couleur TRELLIS (base_color, metallic, roughness, alpha) a chaque sommet, par interpolation
    trilineaire sur la grille de texture (comme o_voxel.postprocess.to_glb). Par blocs."""
    import numpy as np
    import torch
    from flex_gemm.ops.grid_sample import grid_sample_3d
    feats = texture['feats'].cuda()
    coords = torch.cat([torch.zeros_like(texture['coords'][:, :1]), texture['coords']], dim=1).cuda()
    shape = torch.Size([1, feats.shape[1], *texture['shape']])
    out = np.empty((len(vertices), feats.shape[1]), dtype=np.float32)
    for start in range(0, len(vertices), 1 << 20):
        points = vertices[start:start + (1 << 20)].float().cuda()
        grid = ((points + 0.5) * texture['shape'][0]).reshape(1, -1, 3)
        values = grid_sample_3d(feats, coords, shape=shape, grid=grid, mode='trilinear')
        out[start:start + len(points)] = values.reshape(-1, feats.shape[1]).cpu().numpy()
    del feats, coords
    torch.cuda.empty_cache()
    return out


def apply_relief(mesh, colors, amplitude, smoothing=40, denoise=1, gate=0.1, soften=0, normal_smoothing=4,
                 sharpen=1.0):
    """Relief fin guide par la texture : la luminosite moins sa moyenne locale (passe-haut sur le
    maillage) pousse chaque sommet le long de sa normale, au plus de `amplitude` (unites TRELLIS).
    Sombre = creux (rainures, rayures, joints), clair = bosse. Modifie `mesh` sur place.
    Version "brut net" (2026-12-07) : garde tout le detail du relief brut (presque pas de debruitage,
    `denoise`), affine les traits par un masque flou (`sharpen` : gravures plus fines et plus marquees),
    efface seulement le grain le plus faible (seuil doux `gate`, la peau d'orange des plaques lisses) et
    pousse le long de normales lissees (`normal_smoothing`), sans les eclats des normales du remaillage.
    `soften` > 0 arrondit le profil (version lisse, moins de detail)."""
    import numpy as np
    from scipy.sparse import coo_matrix, diags
    luminance = colors[:, :3] @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    edges = mesh.edges_unique
    n = len(mesh.vertices)
    adjacency = coo_matrix((np.ones(2 * len(edges), dtype=np.float32),
                            (np.r_[edges[:, 0], edges[:, 1]], np.r_[edges[:, 1], edges[:, 0]])),
                           shape=(n, n)).tocsr()
    degree = np.asarray(adjacency.sum(axis=1)).ravel()
    walk = diags(1.0 / np.maximum(degree, 1)) @ adjacency

    def blur(values, passes):
        for _ in range(passes):
            values = 0.5 * values + 0.5 * (walk @ values)
        return values

    detail = luminance - blur(luminance, smoothing)  # moyenne locale (~ quelques dixiemes de mm)
    detail = blur(detail, denoise)                    # retire le bruit pixel de la texture
    if sharpen > 0:                                   # masque flou : traits plus fins et plus marques
        detail = detail + sharpen * (detail - blur(detail, 4))
    scale = float(np.percentile(np.abs(detail), 98)) or 1.0
    strength = np.clip(detail / scale, -1, 1)
    if gate > 0:                                      # seuil doux : petites variations -> 0
        strength = np.sign(strength) * np.clip((np.abs(strength) - gate) / (1 - gate), 0, 1)
    offset = blur(strength, soften) * amplitude       # profil arrondi
    normals = blur(np.asarray(mesh.vertex_normals, dtype=np.float32), normal_smoothing)
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    mesh.vertices = mesh.vertices + normals * offset[:, None]
    return dict(amplitude=amplitude, smoothing=smoothing, denoise=denoise, gate=gate, soften=soften,
                normal_smoothing=normal_smoothing, sharpen=sharpen, moved_fraction=float((np.abs(offset) > 1e-6 * amplitude).mean()),
                mean_abs=float(np.abs(offset).mean()), p98_detail=scale)


def sharpen_geometry(mesh, amount, limit, fine=10, coarse=60, normal_smoothing=4, gate=0.25, soften=3):
    """Traits plus nets sans texture : masque flou sur la forme elle-meme. La difference entre la
    surface a peine lissee (`fine` passes, retire les facettes) et la surface lissee sur ~0,2 mm
    (`coarse` passes) est positive sur les aretes et les bourrelets, negative dans les rainures et les
    gravures ; on l'amplifie (`amount`, 1 = doubler la profondeur des traits), au plus de `limit`
    (unites du maillage), le long de normales lissees. Les grandes formes ne bougent pas : on retire
    la moyenne locale du signal (un bras ne gonfle pas). Modifie `mesh` sur place."""
    import numpy as np
    from scipy.sparse import coo_matrix, diags
    edges = mesh.edges_unique
    n = len(mesh.vertices)
    adjacency = coo_matrix((np.ones(2 * len(edges), dtype=np.float32),
                            (np.r_[edges[:, 0], edges[:, 1]], np.r_[edges[:, 1], edges[:, 0]])),
                           shape=(n, n)).tocsr()
    walk = diags(1.0 / np.maximum(np.asarray(adjacency.sum(axis=1)).ravel(), 1)) @ adjacency

    def blur(values, passes):
        for _ in range(passes):
            values = 0.5 * values + 0.5 * (walk @ values)
        return values

    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    normals = blur(np.asarray(mesh.vertex_normals, dtype=np.float64), normal_smoothing)
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    smooth_fine = blur(vertices, fine)
    smooth_coarse = blur(smooth_fine, coarse - fine)
    detail = np.einsum('ij,ij->i', smooth_fine - smooth_coarse, normals)
    detail -= blur(detail, coarse)                    # pas de gonflement des formes arrondies
    # seuil doux : les stries en escalier des voxels TRELLIS (quelques microns) ne sont pas amplifiees,
    # seuls les vrais traits (rainures, aretes, bourrelets) le sont
    threshold = gate * limit
    detail = np.sign(detail) * np.maximum(np.abs(detail) - threshold, 0)
    offset = np.clip(amount * detail, -limit, limit)
    # adouci le long de la surface : sans cela, l'irregularite du maillage le long d'une arete donne
    # des bosses alternees (aretes "en dents de scie")
    offset = blur(offset, soften)
    # la surface de depart est la version a peine lissee : facettes du remaillage effacees
    mesh.vertices = smooth_fine + normals * offset[:, None]
    return dict(amount=amount, limit=limit, fine=fine, coarse=coarse, gate=gate, soften=soften,
                mean_abs=float(np.abs(offset).mean()), clipped=float((np.abs(offset) >= limit).mean()))


def transfer_image_details(mesh, conditioning, amplitude, fine_px=1.0, coarse_px=2.0, gate=0.25, bright=0.4,
                           min_iou=0.8):
    """Details fins de l'image de reference reportes sur la face visible du maillage : laine, meches,
    tissu, gravures que TRELLIS lisse. Modifie `mesh` sur place (sauf si l'alignement echoue).
    1. Camera : on cherche le point de vue (lacet, tangage, perspective, recadrage) dont la silhouette
       du maillage, recadree comme TRELLIS recadre l'image, recouvre le mieux le masque de
       `conditioning.png` (IoU, grille puis Nelder-Mead).
    2. Carte de details : luminance debruitee sur `fine_px` moins sa moyenne sur `coarse_px` pixels
       (detail fin seulement : un leger decalage ne se voit pas), seuil doux `gate` ; le clair (bosses)
       compte pour `bright` : les reflets d'une image brillante ne font pas de grain, les gravures
       (sombres, en creux) restent entieres.
    3. Recalage local : chaque zone de la carte est decalee (au plus ~10 px) pour que ses traits tombent
       sur ceux de la forme (correlation avec la bande de detail du maillage vue par la camera).
    4. Report : sommets visibles (tampon de profondeur), attenues aux angles rasants et la ou la forme
       est deja tres sculptee (visage, mains : evite les traits dedoubles), pousses le long de normales
       lissees d'au plus `amplitude` (unites du maillage)."""
    import numpy as np
    from PIL import Image
    from scipy import ndimage, optimize
    from scipy.sparse import coo_matrix, diags

    rgb = np.asarray(Image.open(conditioning).convert('RGB'), dtype=np.float32) / 255
    size = rgb.shape[0]
    mask = ndimage.binary_fill_holes(ndimage.binary_closing(rgb.max(axis=2) > 6 / 255, iterations=2))
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    low, high = vertices.min(0), vertices.max(0)
    center, extent = (low + high) / 2, float((high - low).max())
    hull = np.asarray(mesh.convex_hull.vertices, dtype=np.float64)   # boite englobante exacte a l'ecran

    def camera(yaw, pitch):
        yaw, pitch = np.radians(yaw), np.radians(pitch)
        back = np.array([np.sin(yaw) * np.cos(pitch), -np.cos(yaw) * np.cos(pitch), np.sin(pitch)])
        right = np.cross(-back, [0, 0, 1.0])
        right /= np.linalg.norm(right)
        return back, right, np.cross(right, -back)

    def project(points, params):
        yaw, pitch, dist, scale, tx, ty = params
        back, right, up = camera(yaw, pitch)
        eye = center + back * dist * extent

        def raw(p):
            q = p - eye
            z = -(q @ back)
            return (q @ right) / z, -(q @ up) / z, z
        a, b, z = raw(points)
        ha, hb, _ = raw(hull)
        span = max(ha.max() - ha.min(), hb.max() - hb.min())
        col = ((a - (ha.min() + ha.max()) / 2) / span * scale + 0.5 + tx) * size
        row = ((b - (hb.min() + hb.max()) / 2) / span * scale + 0.5 + ty) * size
        return col, row, z

    res = 256
    target = np.asarray(Image.fromarray(mask.astype(np.uint8) * 255).resize((res, res), Image.BILINEAR)) > 127
    rng = np.random.default_rng(0)
    sample = vertices[rng.choice(len(vertices), min(300_000, len(vertices)), replace=False)]

    def iou(params):
        col, row, _ = project(sample, params)
        grid = np.zeros((res, res), bool)
        grid[np.clip((row / size * res).astype(int), 0, res - 1), np.clip((col / size * res).astype(int), 0, res - 1)] = True
        sil = ndimage.binary_fill_holes(ndimage.binary_closing(grid, iterations=2))
        return (sil & target).sum() / max((sil | target).sum(), 1)

    best = max(((iou(p), p) for dist in (1.6, 2.2, 3.5, 8.0) for yaw in range(-45, 46, 5)
                for pitch in range(-10, 31, 5) for p in [(yaw, pitch, dist, 1.0, 0.0, 0.0)]),
               key=lambda item: item[0])
    start = np.array(best[1], float)
    fit = optimize.minimize(lambda p: -iou(p), start, method='Nelder-Mead',
                            options=dict(xatol=0.05, fatol=1e-5, maxiter=400, initial_simplex=start + np.vstack(
                                [np.zeros(6), np.diag([2.5, 2.5, 0.5, 0.02, 0.01, 0.01])])))
    params, score = fit.x, float(-fit.fun)
    info = dict(iou=round(score, 4), camera=[round(float(x), 3) for x in params])
    if score < min_iou:
        info['skipped'] = f'alignement insuffisant (IoU {score:.3f} < {min_iou})'
        return info

    edges = mesh.edges_unique
    n = len(vertices)
    adjacency = coo_matrix((np.ones(2 * len(edges), dtype=np.float32),
                            (np.r_[edges[:, 0], edges[:, 1]], np.r_[edges[:, 1], edges[:, 0]])),
                           shape=(n, n)).tocsr()
    walk = diags(1.0 / np.maximum(np.asarray(adjacency.sum(axis=1)).ravel(), 1)) @ adjacency

    def blur(values, passes):
        for _ in range(passes):
            values = 0.5 * values + 0.5 * (walk @ values)
        return values

    normals = blur(np.asarray(mesh.vertex_normals, dtype=np.float64), 4)
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    col, row, z = project(vertices, params)
    ci, ri = np.clip(col.astype(int), 0, size - 1), np.clip(row.astype(int), 0, size - 1)
    depth = np.full(size * size, np.inf)
    np.minimum.at(depth, ri * size + ci, z)
    depth = ndimage.minimum_filter(depth.reshape(size, size), size=3)
    visible = z <= depth[ri, ci] + 0.004 * extent
    back = camera(params[0], params[1])[0]
    view = vertices - (center + back * params[2] * extent)
    view /= np.linalg.norm(view, axis=1, keepdims=True)
    facing = np.clip((-(normals * view).sum(1) - 0.15) / 0.35, 0, 1) * visible
    fine = blur(vertices, 10)
    band = ((fine - blur(fine, 50)) * normals).sum(1)              # detail de la forme (~0,1-0,5 mm)
    energy = blur(np.abs(band), 20)
    seen = facing > 0
    e0, e1 = np.percentile(energy[seen], 50), np.percentile(energy[seen], 92)
    weight = facing * np.clip((e1 - energy) / max(e1 - e0, 1e-12), 0, 1)

    def masked_blur(x, m, sigma):
        m = m.astype(np.float32)
        return ndimage.gaussian_filter(x * m, sigma) / np.maximum(ndimage.gaussian_filter(m, sigma), 1e-6)

    luminance = rgb @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    inner = ndimage.binary_erosion(mask, iterations=2)
    fade = np.clip(ndimage.distance_transform_edt(inner) / 5, 0, 1)

    def details(fine_px, coarse, soft):
        d = (masked_blur(luminance, inner, fine_px) - masked_blur(luminance, inner, coarse)) * fade
        d = np.clip(d / (float(np.percentile(np.abs(d[inner]), 99)) or 1.0), -1, 1)
        return np.sign(d) * np.clip((np.abs(d) - soft) / (1 - soft), 0, 1) if soft else d

    relief = details(fine_px, coarse_px, gate)
    relief = np.where(relief > 0, bright * relief, relief)
    # recalage local : la carte de l'image (bande moyenne) contre la bande de detail de la forme
    acc, cnt = np.zeros(size * size), np.zeros(size * size)
    np.add.at(acc, ri[seen] * size + ci[seen], band[seen])
    np.add.at(cnt, ri[seen] * size + ci[seen], 1)
    acc = ndimage.gaussian_filter(acc.reshape(size, size), 1.0)
    cnt = ndimage.gaussian_filter(cnt.reshape(size, size), 1.0)
    shape_map = acc / np.maximum(cnt, 1e-6)
    image_map = details(1.0, 6.0, 0)
    valid = (cnt > 0.2) & ndimage.binary_erosion(mask, iterations=3)
    a = np.where(valid, image_map, 0) / (image_map[valid].std() + 1e-9)
    b = np.where(valid, shape_map, 0) / (shape_map[valid].std() + 1e-9)
    window = 41
    bb = ndimage.uniform_filter(b * b, window)
    best_ncc = np.full(a.shape, -np.inf)
    dy, dx = np.zeros(a.shape), np.zeros(a.shape)
    for sy in range(-10, 11, 2):
        for sx in range(-10, 11, 2):
            moved = ndimage.shift(a, (sy, sx), order=0, mode='constant')
            ncc = ndimage.uniform_filter(moved * b, window) / (
                np.sqrt(np.maximum(ndimage.uniform_filter(moved * moved, window) * bb, 0)) + 1e-9)
            ncc -= 0.002 * (sy * sy + sx * sx)                          # a correlation egale : petit decalage
            better = ncc > best_ncc
            best_ncc[better], dy[better], dx[better] = ncc[better], sy, sx
    confidence = np.clip((best_ncc - 0.25) / 0.75, 0, 1) * valid
    total = ndimage.gaussian_filter(confidence, 12) + 1e-6
    dy = ndimage.gaussian_filter(dy * confidence, 12) / total
    dx = ndimage.gaussian_filter(dx * confidence, 12) / total
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    relief = ndimage.map_coordinates(relief, [yy - dy, xx - dx], order=1, mode='constant')
    value = ndimage.map_coordinates(relief, [row - 0.5, col - 0.5], order=1, mode='constant')
    offset = blur(amplitude * value * weight, 1)
    mesh.vertices = vertices + normals * offset[:, None]
    shift = np.hypot(dy, dx)[valid]
    info.update(amplitude=amplitude, fine_px=fine_px, coarse_px=coarse_px, gate=gate, bright=bright,
                visible=float(visible.mean()),
                moved_fraction=float((np.abs(offset) > 0.05 * amplitude).mean()),
                mean_abs=float(np.abs(offset).mean()), shift_px_mean=float(shift.mean()),
                shift_px_p95=float(np.percentile(shift, 95)), match_confidence=float(confidence[valid].mean()))
    return info


def denoise_mesh(mesh, sigma=0.35, normal_iterations=15, vertex_iterations=15):
    """Debruitage qui garde les aretes (filtrage bilateral des normales, Zheng et al. 2011, puis
    replacement des sommets, Sun et al. 2007). Chaque normale de face devient la moyenne de ses voisines
    ponderee par leur ressemblance (ecart de normales, `sigma`) : le grain, la peau d'orange et les dents
    de scie le long des aretes disparaissent, les plis et aretes vifs (plus de ~45 degres) restent nets.
    Puis les sommets sont deplaces pour suivre ces normales lissees. Modifie `mesh` sur place."""
    import numpy as np
    faces = np.asarray(mesh.faces)
    vertices = np.asarray(mesh.vertices, dtype=np.float64).copy()
    count_f = len(faces)
    pairs = np.asarray(mesh.face_adjacency)
    a, b = pairs[:, 0], pairs[:, 1]
    area = np.asarray(mesh.area_faces, dtype=np.float64)
    normals = np.asarray(mesh.face_normals, dtype=np.float64).copy()
    for _ in range(normal_iterations):
        weight = np.exp(-((normals[a] - normals[b]) ** 2).sum(1) / (2 * sigma * sigma))
        wa, wb = weight * area[b], weight * area[a]
        acc = normals * area[:, None]
        for k in range(3):
            acc[:, k] += np.bincount(a, wa * normals[b, k], minlength=count_f)
            acc[:, k] += np.bincount(b, wb * normals[a, k], minlength=count_f)
        normals = acc / np.maximum(np.linalg.norm(acc, axis=1, keepdims=True), 1e-12)
    start = vertices.copy()
    corners = np.bincount(faces.ravel(), minlength=len(vertices)).astype(np.float64)
    for _ in range(vertex_iterations):
        centroids = vertices[faces].mean(axis=1)
        move = np.zeros_like(vertices)
        for j in range(3):
            index = faces[:, j]
            push = normals * ((centroids - vertices[index]) * normals).sum(1, keepdims=True)
            for k in range(3):
                move[:, k] += np.bincount(index, push[:, k], minlength=len(vertices))
        vertices += move / np.maximum(corners, 1)[:, None]
    shift = np.linalg.norm(vertices - start, axis=1)
    mesh.vertices = vertices
    return dict(sigma=sigma, normal_iterations=normal_iterations, vertex_iterations=vertex_iterations,
                mean_shift=float(shift.mean()), p99_shift=float(np.percentile(shift, 99)), max_shift=float(shift.max()))


def solidify(vertices, faces, pitch=0.05, close=0.8, grow=3, sigma=0.8, snap=3.0, max_cells=450e6,
              iterations=150, interior=True, min_thickness=0.6):
    """Remplit la peau double laissee par le remeshing (sommets en mm) : volume plein, etanche.

    Le dual contouring de CuMesh part d'une distance non signee : il entoure la surface TRELLIS de
    deux nappes, que la projection (project_back 0,9) rapproche a ~0,01 mm. Le STL etait une peau
    creuse (berger du 2026-12-04 : 88 mm3 de matiere, coupe a mi-hauteur 0,7 mm2 sur 160).
    Voxels de 0,05 mm : la peau fait mur, l'exterieur est rempli depuis le bord apres une fermeture
    de `close` mm (fentes des nappes ouvertes de TRELLIS, bords de manteau), tout le reste est plein.
    Surface nets, puis chaque sommet est recolle sur la peau d'origine (point le plus proche, dans
    l'axe de la normale) ; les bouchons des fentes deviennent des membranes lisses.
    Teste en local : berger 5,8 M triangles -> 7 530 mm3, 5,1 M triangles, 110 s, 5 Go."""
    import numpy as np
    import trimesh
    from scipy import ndimage
    from scipy.spatial import cKDTree
    from scipy.sparse import csgraph
    started = time.monotonic()
    lo, hi = vertices.min(0), vertices.max(0)
    margin = close + 6 * pitch
    size = hi - lo + 2 * margin
    pitch = max(pitch, float((np.prod(size) / max_cells) ** (1 / 3)))
    shape = tuple((np.ceil(size / (2 * pitch)).astype(int) + 1) * 2)      # pair : blocs 2x2x2
    origin = lo - margin
    wall = rasterize_surface(vertices, faces, origin, pitch, shape)
    # Fermeture au pas double : bouche les fentes qui menent au creux de la peau.
    coarse = wall.reshape(shape[0] // 2, 2, shape[1] // 2, 2, shape[2] // 2, 2).any(axis=(1, 3, 5))
    radius = close / (2 * pitch)
    labels, _ = ndimage.label(ndimage.distance_transform_edt(~coarse) > radius)
    outside = labels == labels[0, 0, 0]
    del labels
    outside = (ndimage.distance_transform_edt(~outside) <= radius) & ~coarse
    # Interieur ouvert par un trou plus large que la fermeture : rempli s'il est presque enferme.
    interior_info = None
    if interior:
        try:
            filled, interior_info = fill_enclosed(coarse, outside)
            interior_info['volume_mm3'] = round(float(filled.sum()) * (2 * pitch) ** 3, 1)
            outside &= ~filled
            del filled
        except Exception as error:                   # jamais bloquant : remplissage d'avant
            interior_info = dict(error=repr(error)[:200])
        gc.collect()
    # Feuilles plus fines que min_thickness / 1,2 : epaissies a ~min_thickness (pas grossier 2 x pitch ;
    # la croissance fine de `grow` voxels reprend grow x pitch de chaque cote).
    sheet_info = None
    if min_thickness > 0:
        try:
            add, sheet_info = thicken_sheets(outside, thin=min_thickness / (2.4 * 2 * pitch),
                                             radius=(min_thickness / 2 + grow * pitch) / (2 * pitch))
            sheet_info['volume_mm3'] = round(float(add.sum()) * (2 * pitch) ** 3, 1)
            outside &= ~add
            del add
        except Exception as error:                   # jamais bloquant
            sheet_info = dict(error=repr(error)[:200])
        gc.collect()
    del coarse
    # Exterieur fin : germes grossiers (sans mur), puis `grow` voxels fins jusqu'a la peau.
    seeds = outside.repeat(2, 0).repeat(2, 1).repeat(2, 2)
    del outside
    solid = ~ndimage.binary_dilation(seeds, ndimage.generate_binary_structure(3, 1),
                                     iterations=grow, mask=~wall)
    del seeds, wall
    solid[[0, -1]] = False
    solid[:, [0, -1]] = False
    solid[:, :, [0, -1]] = False
    volume = float(solid.sum()) * pitch ** 3
    field = ndimage.gaussian_filter(solid.astype(np.float32), sigma)
    del solid
    v, f = surface_nets(field, 0.5, origin, pitch)
    del field
    gc.collect()
    print(f'Remplissage : pas {pitch:.3f} mm, {volume:.0f} mm3, {len(f)} triangles, '
          f'{time.monotonic() - started:.0f} s', flush=True)
    # Recollage : point le plus proche de la peau (6 triangles candidats), accepte s'il est dans
    # l'axe de la normale et sur un triangle de meme orientation (pas sur la paroi d'une fente ni
    # sur le rebord d'une nappe ouverte, ou la peau fait demi-tour en quelques microns).
    tree = cKDTree(vertices[faces].mean(1))
    normals = mesh_vertex_normals(v, f)
    best = np.full(len(v), np.inf)
    target = v.copy()
    face_id = np.zeros(len(v), np.int64)
    for start in range(0, len(v), 1_000_000):
        points = v[start:start + 1_000_000]
        part = slice(start, start + len(points))
        _, candidates = tree.query(points, k=6, workers=-1)
        for j in range(candidates.shape[1]):
            q = trimesh.triangles.closest_point(vertices[faces[candidates[:, j]]], points)
            d = np.linalg.norm(q - points, axis=1)
            better = d < best[part]
            best[part][better] = d[better]
            target[part][better] = q[better]
            face_id[part][better] = candidates[better, j]
    del tree
    skin_normals = np.cross(vertices[faces[:, 1]] - vertices[faces[:, 0]],
                            vertices[faces[:, 2]] - vertices[faces[:, 0]])
    skin_normals /= np.maximum(np.linalg.norm(skin_normals, axis=1, keepdims=True), 1e-12)
    along = np.abs(((target - v) * normals).sum(1)) / np.maximum(best, 1e-12)
    ok = ((best <= snap * pitch) & ((along > 0.7) | (best < 0.3 * pitch))
          & (np.abs((skin_normals[face_id] * normals).sum(1)) > 0.6))
    del skin_normals, face_id
    a = mesh_adjacency(f, len(v))
    deg = np.asarray(a.sum(1)).ravel()
    for _ in range(2):                    # sommet recolle isole au milieu d'un bouchon : libre
        ok &= (a @ ok.astype(float)) / deg >= 0.5
    free = np.flatnonzero(~ok)            # bords des bouchons : deux rangs de plus liberes
    _, labels = csgraph.connected_components(a[free][:, free], directed=False)
    edge = np.zeros(len(v), bool)
    edge[free[np.bincount(labels)[labels] >= 30]] = True
    for _ in range(2):
        edge |= (a @ edge.astype(float)) > 0
    ok &= ~edge
    # Raccord en douceur : poids lisse sur 3 rangs, puis p = w * cible + (1 - w) * moyenne des
    # voisins (w = 0 dans les bouchons : membrane lisse ; w = 1 loin des bords : peau d'origine).
    weight = ok.astype(float)
    for _ in range(3):
        weight = (a @ weight + weight) / (deg + 1)
    weight = np.where(ok, np.clip(2 * weight - 1, 0, 1), 0.0)
    before = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    moved = v.copy()
    moved[ok] = target[ok]
    for _ in range(4):
        moved = blend_toward(moved, target, weight, a, deg, iterations)
        after = np.cross(moved[f[:, 1]] - moved[f[:, 0]], moved[f[:, 2]] - moved[f[:, 0]])
        flipped = np.unique(f[(after * before).sum(1) <= 0])
        if not len(flipped):
            break
        weight[flipped] = 0.0                                             # triangle retourne : libre
    else:
        moved[flipped] = v[flipped]
    info = dict(ok=bool(len(f) and volume > 0), pitch_mm=round(pitch, 4), close_mm=close,
                volume_mm3=round(volume, 1), faces=int(len(f)), snapped=round(float((weight > 0.5).mean()), 3),
                interieur=interior_info, feuilles=sheet_info, seconds=round(time.monotonic() - started, 1))
    return moved, f, info


# Air enferme : 26 directions (axes, diagonales des faces et des cubes). Poids = angle solide du cone
# de directions le plus proche de chacune (Monte-Carlo, 4 M tirages ; un poids par famille).
RAY_WEIGHTS = {1: 0.04576, 2: 0.03700, 3: 0.03518}


def blocked_fraction(wall):
    """Pour chaque voxel, part de l'angle solide (26 directions) dont le rayon rencontre `wall`.
    Rayon dans la direction d : OU des voxels x + k d (k >= 1), par doublement (log2 n passes)."""
    import numpy as np
    shape = wall.shape
    frac = np.zeros(shape, np.float32)
    hit, tmp = np.empty_like(wall), np.empty_like(wall)

    def shifted(src, d, s, out):                      # out[x] = src[x + s d], faux hors de la grille
        out.fill(False)
        a, b = [], []
        for c, n in zip(d, shape):
            c *= s
            if abs(c) >= n:
                return out
            a.append(slice(c, n) if c >= 0 else slice(0, n + c))
            b.append(slice(0, n - c) if c >= 0 else slice(-c, n))
        out[tuple(b)] = src[tuple(a)]
        return out

    for d in [(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1) if (i, j, k) != (0, 0, 0)]:
        shifted(wall, d, 1, hit)
        s = 1
        while s < max(shape):
            hit |= shifted(hit, d, s, tmp)
            s *= 2
        np.add(frac, RAY_WEIGHTS[sum(map(abs, d))], out=frac, where=hit)
    return frac


def fill_enclosed(wall, outside, tau=0.85, thin_vox=4.5, min_thin=0.5, band=3):
    """Interieur ouvert par un trou de la peau (bas de robe ou de tutu, ventre du harfang) : le
    remplissage par l'exterieur y entrait et la figurine restait une peau de 0,1 mm (ballerine du
    2026-12-10, harfang du 2026-12-11...). Air presque enferme (>= tau de l'angle solide bloque par la
    peau) et borde surtout de matiere mince (demi-epaisseur locale <= thin_vox voxels) : rempli.
    Une fente entre deux volumes epais (baton contre le manteau du berger) reste vide.
    `wall` et `outside` : grilles booleennes de meme pas ; renvoie la grille des voxels a remplir."""
    import numpy as np
    from scipy import ndimage
    full = np.ones((3, 3, 3), bool)
    blocked = ndimage.binary_dilation(wall, structure=full)   # mur etanche aux rayons diagonaux
    frac = blocked_fraction(blocked)
    candidates = outside & ~blocked & (frac >= tau)
    del frac, blocked
    labels, count = ndimage.label(candidates, structure=full)
    del candidates
    if not count:
        return np.zeros_like(wall), dict(candidates=0, filled=0)
    material = ~outside
    depth = ndimage.distance_transform_edt(material).astype(np.float32)
    thickness = ndimage.maximum_filter(depth, size=7)              # demi-epaisseur locale (voxels)
    del depth
    near = ndimage.maximum_filter(labels, size=7)[material]       # poche d'air voisine (3 voxels)
    thin = thickness[material] <= thin_vox
    del thickness
    total = np.bincount(near, minlength=count + 1)
    ratio = np.bincount(near, weights=thin, minlength=count + 1) / np.maximum(total, 1)
    del near, thin
    keep = ratio >= min_thin
    keep[0] = False
    filled = keep[labels]
    del labels
    # jusqu'a la peau : les candidats s'arretent a 2 voxels du mur (mur dilate)
    filled = ndimage.binary_dilation(filled, structure=ndimage.generate_binary_structure(3, 1),
                                     iterations=band, mask=outside)
    rejected = ratio[1:][~keep[1:]]
    return filled, dict(candidates=int(count), filled=int(keep.sum()),
                        best_rejected_ratio=round(float(rejected.max()), 3) if len(rejected) else None)


def thicken_sheets(outside, thin, radius, gap=3, min_voxels=50):
    """Feuilles et tiges plus fines que ~2 x `thin` voxels (voiles de tutu, bords de cape, plumet),
    epaissies de `radius` voxels de part et d'autre. Feuille = matiere a plus de `gap` voxels de tout
    coeur epais (profondeur > thin) : la pellicule d'un volume epais (aretes, details sculptes, a
    moins de `gap` voxels de son coeur) ne bouge pas. Le plan median des voiles du tutu, morcele sur
    la grille, n'en couvrait que la moitie ; ce critere 81 %, pour 0 a 0,5 % de volume ajoute aux
    figurines saines (Pere Noel, soldat). Renvoie les voxels d'air a remplir."""
    import numpy as np
    from scipy import ndimage
    material = ~outside
    core = ndimage.distance_transform_edt(material) > thin
    sheets = material & (ndimage.distance_transform_edt(~core) > gap)
    del material, core
    labels, count = ndimage.label(sheets, structure=np.ones((3, 3, 3), bool))
    keep = np.bincount(labels.ravel()) >= min_voxels    # pas les grains isoles
    keep[0] = False
    sheets = keep[labels]
    del labels
    if not sheets.any():
        return np.zeros_like(outside), dict(sheet_voxels=0)
    where = np.argwhere(sheets)
    lo = np.maximum(where.min(0) - int(radius) - 2, 0)
    hi = where.max(0) + int(radius) + 3
    del where
    box = tuple(slice(a, b) for a, b in zip(lo, hi))
    add = np.zeros_like(outside)
    add[box] = (ndimage.distance_transform_edt(~sheets[box]) <= radius) & outside[box]
    return add, dict(sheet_voxels=int(sheets.sum()), added_voxels=int(add.sum()))


def rasterize_surface(vertices, faces, origin, pitch, shape, chunk=500_000):
    """Voxels touches par la surface : points barycentriques espaces de moins d'un demi-voxel."""
    import numpy as np
    grid = np.zeros(shape, bool)
    for start in range(0, len(faces), chunk):
        tri = vertices[faces[start:start + chunk]]
        longest = np.linalg.norm(tri - np.roll(tri, 1, axis=1), axis=2).max(1)
        level = np.clip(np.ceil(longest / (0.5 * pitch)).astype(int), 1, 64)
        for s in np.unique(level):
            t = tri[level == s]
            i, j = np.meshgrid(np.arange(s + 1), np.arange(s + 1), indexing='ij')
            keep = i + j <= s
            u, w = i[keep] / s, j[keep] / s
            points = (t[:, None, 0] * (1 - u - w)[None, :, None] + t[:, None, 1] * u[None, :, None]
                      + t[:, None, 2] * w[None, :, None]).reshape(-1, 3)
            idx = np.floor((points - origin) / pitch).astype(np.int32)
            grid[idx[:, 0], idx[:, 1], idx[:, 2]] = True
    return grid


def surface_nets(field, iso, origin, pitch):
    """Surface nets : un sommet par cellule coupee (moyenne des points de coupe de ses aretes), un quad
    par arete coupee, normales vers l'exterieur (champ > iso = plein). Bord du champ vide."""
    import numpy as np
    inside = field > iso
    ny, nz = inside.shape[1] - 1, inside.shape[2] - 1
    rings, points = [], []
    for axis in range(3):
        low = [slice(None)] * 3
        high = [slice(None)] * 3
        low[axis], high[axis] = slice(0, -1), slice(1, None)
        idx = np.argwhere(inside[tuple(low)] != inside[tuple(high)]).astype(np.int64)
        up = idx.copy()
        up[:, axis] += 1
        f0 = field[idx[:, 0], idx[:, 1], idx[:, 2]].astype(np.float64)
        f1 = field[up[:, 0], up[:, 1], up[:, 2]].astype(np.float64)
        point = idx.astype(np.float64)
        point[:, axis] += np.clip((iso - f0) / np.where(f1 == f0, 1, f1 - f0), 0, 1)
        u, w = ((1, 2), (2, 0), (0, 1))[axis]                              # u x w = axe
        ring = []
        for du, dw in ((-1, -1), (0, -1), (0, 0), (-1, 0)):
            cell = idx.copy()
            cell[:, u] += du
            cell[:, w] += dw
            ring.append((cell[:, 0] * ny + cell[:, 1]) * nz + cell[:, 2])
        ring = np.stack(ring, 1)
        outward = inside[idx[:, 0], idx[:, 1], idx[:, 2]]                 # plein en bas : normale +axe
        ring[~outward] = ring[~outward][:, ::-1]
        rings.append(ring)
        points.append(point)
    ring, point = np.concatenate(rings), np.concatenate(points)
    del rings, points
    ids, quads = np.unique(ring, return_inverse=True)
    quads = quads.reshape(ring.shape)
    del ring
    count = np.bincount(quads.ravel(), minlength=len(ids))
    vertices = np.stack([np.bincount(quads.ravel(), weights=np.repeat(point[:, k], 4), minlength=len(ids))
                         for k in range(3)], 1) / count[:, None]
    vertices = origin + (vertices + 0.5) * pitch                         # echantillon i : centre du voxel i
    d02 = np.linalg.norm(vertices[quads[:, 0]] - vertices[quads[:, 2]], axis=1)
    d13 = np.linalg.norm(vertices[quads[:, 1]] - vertices[quads[:, 3]], axis=1)
    short = (d02 <= d13)[:, None]                                         # coupe par la diagonale courte
    first = np.where(short, quads[:, [0, 1, 2]], quads[:, [0, 1, 3]])
    second = np.where(short, quads[:, [0, 2, 3]], quads[:, [1, 2, 3]])
    return vertices, np.concatenate([first, second]).astype(np.int64)


def mesh_adjacency(faces, count):
    import numpy as np
    from scipy import sparse
    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    edges = np.concatenate([edges, edges[:, ::-1]])
    matrix = sparse.csr_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(count, count))
    matrix.data[:] = 1.0
    return matrix


def mesh_vertex_normals(vertices, faces):
    import numpy as np
    normals = np.cross(vertices[faces[:, 1]] - vertices[faces[:, 0]], vertices[faces[:, 2]] - vertices[faces[:, 0]])
    out = np.zeros_like(vertices)
    for k in range(3):
        out += np.stack([np.bincount(faces[:, k], weights=normals[:, c], minlength=len(vertices))
                         for c in range(3)], 1)
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)


def blend_toward(points, target, weight, adjacency, degree, iterations):
    """Iterations de p = w * cible + (1 - w) * moyenne des voisins, sur les sommets w < 1."""
    import numpy as np
    fixed = weight >= 0.999
    out = points.copy()
    out[fixed] = target[fixed]
    idx = np.flatnonzero(~fixed)
    rows = adjacency[idx]
    w = weight[idx, None]
    goal = target[idx]
    for _ in range(iterations):
        out[idx] = w * goal + (1 - w) * (rows @ out) / degree[idx, None]
    return out


def project_to_source(vertices, source_v, source_f, bvh, ratio):
    """Recolle les sommets remailles sur la surface TRELLIS d'origine (comme l'exporteur
    Microsoft, remesh_project=0.9) : le dual contouring arrondit les aretes vives. Par blocs,
    pour tenir sur le T4 ; modifie `vertices` sur place."""
    import torch
    if ratio <= 0:
        return dict(ratio=0)
    moved = torch.empty(len(vertices), dtype=torch.float32, device=vertices.device)
    for start in range(0, len(vertices), CHUNK):
        points = vertices[start:start + CHUNK]
        _, face_id, uvw = bvh.unsigned_distance(points, return_uvw=True)
        target = (source_v[source_f[face_id.long()]] * uvw.unsqueeze(-1)).sum(dim=1)
        step = ratio * (target - points)
        moved[start:start + CHUNK] = step.norm(dim=1)
        points += step
    # Deplacements en unites TRELLIS (taille ~1) : 1e-3 ~ 1 voxel en 1024.
    return dict(ratio=ratio, mean=float(moved.mean()), p99=float(moved.quantile(0.99)) if len(moved) < 16_000_000
                else float(moved[::8].quantile(0.99)), max=float(moved.max()))


def sample_distances(bvh, coords, resolution, scale, center, offset):
    import torch
    result = torch.empty(len(coords), dtype=torch.float32, device=coords.device)
    for start in range(0, len(coords), CHUNK):
        points = coords[start:start + CHUNK].float()
        if offset:
            points = points + offset
        points = (points / resolution - 0.5) * scale + center
        result[start:start + CHUNK] = bvh.unsigned_distance(points)[0]
    return result


def chunk_topology(coords, intersected, hashmap_vox, dual_verts, resolution, scale, center):
    import torch
    import cumesh.remeshing as module
    native = module.remesh_narrow_band_dc
    device = coords.device
    maximum = int(torch.count_nonzero(intersected).item())
    print(f'Topologie par blocs : {len(coords)} voxels, {maximum} aretes intersectees', flush=True)
    quads = torch.empty((maximum, 4), device=device, dtype=torch.int32)
    directions = torch.empty(maximum, device=device, dtype=torch.int32)
    cursor = 0
    for start in range(0, len(coords), CHUNK):
        part = intersected[start:start + CHUNK]
        mask = part != 0
        neighbors = coords[start:start + CHUNK, None, None, :] + native.edge_neighbor_voxel_offset
        connected = neighbors[mask]
        count = len(connected)
        if not count:
            continue
        keys = torch.cat([torch.zeros((count * 4, 1), dtype=torch.int32, device=device),
                          connected.reshape(-1, 3)], dim=1)
        indices = module._C.hashmap_lookup_3d_cuda(
            *hashmap_vox, keys, resolution, resolution, resolution).reshape(count, 4).int()
        valid = (indices != -1).all(dim=1)
        kept = indices[valid]
        count = len(kept)
        quads[cursor:cursor + count] = kept
        directions[cursor:cursor + count] = part[mask][valid]
        cursor += count
    quads = quads[:cursor]
    directions = directions[:cursor]
    used = torch.zeros(len(coords), dtype=torch.bool, device=device)
    for start in range(0, cursor, CHUNK):
        used[quads[start:start + CHUNK].reshape(-1)] = True
    unique = torch.nonzero(used, as_tuple=False).reshape(-1)
    vertices = (dual_verts[unique] / resolution - 0.5) * scale + center
    mapping = torch.empty(len(coords), dtype=torch.int32, device=device)
    mapping[unique] = torch.arange(len(unique), dtype=torch.int32, device=device)
    triangles = torch.empty((cursor * 2, 3), dtype=torch.int32, device=device)
    for start in range(0, cursor, CHUNK):
        q = mapping[quads[start:start + CHUNK]]
        direction = (directions[start:start + CHUNK] == 1).unsqueeze(1)
        best = []
        for split_p, split_n in ((native.quad_split_1_p, native.quad_split_1_n),
                                 (native.quad_split_2_p, native.quad_split_2_n)):
            attempt = torch.where(direction, q[:, split_p], q[:, split_n])
            n0 = torch.cross(vertices[attempt[:, 1]] - vertices[attempt[:, 0]],
                             vertices[attempt[:, 2]] - vertices[attempt[:, 0]], dim=1)
            n1 = torch.cross(vertices[attempt[:, 2]] - vertices[attempt[:, 1]],
                             vertices[attempt[:, 3]] - vertices[attempt[:, 1]], dim=1)
            best.append((attempt, (n0 * n1).sum(dim=1).abs()))
        (attempt0, align0), (attempt1, align1) = best
        selected = torch.where((align0 > align1).unsqueeze(1), attempt0, attempt1).reshape(-1, 3)
        triangles[start * 2:start * 2 + len(selected)] = selected
    return vertices, triangles


def patched_source(source):
    """Echoue proprement si la wheel installee n'a plus l'implementation attendue."""
    old = ('        pts = ((coords.float() + 0.5) / base_resolution - 0.5) * scale + center\n'
           '        \n        distances = bvh.unsigned_distance(pts)[0]')
    assert source.count(old) == 1
    source = source.replace(old, '        distances = _sample_distances(bvh, coords, base_resolution, scale, center, 0.5)')
    old = '        coords = coords[subdiv_mask]\n'
    assert source.count(old) == 1
    source = source.replace(old, old + '        del distances, subdiv_mask\n')
    old = ('    pts_vert = (grid_verts.float() / resolution - 0.5) * scale + center\n'
           '    distances_vert = bvh.unsigned_distance(pts_vert)[0]')
    assert source.count(old) == 1
    source = source.replace(old, '    distances_vert = _sample_distances(bvh, grid_verts, resolution, scale, center, 0)')
    start = source.index('    # Find connected voxels\n')
    end = source.index('    # --------------------------------------------------------------------------\n', start)
    source = source[:start] + (
        '    del hashmap_vert, grid_verts, distances_vert\n'
        '    mesh_vertices, mesh_triangles = _chunk_topology(\n'
        '        coords, intersected, hashmap_vox, dual_verts, resolution, scale, center)\n\n') + source[end:]
    compile(source, '<chunked-remeshing>', 'exec')
    return source


# --------------------------------------------------------------------------- etape reparation

def mesh_stats(mesh):
    import numpy as np
    counts = np.bincount(mesh.edges_unique_inverse)
    return dict(vertices=len(mesh.vertices), faces=len(mesh.faces),
                boundary_edges=int((counts == 1).sum()), nonmanifold_edges=int((counts > 2).sum()),
                watertight=bool(mesh.is_watertight), winding_consistent=bool(mesh.is_winding_consistent),
                valid_volume=bool(mesh.is_volume), volume_mm3=float(mesh.volume),
                extents_mm=mesh.extents.tolist())


def pair_half_edges(vertices, faces):
    """Apparie chaque demi-arete a->b avec une demi-arete b->a de la meme arete.

    Demi-arete h = coin 3f+k : du sommet faces[f,k] vers faces[f,k+1].
    Aux aretes a 4 ou 6 faces (nappes qui se touchent), on apparie selon la geometrie : autour
    de l'axe a->b, la normale d'une face a->b pointe vers les angles croissants, donc sa matiere
    est fermee par la face b->a qui la precede dans l'ordre angulaire.
    Renvoie (fwd, bwd, multiple) : demi-aretes appariees, et vrai si l'arete avait plus de 2 faces.
    """
    import numpy as np
    he_from, he_to = faces.reshape(-1), faces[:, [1, 2, 0]].reshape(-1)
    third = faces[:, [2, 0, 1]].reshape(-1)
    lo, hi = np.minimum(he_from, he_to), np.maximum(he_from, he_to)
    forward = he_from < he_to
    order = np.lexsort((~forward, hi, lo))
    key = lo[order] * (len(vertices) + 1) + hi[order]
    start = np.r_[0, np.flatnonzero(np.diff(key)) + 1]
    count = np.diff(np.r_[start, len(key)])
    nfwd = np.add.reduceat(forward[order].astype(np.int64), start)
    out = [], [], []
    for c in np.unique(count):
        sel = start[(count == c) & (nfwd * 2 == c)]
        if c < 2 or not len(sel):
            continue
        half = c // 2
        he = order[sel[:, None] + np.arange(c)]              # (groupes, c) : a->b puis b->a
        fwd, bwd = he[:, :half].ravel(), he[:, half:].ravel()
        if c > 2:
            a, b = vertices[lo[he[:, 0]]], vertices[hi[he[:, 0]]]
            u = (b - a) / np.linalg.norm(b - a, axis=1, keepdims=True)
            e1 = np.cross(u, [0.577, 0.577, 0.577]); e1 /= np.linalg.norm(e1, axis=1, keepdims=True)
            e2 = np.cross(u, e1)
            d = vertices[third[he]] - a[:, None]
            angle = np.arctan2((d * e2[:, None]).sum(-1), (d * e1[:, None]).sum(-1))
            ranked = np.argsort(angle, axis=1)
            previous = np.roll(ranked, 1, axis=1)
            rows = np.arange(len(he))[:, None]
            prev_of = np.take_along_axis(previous, ranked.argsort(1), 1)   # predecesseur de chaque face
            ok = np.repeat((prev_of[:, :half] >= half).all(1), half)
            is_fwd = ranked < half
            fwd = np.where(ok, he[rows, ranked][is_fwd], fwd)
            bwd = np.where(ok, he[rows, previous][is_fwd], bwd)
        out[0].append(fwd); out[1].append(bwd); out[2].append(np.full(len(fwd), c > 2))
    return [np.concatenate(x) for x in out]


def split_vertices(vertices, faces, gap):
    """Donne une copie de sommet par eventail de coins relies par des aretes appariees.

    Le STL n'ayant pas d'indices, chaque copie d'un sommet dedouble recule de `gap` vers
    l'interieur de sa nappe, sinon les slicers la refusionneraient.
    """
    import numpy as np
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    n = len(faces)
    fwd, bwd, _ = pair_half_edges(vertices, faces)
    nxt = lambda h: (h // 3) * 3 + (h % 3 + 1) % 3      # coin a l'extremite de la demi-arete
    # Demi-arete f: a->b, g: b->a. Coin de f en a == coin de g en a (extremite de g), idem en b.
    rows, cols = np.r_[fwd, nxt(fwd)], np.r_[nxt(bwd), bwd]
    graph = coo_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(3 * n, 3 * n))
    ncomp, label = connected_components(graph, directed=False)
    original = faces.reshape(-1)
    new_vertices = np.empty((ncomp, 3)); new_vertices[label] = vertices[original]
    new_faces = label.reshape(n, 3)
    source = np.empty(ncomp, dtype=np.int64); source[label] = original
    split = np.bincount(source, minlength=len(vertices))[source] > 1
    tri = new_vertices[new_faces]
    normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])   # ponderees par l'aire
    fan = np.zeros((ncomp, 3)); np.add.at(fan, new_faces.reshape(-1), np.repeat(normals, 3, axis=0))
    length = np.linalg.norm(fan, axis=1, keepdims=True)
    move = split & (length[:, 0] > 0)
    new_vertices[move] -= gap * fan[move] / length[move]
    return new_vertices, new_faces, int(split.sum())


def split_pinched_edges(vertices, faces, gap):
    """Aretes encore partagees par 4+ faces (sommets non dedoublables) : chaque paire de faces
    recoit son propre point milieu, en retrait vers l'interieur de sa nappe."""
    import numpy as np
    fwd, bwd, multiple = pair_half_edges(vertices, faces)
    fwd, bwd = fwd[multiple], bwd[multiple]
    if not len(fwd):
        return vertices, faces, 0
    def corners(h):
        f, k = h // 3, h % 3
        return f, faces[f, k], faces[f, (k + 1) % 3], faces[f, (k + 2) % 3]
    f, a, b, cf = corners(fwd)
    g, _, _, cg = corners(bwd)                           # g : b->a, sommet oppose cg
    # Un triangle touchant deux aretes pincees ne doit etre coupe qu'une fois par passe :
    # on ne garde que les paires dont les deux triangles sont libres (make_manifold repasse).
    used = np.bincount(np.r_[f, g], minlength=len(faces))
    free = (used[f] == 1) & (used[g] == 1)
    if not free.any():
        free[0] = True
    f, a, b, cf, g, cg = f[free], a[free], b[free], cf[free], g[free], cg[free]
    va, vb = vertices[a], vertices[b]
    nf = np.cross(vb - va, vertices[cf] - va); ng = np.cross(va - vb, vertices[cg] - vb)
    inward = (nf / np.linalg.norm(nf, axis=1, keepdims=True)
              + ng / np.linalg.norm(ng, axis=1, keepdims=True))
    inward /= np.maximum(np.linalg.norm(inward, axis=1, keepdims=True), 1e-12)
    mid = np.arange(len(vertices), len(vertices) + len(f))
    vertices = np.vstack([vertices, (va + vb) / 2 - gap * inward])
    keep = np.ones(len(faces), bool); keep[f] = keep[g] = False
    faces = np.vstack([faces[keep],
                       np.c_[a, mid, cf], np.c_[mid, b, cf],      # f = (a, b, cf) coupee en deux
                       np.c_[b, mid, cg], np.c_[mid, a, cg]])     # g = (b, a, cg) coupee en deux
    return vertices, faces, len(f)


def make_manifold(vertices, faces, gap=0.002, min_fraction=0.01):
    """Retire les morceaux detaches de moins de `min_fraction` des faces du plus gros (eclats
    flottants inimprimables ; 0,1 % laissait passer un eclat de 3 000 faces a 1536), puis separe les nappes qui se touchent (aucun point ne bouge de
    plus de `gap`). Renvoie un maillage aux sommets fusionnes, comme relu depuis un STL."""
    import numpy as np
    import trimesh
    m = trimesh.Trimesh(vertices, faces, process=True)
    parts = m.split(only_watertight=False)
    biggest = max(len(p.faces) for p in parts)
    kept = [p for p in parts if len(p.faces) >= min_fraction * biggest]
    removed_area = float(sum(p.area for p in parts if len(p.faces) < min_fraction * biggest))
    m = trimesh.util.concatenate(kept)
    kept_extents = m.extents.tolist()
    v, f, moved = split_vertices(np.asarray(m.vertices), np.asarray(m.faces, dtype=np.int64), gap)
    m = trimesh.Trimesh(v, f, process=True)                 # fusion comme a la relecture d'un STL
    pinched = 0
    for _ in range(10):                                     # jusqu'a ce qu'il ne reste rien
        v, f, count = split_pinched_edges(np.asarray(m.vertices), np.asarray(m.faces, dtype=np.int64), gap)
        m = trimesh.Trimesh(v, f, process=True)
        pinched += count
        if not count:
            break
    return m, dict(
        fragments_removed=len(parts) - len(kept), fragments_area_mm2=round(removed_area, 3),
        kept_extents_mm=kept_extents, vertices_split=moved, edges_split=pinched)


def repair():
    import numpy as np
    import trimesh

    original = trimesh.load_mesh(RAW_STL, process=True)
    before = mesh_stats(original)
    record('cleaning', file='repair_report.json', before=before)
    # Le dual contouring laisse des aretes a 4 faces (nappes qui se touchent) ; les passes CuMesh
    # en doublaient le nombre. Reparation CPU : retrait des fragments, puis separation des nappes
    # de 2 microns. Teste sur un maillage TRELLIS 1024 : 19 786 aretes -> 0, etanche, 37 s.
    candidate, repair_info = make_manifold(np.asarray(original.vertices),
                                           np.asarray(original.faces, dtype=np.int64))
    if candidate.volume < 0:
        candidate.invert()
    # Cavites fermees a l'interieur (coquilles a volume negatif) : la figurine est remplie. Une
    # bulle piege la resine et empeche le socle (capitaine hobgobelin du 2026-11-27 : 48 mm3).
    # Volume signe de chaque morceau sans le copier (split() sature la memoire a 6 M de faces).
    labels = trimesh.graph.connected_component_labels(candidate.face_adjacency, len(candidate.faces))
    if labels.max() > 0:
        tri = candidate.triangles
        signed = np.einsum('ij,ij->i', tri[:, 0], np.cross(tri[:, 1], tri[:, 2])) / 6.0
        volumes = np.bincount(labels, weights=signed)
        cavities = np.flatnonzero(volumes < 0)
        repair_info['cavities_filled'] = int(len(cavities))
        if len(cavities):
            keep = ~np.isin(labels, cavities)
            candidate = trimesh.Trimesh(candidate.vertices, candidate.faces[keep], process=True)
        del tri, signed, labels
    candidate_path = OUT / f'{SLUG}-repair-candidate-{SIZE_TAG}.stl'
    candidate.export(candidate_path)
    # Valide le STL exact, apres fusion des sommets coincidents.
    delivered = trimesh.load_mesh(candidate_path, process=True)
    # La relecture supprime des triangles degeneres et peut ouvrir des trous microscopiques
    # (nain 1536 avec projection : 4 trous de moins de 0,06 mm) : on les bouche et on revalide.
    delivered, holes = close_small_holes(delivered)
    if holes:
        delivered.export(candidate_path)
        delivered = trimesh.load_mesh(candidate_path, process=True)
    repair_info['holes_closed'] = holes
    after = mesh_stats(delivered)
    np.random.seed(42)
    p0, _ = trimesh.sample.sample_surface(original, 3000)
    p1, _ = trimesh.sample.sample_surface(delivered, 3000)
    d0 = trimesh.proximity.closest_point(delivered, p0)[1]
    d1 = trimesh.proximity.closest_point(original, p1)[1]
    # Tolerances calibrees a 0.3 mm / 0.5 mm pour 100 mm, mises a l'echelle.
    p95_limit, extent_limit = 0.003 * SIZE, 0.005 * SIZE
    # Encombrement compare a l'original SANS les eclats retires : une poussiere de 2 a 12 triangles
    # (aire nulle) isolee a 21 mm du corps agrandissait la boite de l'original et bloquait la figurine
    # (harfang du 2026-12-11, enfant du 2026-12-10). Une vraie perte se voit a l'aire retiree.
    kept_extents = np.asarray(repair_info.pop('kept_extents_mm'))
    drift = dict(original_to_repair_p95_mm=float(np.percentile(d0, 95)),
                 repair_to_original_p95_mm=float(np.percentile(d1, 95)),
                 sampled_max_mm=float(max(d0.max(), d1.max())),
                 max_extent_change_mm=float(np.abs(kept_extents - delivered.extents).max()),
                 fragments_extent_change_mm=float(np.abs(original.extents - kept_extents).max()),
                 fragments_area_limit_mm2=round(0.01 * float(original.area), 1),
                 p95_limit_mm=p95_limit, extent_limit_mm=extent_limit, samples_per_direction=3000)
    topology_ok = bool(delivered.is_volume and after['nonmanifold_edges'] == 0)
    shape_ok = bool(max(drift['original_to_repair_p95_mm'], drift['repair_to_original_p95_mm']) <= p95_limit
                    and drift['max_extent_change_mm'] <= extent_limit
                    and repair_info['fragments_area_mm2'] <= drift['fragments_area_limit_mm2'])
    if topology_ok and shape_ok:
        delivered.export(REPAIRED_STL)
        candidate_path.unlink(missing_ok=True)
    after['repair'] = repair_info
    base = None
    # Le socle (union manifold3d) prend ~11 Go a 6 M de triangles : on libere d'abord le reste.
    del original, candidate
    import gc
    gc.collect()
    if BASE_MM > 0:
        base = (add_base(delivered, BASE_MM) if topology_ok and shape_ok
                else dict(skipped='reparation non validee : pas de socle'))
    record('TOPOLOGY_AND_SAMPLED_DRIFT_PASS' if topology_ok and shape_ok else 'NEEDS_REVIEW',
           file='repair_report.json', before=before, after=after, drift=drift,
           topology_ok=topology_ok, sampled_shape_check_ok=shape_ok, print_validated=False,
           base=base,
           note="Pas de slicer, d'epaisseur, d'auto-intersection ni de test d'impression physique.")


def close_small_holes(mesh, max_edges=30):
    """Bouche les petits trous (boucles de bord de max_edges aretes au plus) par un eventail de
    triangles oriente comme le reste du maillage. Renvoie (maillage, nombre de trous bouches)."""
    import numpy as np
    import trimesh
    faces = np.asarray(mesh.faces)
    half = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    key = np.sort(half, axis=1)
    _, inverse, counts = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    border = half[counts[inverse.ravel()] == 1]          # demi-aretes de bord, sens des faces
    following = {int(a): int(b) for a, b in border}
    new_faces, closed, seen = [], 0, set()
    for start in list(following):
        if start in seen:
            continue
        loop, v = [], start
        while v not in seen and v in following and len(loop) <= max_edges:
            seen.add(v); loop.append(v); v = following[v]
        if v != start or not 3 <= len(loop) <= max_edges:
            continue
        # aretes du trou parcourues a l'envers : triangles (v0, v[i+1], v[i])
        new_faces += [[loop[0], loop[i + 1], loop[i]] for i in range(1, len(loop) - 1)]
        closed += 1
    if not new_faces:
        return mesh, 0
    # Un eventail peut recouvrir exactement un triangle existant (trou deja borde par une face
    # en double) : les triangles presents deux fois s'annulent (production du 2026-11-25).
    faces = np.vstack([faces, new_faces])
    _, inverse, counts = np.unique(np.sort(faces, axis=1), axis=0, return_inverse=True, return_counts=True)
    faces = faces[counts[inverse.ravel()] == 1]
    return trimesh.Trimesh(mesh.vertices, faces, process=True), closed


def add_base(figure, diameter, height=3.2, bevel=0.8, sink=0.6):
    """Socle rond biseaute, fusionne sous les pieds (union booleenne manifold3d).

    La figurine est centree sur ses pieds (sommets des 2 mm du bas) et enfoncee de `sink` mm
    dans le socle pour une fusion franche. Ecrit BASE_STL seulement si le resultat est un
    volume unique, etanche et manifold.
    """
    import numpy as np
    import trimesh
    radius = diameter / 2
    disc = trimesh.creation.revolve(
        [[0, 0], [radius, 0], [radius, height - bevel], [radius - bevel, height], [0, height]],
        sections=128)
    figure = figure.copy()
    bottom = figure.bounds[0][2]
    feet = figure.vertices[figure.vertices[:, 2] < bottom + 2.0]
    cx, cy = (feet[:, :2].min(0) + feet[:, :2].max(0)) / 2
    figure.apply_translation([-cx, -cy, height - sink - bottom])
    feet_radius = float(np.linalg.norm(feet[:, :2] - [cx, cy], axis=1).max())
    merged = trimesh.boolean.union([figure, disc], engine='manifold')
    # Morceaux apres l'union, sans split() (memoire a 6 M de faces) :
    # - micro-eclats de pointes qui effleurent le socle (loup du 2026-11-24 : 20 a 120 faces) ;
    # - poches d'air fermees entre le socle et un rocher genere sous les pieds (chevalier
    #   spectral du 2026-12-03 : 239 mm3, volume negatif). On les retire : la piece est pleine.
    labels = trimesh.graph.connected_component_labels(merged.face_adjacency, len(merged.faces))
    removed = dict(fragments=0, air_pockets=0)
    if labels.max() > 0:
        counts = np.bincount(labels)
        tri = merged.triangles
        volumes = np.bincount(labels, weights=np.einsum('ij,ij->i', tri[:, 0],
                                                         np.cross(tri[:, 1], tri[:, 2])) / 6.0)
        # Petit = peu de faces OU peu de volume : une piece tres detaillee mais minuscule, detachee
        # dans un casque creux (armure animee du 2026-11-29 : 274 000 faces, 0,6 mm3).
        small = (counts < 0.01 * counts.max()) | (np.abs(volumes) < 0.01 * volumes.max())
        pockets = (volumes < 0) & ~small
        removed = dict(fragments=int(small.sum()), air_pockets=int(pockets.sum()))
        keep = ~np.isin(labels, np.flatnonzero(small | pockets))
        merged = trimesh.Trimesh(merged.vertices, merged.faces[keep], process=True)
        del tri
    stats = mesh_stats(merged)
    ok = bool(merged.is_volume and stats['nonmanifold_edges'] == 0
              and len(merged.split(only_watertight=False)) == 1)
    if ok:
        merged.export(BASE_STL)
    return dict(removed=removed, diameter_mm=diameter, height_mm=height, feet_radius_mm=round(feet_radius, 2),
                feet_overhang=feet_radius > radius - bevel, ok=ok, stl=BASE_STL.name if ok else None,
                total_height_mm=round(float(merged.extents[2]), 2), faces=stats['faces'])


# --------------------------------------------------------------------------- point d'entree

STAGES = dict(job=run_job, image=make_image, argile=make_clay, infer=infer, repair=repair)

if __name__ == '__main__':
    stage = os.environ.get('STL_STAGE')
    try:
        if stage:
            STAGES[stage]()
        elif JOB['mode'] == 'prepare_env':
            prepare_env()
        elif JOB['mode'] == 'prepare_models':
            prepare_models()
        else:
            bootstrap()
    except Exception as exc:
        traceback.print_exc()
        (OUT / f'error_{stage or "bootstrap"}.txt').write_text(traceback.format_exc())
        if stage != 'repair':
            record('failed', stage=stage or 'bootstrap', error=f'{type(exc).__name__}: {exc}')
        raise
