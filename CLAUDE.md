# STL Factory — contexte pour Claude Code

Pipeline texte/image → STL imprimable, exécuté sur Kaggle (GPU T4 16 Go, Python 3.10 en venv uv).
Répondre en français.

## Architecture
- `kernel/main.py` : kernel Kaggle en un seul fichier (Kaggle n'accepte qu'un fichier de code).
  Il se relance lui-même avec `STL_STAGE` = `image` → `infer` → `repair` pour libérer la VRAM entre les étapes.
  - `image` : SDXL + VAE fp16-fix → `reference.png` (mode texte uniquement)
  - `infer` : TRELLIS.2-4B, révision `75fbf018…`, cascade 512→1024, encodeur DINOv3 officiel
    lu depuis un dataset Kaggle privé (taille vérifiée), remeshing CuMesh patché par blocs (`patched_source`).
    Ce remeshing part d'une distance non signée : il laisse une peau double de ~0,01 mm (STL creux, non
    imprimable). `solidify` la remplit (voxels 0,05 mm, fentes < 1,6 mm bouchées, surface nets recollée
    sur la peau, `plein`/`fermeture_mm` ; intérieur ouvert par un trou rempli s'il est presque enfermé et
    bordé de peau mince, `fill_enclosed`/`interieur` ; feuilles < 0,5 mm épaissies à 0,6 mm,
    `thicken_sheets`/`epaisseur_min_mm` ; validé sur Kaggle le 2026-12-12), puis débruitage qui garde les arêtes (`denoise_mesh` : filtrage bilatéral des normales), traits nets
    (`sharpen_geometry`, `nettete` = 3 : masque flou sur la forme, adouci le long de la surface)
    puis détails de l'image (`transfer_image_details`, 0,12 mm : caméra retrouvée par la silhouette de
    `conditioning.png`, détails fins de l'image recalés et reportés sur la face visible)
    puis finition légère (`denoise_mesh`) et allègement CuMesh à 2,5 M de triangles (`faces_finales`)
  - `repair` (CPU) : retrait des fragments, puis `make_manifold` sépare de 2 µm les nappes qui se touchent
    (arêtes à 4 faces du dual contouring), puis contrôle de dérive (p95 ≤ 0,3 % de la taille ; encombrement comparé à l'original sans les
    éclats retirés, aire retirée ≤ 1 %) → `*-repaired-*.stl`.
    Les passes CuMesh doublaient les arêtes non-manifold : ne pas les remettre sans test.
  - Sortie TRELLIS.2 déjà en Z vers le haut : pas de rotation, objet posé sur Z = 0.
- `kernel/build_wheels.py` : kernel Kaggle qui compile les 4 wheels (CUDA 12.4 installé par le kernel, car l'image
  Kaggle a nvcc 13) pour le dataset `trellis2-compiled-wheels`.
- `stl_factory.py` : lanceur local (CLI `kaggle`). `--jusqua image` teste SDXL seul, sans dataset.
  `--style miniature` (prompt figurine + socle `add_base`, union manifold3d), `--variantes N` (planche d'images, sans 3D).
  Dans un lot, `"variantes": N` sur un élément en fait une planche à côté de la 3D des autres : la production
  quotidienne n'a qu'une session GPU (3D du jour + planches du lendemain), car les T4 de Kaggle restent parfois
  des heures en file (`QUEUED`) alors qu'un envoi neuf part souvent en quelques minutes ; au-delà de 30 min,
  `stl_factory.py relancer` renvoie le même travail en session neuve sur `stl-factory-2` (la CLI ne sait pas annuler).
  `--hors-ligne` (expérimental, kernels `preparer-hors-ligne` refaits le 2026-12-12) : sans Internet, modèles
  copiés sur le disque local ; pas validé de bout en bout, et il attend en file autant que le mode normal.
  `--style noel-gris` (thème en cours depuis le 2026-12-05 : figurines de Noël, 60 mm, socle 40 ; statuettes
  grises depuis le 2026-12-18, le style `noel` reste disponible) ; idées dans
  `catalogue/idees.txt`, ancien thème fantasy dans `catalogue/idees-fantasy.txt`.
  Les suffixes de `STYLES` doivent rester courts : SDXL tronque à 75 tokens (miniature = 31 tokens ; noel-gris :
  préfixe 7 + suffixe 33, il reste 35 tokens pour le sujet, à compter avec `outils/compter_tokens.py`). Il intègre le travail dans la ligne `JOB = {}  # @@JOB@@`,
  pousse le kernel, attend la fin et télécharge les sorties dans `resultats/`.

## Contraintes
- Pas de GPU en local : le code de `kernel/main.py` ne s'exécute que sur Kaggle. En local, vérifier avec
  `python -m py_compile` et `python stl_factory.py texte "..." --dry-run`.
- Datasets privés requis : `<user>/trellis2-compiled-wheels` (wheels cumesh, o_voxel, flex_gemm, nvdiffrast)
  et `<user>/dinov3-official-encoder`.
- Ne pas toucher aux chaînes recherchées par `patched_source()` : elles doivent correspondre exactement
  à la source de la wheel cumesh installée.
- MeshFix plantait (segfault) à 1024 sur ce type de maillage : ne pas le réactiver sans test.
- Validé de bout en bout sur Kaggle (troll, 23/11/2026) : ~12 min après installation, pic GPU 5,2 Go.
  La réparation CPU et l'orientation ont été validées en local sur ce maillage, pas encore dans un run Kaggle.
- Encodeur DINOv3 : copie publique `camenduru/dinov3-vitl16-pretrain-lvd1689m` (12 miroirs identiques ; empreinte
  différente du dépôt officiel actuel, accès officiel non obtenu). Licence DINOv3 de Meta.

## Idées suivantes
- Interface Gradio (lancement + aperçu 3D)
- File d'attente pour plusieurs travaux
- Épaissir aussi les tiges et détails fins de 0,5 à 0,8 mm (les feuilles < 0,5 mm le sont depuis le 2026-12-12)
- Détourage : BiRefNet a effacé le tronc en bois du harfang (2026-12-11) ; comparer son masque au fond uni de SDXL
