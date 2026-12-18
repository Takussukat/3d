# Production quotidienne : 4 figurines du thème en cours

**Thème en cours : NOËL** (depuis le 2026-12-05), style `noel-gris` : statuettes grises, adoptées le
2026-12-18 sur décision de l'utilisateur (le style `noel`, plus coloré, reste disponible). Le thème est
défini par `catalogue/idees.txt` et `THEME_STYLE` ci-dessous ; l'ancien thème fantasy JDR (style
`miniature`) est archivé dans `catalogue/idees-fantasy.txt`.

`THEME_STYLE=noel-gris`

Procédure suivie chaque jour par la session automatique (tâche planifiée à 01:37, heure de Paris).
Tout se passe dans le dépôt, sur la branche de travail. **Une seule session GPU Kaggle par jour**
(depuis le 2026-12-12) : la 3D des 4 figurines du jour, à partir des planches générées la veille, et
les planches des 4 figurines du lendemain. Durée : ~2 h, dont ~1 h 30 de GPU (mesuré le 2026-12-12 :
1 h 29, soit ~10 h sur le quota de 30 h par semaine), plus l'attente éventuelle dans la file Kaggle.
`DATE` = date du jour (AAAA-MM-JJ), `VEILLE` = la date de la veille. Les commandes longues se lancent
en arrière-plan et se suivent avec `python stl_factory.py statut`.

## 0. Préparation de la session

```bash
pip install -q kaggle trimesh fast-simplification manifold3d scipy pillow rtree embreex matplotlib
export PATH="$PWD/outils:$PATH" KAGGLE_USERNAME=yassineblhr   # outils/kaggle : CLI adaptée au proxy
(cd outils/rendu && npm install --silent)
kaggle kernels list --mine | head -3                         # vérifie l'accès
```

Si Kaggle répond 401/403 ou « no rule allows host », s'arrêter et le signaler : jeton ou réseau à
corriger dans l'environnement « 3d ». Exception : `kaggle datasets status yassineblhr/figurines-DATE`
répond 403 (« Permission 'datasets.get' was denied ») quand ce dataset n'existe pas encore, ce qui est
le cas normal avant la publication (« ready » = déjà publié) ; le jeton est bon si `kaggle kernels status`
répond.

**Kaggle : pas de rafale d'appels au démarrage.** Le 17/12, 7 appels en quelques secondes (3 `kernels
status`, 3 pages de `datasets list`, puis des essais) ont déclenché une limite de débit (429, `Retry-After`
jusqu'à 950 s, prolongé par chaque essai) sur les appels `datasets` : le lot est parti à 01:34 UTC au lieu
de 00:42. Au démarrage : un appel à la fois, 5 s d'écart au moins, une seule page de `datasets list`, et
en cas de 429 ne rien refaire pendant le délai (`curl -si -X POST ... | grep Retry-After` le donne ;
les appels `kernels` restent possibles). La garde du jour se vérifie avec un seul
`kaggle datasets status yassineblhr/figurines-DATE`.

## Kaggle en file d'attente (QUEUED)

Un kernel GPU peut rester `QUEUED` des heures, sans erreur (08/12, 09/12, 12/12), alors qu'un envoi
neuf démarre souvent en quelques minutes. Le 12/12 : sessions bloquées à 06:54 (annulée à 10:10), 10:13
(70 min) et 15:24 (encore en file à 17:50), pendant que des envois neufs démarraient en 1 à 3 min (11:27,
11:46, 17:47, ce dernier sur un autre kernel alors que celui de 15:24 restait bloqué). Ce n'est donc pas
seulement un manque de GPU : une session peut rester coincée dans la file. Les kernels CPU démarrent
toujours aussitôt ; couper Internet (`--hors-ligne`) ne change rien. Le 14/12 la règle du secours a joué :
lot envoyé à 00:40 UTC sur `stl-factory` (resté en file 52 min, démarré à 01:32), renvoyé à 01:11 sur
`stl-factory-2` (démarré à 01:17, fini à 02:27) ; l'utilisateur a pu annuler le doublon. La nuit, la file était vide (lot
envoyé le 12/12 à 01:13, heure de Paris : démarré sans attente), d'où la tâche à 01:37.

Règle (la CLI ne sait pas annuler, seul kaggle.com le peut) :
- **En file depuis plus de 30 min** : envoyer le même travail en session neuve sur le kernel de secours,
  sans rien annuler : `python stl_factory.py relancer` (copie `build/stl-factory` vers `stl-factory-2` et
  l'envoie). Suivre les deux (une seule boucle pour les deux kernels) ; garder celui qui démarre le premier, et prévenir l'utilisateur une fois
  qu'il peut annuler l'autre sur kaggle.com (sinon il tournera plus tard pour rien, ~1 h 30 de quota).
  Si c'est le secours qui tourne : `python stl_factory.py --kernel stl-factory-2 recuperer --name lot-DATE`
  (le lendemain, les planches de la veille se récupèrent de même sur `stl-factory-2`).
- Si le secours reste lui aussi 30 min en file : ne plus rien envoyer, attendre, prévenir l'utilisateur.
- Suivi en arrière-plan par une boucle qui ne s'arrête que sur un état final (une erreur passagère de
  l'API, comme un 429, ne doit pas l'arrêter) :
  `while true; do s=$(kaggle kernels status yassineblhr/stl-factory 2>/dev/null | grep -o 'KernelWorkerStatus\.[A-Z_]*'); echo "$(date +%T) ${s:-inconnu}"; case "$s" in *COMPLETE*|*ERROR*|*CANCEL*) break;; esac; sleep 300; done`
- Une tâche d'arrière-plan est arrêtée au bout de 2 h : programmer aussi un rappel dans la session
  (`send_later`, toutes les 30 min) qui vérifie l'état et relance le suivi s'il s'est arrêté.
- Pas d'appels à l'API Kaggle en rafale : un seul suivi à la fois, toutes les 5 min (le 12/12, plusieurs
  suivis et diagnostics en même temps ont déclenché des erreurs 429 « Too Many Requests » pendant des minutes).
- Noter dans le compte rendu le temps passé en file (heure d'envoi, heure de démarrage).

Si la publication échoue (processus tué, code 137), le dire aussitôt.

## 1. Historique et garde

**Historique** : la référence est Kaggle, pas seulement Git (une session planifiée peut ne pas
avoir le droit de pousser). Lister `kaggle datasets list --mine -s figurines` ; pour chaque dataset
`figurines-AAAA-MM-JJ` absent de `catalogue/historique.csv`, lire ses figurines avec
`kaggle datasets download yassineblhr/figurines-AAAA-MM-JJ -f index.json -p build/historique`
et les considérer comme publiées (les ajouter à l'historique local).

**Garde** : si le dataset `figurines-DATE` existe déjà sur Kaggle, ou si `catalogue/historique.csv`
contient des lignes datées DATE, la production du jour est faite : ne rien lancer, le dire dans le
compte rendu et s'arrêter. Si le lot de la veille tourne encore (ou attend en file), attendre sa fin
sans rien envoyer sur `stl-factory` : il contient les planches du jour.

## 2. Les planches du jour (générées la veille)

Les planches des 4 figurines du jour sont sorties avec le lot de la veille :
`resultats/lot-VEILLE/<slug>/planche.png` et `variantes/graine-*.png` (les dossiers qui ont une
`planche.png` ; les autres sont les figurines publiées la veille). Le `summary.json` de chaque
planche donne le nom, le prompt, `size_mm` et `base_mm` de la figurine.

Si ces dossiers manquent en local (conteneur neuf) : `python stl_factory.py recuperer --name lot-VEILLE`
**avant tout nouvel envoi** sur `stl-factory` (la commande prend la sortie de la dernière version).
Après un autre envoi, prendre la version voulue : `kaggle kernels output yassineblhr/stl-factory/<version>
-p resultats/lot-VEILLE`. Ne jamais faire d'essai sur le kernel `stl-factory` (`--kernel stl-factory-essai`).

Pas de planches de la veille (premier jour, lot de la veille en échec) : choisir les 4 figurines du
jour comme à la section 4, les écrire dans `build/jour/planches.json` (sans `"variantes"`), puis lancer
d'abord les planches seules ; deux sessions GPU ce jour-là, planches dans `resultats/planches-DATE` :

```bash
python stl_factory.py lot build/jour/planches.json --name planches-DATE --variantes 6 --style noel-gris --no-wait
```

## 3. Choisir la meilleure variante de chaque figurine

`planche.png` sert d'aperçu ; le choix se fait en ouvrant **chaque** `variantes/graine-*.png` en
grand (1024 px) : sur les vignettes de la planche, le troisième bras du santon du 2026-12-11 est
passé inaperçu. Pour chaque variante, compter à voix haute dans le raisonnement : 1 tête, 2 bras,
2 mains, 2 jambes (4 pattes pour un animal) ; suivre chaque bras de l'épaule à la main ; vérifier
que chaque main tient ce que dit le prompt et que l'accessoire demandé est là. Une seule erreur
d'anatomie = variante rejetée, même si elle est la plus belle. Critères, dans l'ordre :
1. une seule figurine, entière (pieds et tête visibles), de face ou de trois-quarts ;
2. anatomie correcte (comptage ci-dessus), arme ou accessoire cohérent ;
3. silhouette lisible et **élancée** (bras et jambes détachés du corps, pas un bloc compact),
   membres et accessoires assez épais, peu d'éléments fins détachés ;
4. fond uni sans décor ; à qualité égale, préférer une variante sans socle généré
   (SDXL en dessine souvent un malgré le négatif ; il se retrouve alors sur notre socle rond) ;
5. à qualité égale, l'image la **plus grise** : la peinture (damier, taches, galons) est reportée sur la
   figurine en faux relief par l'étape « détails de l'image » (damier de la culotte du pantin, 2026-12-12).

Si aucune variante n'est correcte, écarter la figurine du jour (3 au lieu de 4, le noter).
Commencer `build/jour/lot.json` par la 3D du jour : chemin absolu de l'image choisie, et `size`/`socle`
de la planche (`size_mm`/`base_mm` de son `summary.json`) quand ils diffèrent du défaut du style :

```json
[{"name": "Gobelin archer", "image": "/home/user/3d/resultats/lot-VEILLE/gobelin-archer/variantes/graine-44.png", "seed": 44},
```

## 4. Choisir les 4 figurines du lendemain

- Lire `catalogue/historique.csv` (déjà publiées) et `catalogue/idees.txt`.
- Prendre 4 concepts **jamais publiés**, ni parmi les figurines du jour, de **catégories différentes**
  (Noël : personnage, crèche, animal, décoration, objet). Si la liste s'épuise, inventer des concepts
  du même thème et les ajouter à `idees.txt`. Jamais de personnage protégé (Rudolph, Frosty, Grinch,
  personnages de films ou de marques, Warhammer, Pokémon…).
- **Formes élancées seulement** (finesse 1536 sur T4) : personnages ou animaux debout, membres
  visibles, du vide autour du corps. Jamais de sujet massif et compact (maison, chalet, animal assis
  tout rond, pile de cadeaux, tasse, lanterne) : il sature la mémoire GPU et est abandonné au bout de
  45 min (ourson polaire et chalet du 2026-12-06). Même un animal debout peut échouer : le coq de
  50 mm du 2026-12-18 (grand panache de queue, graine 45) est tombé en « CUDA out of memory » au
  décodage 1536 (14,3 Go utilisés sur 14,6, 21 min de calcul perdues) ; les 3 autres figurines du
  lot sont passées, et le lot n'en publie que 3.
- Pour chacun, un prompt anglais : le sujet, sa pose, ses accessoires, **sans mot de couleur** (red,
  golden, striped…) : SDXL peint alors la figurine ; sur 120 variantes du style `noel`, 1 sur 4 sortait
  franchement peinte. Le style `noel-gris` (matière grise en tête du prompt, couleurs en négatif),
  adopté le 2026-12-18, donnait 4 images grises sur 4 le 2026-12-12.
  Pas de mots de style (le style `THEME_STYLE` les ajoute). **35 tokens CLIP au plus** pour le sujet
  (environ 25 mots) : en `noel-gris`, le préfixe prend 7 tokens et le suffixe 33 sur les 75 que lit
  SDXL (40 pour le sujet en `noel`) ; au-delà, la fin du suffixe (fond uni, éclairage) est coupée.
  À vérifier avec `python outils/compter_tokens.py noel-gris --lot build/jour/lot.json`
  (`pip install transformers` : le tokenizer seul suffit). Préférer objets tenus près du corps,
  formes épaisses, pas de fumée, neige qui tombe, guirlandes lumineuses ni mèches fines.
- **Une action simple, deux mains au plus** : dire ce que fait chaque main (« holding a lantern in
  his right hand, left hand on his hip »). Jamais deux actions qui demandent trois mains : le santon
  du 2026-12-11 (« playing a flute with one hand and beating a drum ») est sorti avec trois bras.
  Pas d'instrument à deux mains avec un autre objet tenu.
- Taille et socle (`"size"`, `"socle"`) — Noël : 60 mm pour un personnage, 45–50 mm pour un animal
  ou un petit objet, 70–80 mm pour un sapin ou une maison ; socle 40 mm (50 pour les grandes
  pièces). Fantasy : 32 mm et socle 25 pour un humanoïde, 45–60 mm et 32–40 pour un grand.

Finir `build/jour/lot.json` par leurs planches (`"variantes": 6`) :

```json
 {"name": "Pere Noel a la hotte", "prompt": "a jolly santa claus carrying a big sack of presents over his shoulder, round belly, fur-trimmed coat, boots", "variantes": 6},
 {"name": "Renne", "prompt": "a reindeer with large antlers and a bell collar, standing", "size": 50, "socle": 40, "variantes": 6}]
```

## 5. Le lot du jour : 3D du jour et planches du lendemain (~1 h 45)

```bash
python stl_factory.py lot build/jour/lot.json --name lot-DATE --finesse 1536 --style noel-gris --no-wait
```

Une seule session GPU : la 3D des figurines du jour d'abord, puis les planches du lendemain
(~15 min). Résultat : `resultats/lot-DATE/<slug>/` pour chaque figurine et chaque planche.
Si `recuperer` s'arrête sur une erreur 502 de Kaggle (téléchargement coupé, dossiers manquants),
relancer la même commande : elle reprend (`kaggle kernels output yassineblhr/stl-factory -p resultats/lot-DATE`)
jusqu'à ce que chaque dossier du lot soit complet (le 12/12 : un seul essai de plus).

Finesse 1536 : barbes, gravures et textures nettement plus fines qu'en 1024 (comparaison du
2026-11-24), ~17 min par figurine, 7,9 Go de GPU.

Traits nets (par défaut, `--nettete 3`, depuis le 2026-12-07) : la forme elle-même est accentuée
(rainures, arêtes, bourrelets, au plus 0,06 mm) et ses facettes lissées, sans texture ni GPU en plus.
Pas de `--relief` : le relief tiré de la texture recopiait ses taches (grain « rouillé »).

Qualité vente (par défaut, depuis le 2026-12-07) : la forme passe par un débruitage qui garde les
arêtes (grain, escaliers de voxels, arêtes en dents de scie), les traits nets, les détails de l'image,
une finition légère, puis est allégée à 2,5 M de triangles (`--triangles`, ~125 Mo par STL au lieu de
~290, sans différence visible). Environ 4 min de calcul en plus par figurine. `--sans-debruitage`
pour comparer.

Détails de l'image (par défaut, `--details-image 0.12`, depuis le 2026-12-07) : les détails fins de
l'image de référence (laine, mèches de barbe, tissu, gravures) sont reportés sur la face visible de
la figurine, recalés sur sa forme. Vérifier dans `summary.json` (`details_image`) que l'alignement a
réussi (`iou` ≥ 0,8, sinon `skipped`) : sans alignement, la figurine reste celle de TRELLIS.

Volume plein (par défaut, depuis le 2026-12-07) : le remeshing de TRELLIS laissait une peau creuse
de ~0,01 mm (berger : 88 mm³ de matière, rien d'imprimable). La peau est maintenant remplie (voxels
de 0,05 mm, fentes de moins de 1,6 mm bouchées, surface recollée sur l'originale), ~2 min par
figurine. Vérifier dans `summary.json` que `plein.ok` est vrai et que `plein.volume_mm3` se compte
en milliers (berger 60 mm : ~7 500 mm³).

Intérieur ouvert et feuilles minces (par défaut, depuis le 2026-12-12) : quand la peau de TRELLIS a
un trou plus large que la fermeture (bas de robe ou de tutu, dessous du harfang), le remplissage
entrait par le trou et le corps restait une peau de 0,1 mm (5 figurines écartées « creuses » du 09
au 11/12). L'air presque enfermé (≥ 85 % des directions bloquées) et bordé surtout de peau mince
est maintenant rempli (`plein.interieur`) ; une fente entre deux volumes épais (bâton contre le
manteau) reste vide (`--sans-interieur` pour comparer). Les vraies feuilles de moins de 0,5 mm
(voiles de tutu, bords de cape), loin de tout volume épais, sont épaissies à ~0,6 mm
(`plein.feuilles`, `--epaisseur-min`, 0 = non). Validé sur Kaggle le 2026-12-12 (lot
`reprise-2026-12-11`) : ange, ballerine et santon au fagot, écartés creux, sortent pleins (surface
en feuille 0,2 à 1,7 % au lieu de 38 à 62 %) ; ~50 s de plus par figurine.

Vérifier pour chaque figurine `repair_report.json` : statut `TOPOLOGY_AND_SAMPLED_DRIFT_PASS` et
`base.ok = true` (depuis le 2026-12-12, l'encombrement est comparé à l'original sans les éclats
retirés : une poussière isolée à 21 mm du corps bloquait le harfang du 2026-12-11). Une figurine en échec n'est pas publiée (la signaler dans le compte rendu) ;
une figurine abandonnée faute de mémoire en 1536 n'est pas refaite en 1024.

## 6. Descriptions de vente

Pour chaque figurine réussie, écrire `resultats/lot-DATE/<slug>.description.txt` : 3 à 5 phrases
en français, vivantes, pour une fiche produit (qui est le personnage, son allure, son usage :
décoration de Noël, crèche, cadeau, objet à peindre ; en partie de jeu pour le thème fantasy),
sans promesse invérifiable (« testée à l'impression » est faux).

## 7. Publication sur Kaggle

```bash
python outils/publier.py resultats/lot-DATE --date DATE --planches resultats/lot-VEILLE --user yassineblhr
```

(`--planches resultats/planches-DATE` les jours où les planches ont été faites à part.) Les planches
du lendemain, dans le même lot, sont ignorées.

Crée le dataset privé `yassineblhr/figurines-DATE` (STL avec et sans socle, 4 rendus, fiche,
image d'origine, planche, carte de fragilité) et ajoute les lignes à `catalogue/historique.csv`.
Chaque STL passe le contrôle des parties fragiles (~2 min) : verdict solide / à surveiller / fragile
dans la fiche et `index.json`, carte `<slug>__fragilite.png` (orange 0,5 à 0,8 mm, rouge moins de
0,5 mm). Un STL creux n'est pas publié. Regarder au moins un rendu et la carte de fragilité par
figurine avant de conclure, et citer les verdicts dans le compte rendu.

## 8. Historique dans Git

```bash
git add catalogue/historique.csv catalogue/idees.txt
git commit -m "Figurines du DATE : <noms>"
git push -u origin claude/lucid-turing-9tgcqa
```

Seuls ces petits fichiers vont dans Git ; les STL et images restent sur Kaggle. Si le push est
refusé (403), le signaler sans s'y attarder : l'historique de référence est sur Kaggle (index.json).

## 9. Compte rendu

Message final : les figurines publiées (nom, hauteur, lien du dataset), celles écartées et
pourquoi, le temps GPU consommé, le temps passé en file Kaggle, les 4 figurines prévues pour le
lendemain, et une planche des rendus de face.

## 10. Lot supplémentaire à la demande (« génère un nouveau lot »)

Hors production de nuit, sans toucher au kernel `stl-factory` ni à son dataset d'entrée (le lot de
01:37 en dépend) : tout passe par le kernel `stl-factory-b` et le dataset `stl-factory-input-b`
(créés par `stl_factory.py` au premier envoi), et tout porte le suffixe `-b`. Fait les 13 et 15
décembre ; ~2 h de bout en bout, dont ~1 h 40 de GPU, à prendre sur le quota de 30 h par semaine.

1. 4 idées jamais publiées (`catalogue/idees.txt`, `catalogue/historique.csv`), écrites dans
   `build/jour/planches-c.json` (name, prompt, size, socle).
2. Planches, ~17 min :
   `python stl_factory.py --kernel stl-factory-b --input-dataset stl-factory-input-b lot build/jour/planches-c.json --name planches-DATE-b --variantes 6 --style noel-gris --no-wait`
   puis, une fois COMPLETE, `python stl_factory.py --kernel stl-factory-b recuperer --name planches-DATE-b`.
3. Choix des variantes en grand (section 3), puis `build/jour/lot-c.json` (name, image, seed, prompt,
   size, socle).
4. 3D, ~1 h 20 : même commande avec `lot build/jour/lot-c.json --name lot-DATE-b --finesse 1536 --style noel-gris`,
   puis `recuperer --kernel stl-factory-b --name lot-DATE-b`. La règle de la file d'attente (30 min,
   `python stl_factory.py --kernel stl-factory-b relancer`) vaut aussi ici.
5. Contrôle chiffré **et** rendus des 4 figurines (section 5), descriptions (section 6), puis
   `python -u outils/publier.py resultats/lot-DATE-b --date DATE-b --planches resultats/planches-DATE-b --user yassineblhr`
   → dataset `figurines-DATE-b`. Historique dans Git comme à la section 8.

Le style `noel-gris` (statuette grise, sans mot de couleur dans les prompts) donne des images plus
sobres que `noel` ; depuis le 2026-12-18, c'est aussi le style de la production de nuit.
