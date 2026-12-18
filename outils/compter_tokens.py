"""Compte les tokens CLIP d'un prompt de figurine, avec le préfixe et le suffixe de son style.

SDXL ne lit que 75 tokens et ignore la suite : le prompt complet est préfixe + sujet + suffixe
(kernel/main.py), donc ce qui saute en cas de dépassement, c'est la fin du suffixe (fond uni,
éclairage). En `noel-gris` le préfixe prend 7 tokens et le suffixe 33 : il reste 35 tokens pour le
sujet (40 en `noel`).

  python outils/compter_tokens.py noel-gris "christmas elf girl standing, pointed hat" ["autre sujet" ...]
  python outils/compter_tokens.py noel-gris --lot build/jour/lot.json     # champ "prompt" de chaque élément

Code de sortie 1 si un prompt dépasse 75 tokens. Les styles sont lus dans le bloc STYLES de
kernel/main.py : le compte suit toujours le kernel. Demande `pip install transformers` (le tokenizer
seul suffit, pas torch) et l'accès à huggingface.co.
"""
import argparse
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
LIMITE = 75


def styles():
    source = (ROOT / 'kernel' / 'main.py').read_text(encoding='utf-8')
    debut = source.index('STYLES = dict(')
    fin = source.index("if JOB['style'] not in STYLES")
    espace = {}
    exec(source[debut:fin], espace)        # que des dict(...) et des chaînes : rien d'autre du kernel n'est utilisé
    return espace['STYLES']


def main():
    tous = styles()
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('style', choices=sorted(tous))
    parser.add_argument('sujets', nargs='*', help='prompts à compter')
    parser.add_argument('--lot', type=pathlib.Path, help='JSON du lot : compte le "prompt" de chaque élément')
    args = parser.parse_args()
    sujets = list(args.sujets)
    if args.lot:
        sujets += [item['prompt'] for item in json.loads(args.lot.read_text(encoding='utf-8')) if item.get('prompt')]
    if not sujets:
        parser.error('aucun prompt à compter')

    from transformers import CLIPTokenizer
    tokenizer = CLIPTokenizer.from_pretrained('openai/clip-vit-large-patch14')

    def compter(texte):
        return len(tokenizer(texte)['input_ids']) - 2          # sans les jetons de début et de fin

    style = tous[args.style]
    prefixe, suffixe = style.get('prefix', ''), style['suffix']
    place = LIMITE - compter(prefixe) - compter(suffixe)
    print(f"{args.style} : préfixe {compter(prefixe)} + suffixe {compter(suffixe)} tokens, "
          f"il reste {place} tokens pour le sujet")
    depasse = False
    for sujet in sujets:
        total = compter(prefixe + sujet.strip().rstrip('.') + suffixe)     # même assemblage que le kernel
        etat = 'ok' if total <= LIMITE else f'TROP LONG (+{total - LIMITE})'
        depasse = depasse or total > LIMITE
        print(f'{total:3d} tokens (sujet {total - compter(prefixe) - compter(suffixe):2d}) {etat} | {sujet[:90]}')
    sys.exit(1 if depasse else 0)


if __name__ == '__main__':
    main()
