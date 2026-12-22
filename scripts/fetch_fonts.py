"""Vendor the document fonts (documents/fonts) from github.com/google/fonts.

Every family is open-licensed (OFL) and has Latin + Cyrillic. Variable fonts are cut into static
weights: Pango picks a static face reliably, and each face embeds in the PDF as a normal subset.

    python scripts/fetch_fonts.py        # needs fonttools; only missing files are fetched
"""
import io
import os
import time
import urllib.parse
import urllib.request

from fontTools.ttLib import TTFont
from fontTools.varLib import instancer

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'documents', 'fonts')
RAW = 'https://raw.githubusercontent.com/google/fonts/main/ofl/'

# (folder, file, weights) for variable fonts; weights=None copies a static file as is.
FONTS = [
    ('inter', 'Inter[opsz,wght].ttf', [400, 500, 600, 700, 800]),
    ('inter', 'Inter-Italic[opsz,wght].ttf', [400]),
    ('montserrat', 'Montserrat[wght].ttf', [400, 500, 600, 700, 800]),
    ('manrope', 'Manrope[wght].ttf', [400, 500, 600, 700, 800]),
    ('golostext', 'GolosText[wght].ttf', [400, 500, 600, 700]),
    ('rubik', 'Rubik[wght].ttf', [400, 500, 700, 800]),
    ('playfairdisplay', 'PlayfairDisplay[wght].ttf', [400, 600, 700, 900]),
    ('playfairdisplay', 'PlayfairDisplay-Italic[wght].ttf', [400]),
    ('lora', 'Lora[wght].ttf', [400, 500, 600, 700]),
    ('lora', 'Lora-Italic[wght].ttf', [400]),
    ('cormorant', 'Cormorant[wght].ttf', [400, 500, 600, 700]),
    ('cormorant', 'Cormorant-Italic[wght].ttf', [500]),
    ('oswald', 'Oswald[wght].ttf', [400, 500, 600, 700]),
    ('unbounded', 'Unbounded[wght].ttf', [400, 600, 700, 800]),
    ('jetbrainsmono', 'JetBrainsMono[wght].ttf', [400, 700]),
    ('caveat', 'Caveat[wght].ttf', [400, 700]),
    ('marckscript', 'MarckScript-Regular.ttf', None),
    ('ptserif', 'PT_Serif-Web-Regular.ttf', None), ('ptserif', 'PT_Serif-Web-Bold.ttf', None),
    ('ptserif', 'PT_Serif-Web-Italic.ttf', None), ('ptserif', 'PT_Serif-Web-BoldItalic.ttf', None),
    ('ptsans', 'PT_Sans-Web-Regular.ttf', None), ('ptsans', 'PT_Sans-Web-Bold.ttf', None),
    ('ptsans', 'PT_Sans-Web-Italic.ttf', None), ('ptsans', 'PT_Sans-Web-BoldItalic.ttf', None),
    # Same letter widths as Calibri: what a slide or Word file set in Calibri will look like.
    ('carlito', 'Carlito-Regular.ttf', None), ('carlito', 'Carlito-Bold.ttf', None),
    ('carlito', 'Carlito-Italic.ttf', None), ('carlito', 'Carlito-BoldItalic.ttf', None),
]


def fetch(path, tries=5):
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(RAW + urllib.parse.quote(path), timeout=60) as r:
                return r.read()
        except OSError:
            if attempt == tries - 1:
                raise
            time.sleep(2 * (attempt + 1))


def main():
    os.makedirs(OUT, exist_ok=True)
    licensed = set()
    for folder, name, weights in FONTS:
        stem = name.split('[')[0]
        outputs = [name] if weights is None else [f'{stem}-{w}.ttf' for w in weights]
        if all(os.path.exists(os.path.join(OUT, o)) for o in outputs):
            continue
        if folder not in licensed:
            with open(os.path.join(OUT, f'OFL-{folder}.txt'), 'wb') as f:
                f.write(fetch(f'{folder}/OFL.txt'))
            licensed.add(folder)
        data = fetch(f'{folder}/{name}')
        if weights is None:
            with open(os.path.join(OUT, name), 'wb') as f:
                f.write(data)
            print(name)
            continue
        for w in weights:
            font = TTFont(io.BytesIO(data))
            axes = {a.axisTag: a.defaultValue for a in font['fvar'].axes}
            axes['wght'] = w
            static = instancer.instantiateVariableFont(font, axes, updateFontNames=True)
            # Family + weight class are what fontconfig matches; keep the plain family name (ID 16 or 1).
            out = f'{stem}-{w}.ttf'
            static.save(os.path.join(OUT, out))
            print(out)


if __name__ == '__main__':
    main()
