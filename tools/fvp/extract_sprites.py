#!/usr/bin/env python3
"""
Sprite extractor for FVP (FAVORITE View Point) games.  Standard library only.

Usage:  python -I extract_sprites.py <profile.json> <game_dir> <out_dir> <char> [char ...]
        (<out_dir>/<char>/ is created; <char> is the name used in the sprite file names)

Reads the sprite archive named in the profile (sprites.archive).  Archive and image formats are
in fvp_archive.py.
  * Sprite name = <prefix><char>_<pose>_<outfit>[L], where pose and outfit are the names the sprite
    loader maps the script's pose/outfit arguments to, and "L" is the close-up size.
    The body is a type-1 image; its face strip "<sprite><face_suffix>" is type 2.
  * The face strip frame N is what the script's face argument selects (PartsSelect(prim, N)).
    It is drawn at (face.off_x, face.off_y) inside the body image.

Output per character:
  body/<sprite>.png            the body without a face
  faces/<sprite>_fNN.png       every face frame
  full/<sprite>_fNN.png        body + face NN composited (normal size only, to save space)
  sheets/<sprite>.png          contact sheet of all faces (6 per row, index in the corner)
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..', 'common'))
from fvp_archive import read_index, decode_hzc  # noqa: E402
from png import bgra_to_rgba, blit, label, png_bytes, write_png  # noqa: E402


def main():
    if len(sys.argv) < 5:
        sys.exit(__doc__)
    prof_path, game, out = sys.argv[1:4]
    chars = sys.argv[4:]
    with open(prof_path, encoding='utf-8') as f:
        sp = json.load(f)['sprites']
    prefix = sp['name_prefix'].split('/', 1)[-1]   # '<archive>/<prefix>' -> '<prefix>'
    face_sfx = sp['face_suffix']
    arc = os.path.join(game, sp['archive'])
    ix = read_index(arc)
    with open(arc, 'rb') as f:
        def load(name):
            off, sz = ix[name]
            f.seek(off)
            return decode_hzc(f.read(sz))
        for ch in chars:
            base = os.path.join(out, ch)
            for sub in ('body', 'faces', 'full', 'sheets'):
                os.makedirs(os.path.join(base, sub), exist_ok=True)
            bodies = sorted(n for n in ix if n.startswith('%s%s_' % (prefix, ch)) and not n.endswith(face_sfx))
            for bn in bodies:
                body = load(bn)
                face = load(bn + face_sfx)
                bw, bh = body['w'], body['h']
                brgba = bgra_to_rgba(body['data'])
                write_png(os.path.join(base, 'body', bn + '.png'), bw, bh, brgba)
                fw, fh, nf = face['w'], face['h'], face['frames']
                frgba = bgra_to_rgba(face['data'])
                fsz = fw * fh * 4
                cols = 6
                rows = (nf + cols - 1) // cols
                sw, sh = cols * fw, rows * fh
                sheet = bytearray(b'\xff\xff\xff\xff' * (sw * sh))
                for k in range(nf):
                    fr = frgba[k * fsz:(k + 1) * fsz]
                    write_png(os.path.join(base, 'faces', '%s_f%02d.png' % (bn, k)), fw, fh, fr)
                    # sheet cell = face over the body area it covers, so the face reads naturally
                    cell = bytearray(b'\xff\xff\xff\xff' * (fw * fh))
                    for y in range(fh):
                        sy = face['oy'] + y
                        if 0 <= sy < bh:
                            x1 = min(fw, bw - face['ox'])
                            s = (sy * bw + face['ox']) * 4
                            cell[y * fw * 4:y * fw * 4 + x1 * 4] = brgba[s:s + x1 * 4]
                    blit(cell, fw, fh, fr, fw, fh, 0, 0)
                    # drop transparent pixels to white
                    for p in range(0, len(cell), 4):
                        if cell[p + 3] == 0:
                            cell[p:p + 4] = b'\xff\xff\xff\xff'
                    label(cell, fw, 2, 2, '%d' % k)
                    cx, cy = (k % cols) * fw, (k // cols) * fh
                    for y in range(fh):
                        d = ((cy + y) * sw + cx) * 4
                        sheet[d:d + fw * 4] = cell[y * fw * 4:(y + 1) * fw * 4]
                    if not bn.endswith('L'):
                        full = bytearray(brgba)
                        blit(full, bw, bh, fr, fw, fh, face['ox'], face['oy'])
                        write_png(os.path.join(base, 'full', '%s_f%02d.png' % (bn, k)), bw, bh, full)
                write_png(os.path.join(base, 'sheets', bn + '.png'), sw, sh, sheet)
                print(bn, 'body %dx%d' % (bw, bh), 'faces %d x %dx%d at (%d,%d)' % (nf, fw, fh, face['ox'], face['oy']))


if __name__ == '__main__':
    main()
