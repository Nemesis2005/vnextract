#!/usr/bin/env python3
"""
Sprite extractor for BGI (Buriko General Interpreter) games.  Standard library only.

Usage:  python -I extract_sprites.py <profile.json> <game_dir> <out_dir> <char> [char ...]
        (<out_dir>/<char>/ is created; <char> is a name in the profile's sprites.characters)

Reads the graphics archives named in the profile (sprites.archives).  Archive and image formats are
in bgi_archive.py.
  * Sprite name = <prefix><pose><lighting>.  The pose is two digits and an optional letter; the
    lighting is n (normal), e, d or x.  Each sprite is a complete image with the face in it.
  * sprites.characters maps a character to her prefixes, one prefix per outfit.
  * Other entries that start with a prefix (date labels such as <prefix>0622) do not have this shape.

Output per character:
  full/<sprite>.png            every pose in all four lightings
  sheets/<prefix>.png          contact sheet of the normal-lighting poses, half size (6 per row,
                               pose in the corner)
"""
import concurrent.futures
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..', 'common'))
from bgi_archive import read_index, read_entry, decode_cbg  # noqa: E402
from cli import load_profile  # noqa: E402
from png import bgra_to_rgba, blit, label, write_png  # noqa: E402

MAX_WORKERS = 6


def half_size(w, h, rgba):
    """Every second pixel of every second row."""
    hw, hh = w // 2, h // 2
    out = bytearray(hw * hh * 4)
    for y in range(hh):
        row = rgba[y * 2 * w * 4:(y * 2 + 1) * w * 4]
        for c in range(4):
            out[y * hw * 4 + c:(y + 1) * hw * 4:4] = row[c::8][:hw]
    return hw, hh, out


def convert(job):
    """Decode one sprite and write its PNG.  Returns the half-size image for the sheet, or None."""
    arc, name, entry, path, for_sheet = job
    img = decode_cbg(read_entry(arc, {name: entry}, name))
    assert img['bpp'] == 32, (name, img['bpp'])
    rgba = bgra_to_rgba(img['data'])
    write_png(path, img['w'], img['h'], rgba)
    return half_size(img['w'], img['h'], rgba) if for_sheet else None


def write_sheet(path, thumbs):
    """thumbs is [(pose, (w, h, rgba))]."""
    cols = 6
    fw = max(t[1][0] for t in thumbs)
    fh = max(t[1][1] for t in thumbs)
    rows = (len(thumbs) + cols - 1) // cols
    sw, sh = cols * fw, rows * fh
    sheet = bytearray(b'\xff\xff\xff\xff' * (sw * sh))
    for k, (pose, (w, h, rgba)) in enumerate(thumbs):
        cell = bytearray(b'\xff\xff\xff\xff' * (fw * fh))
        blit(cell, fw, fh, rgba, w, h, 0, 0)
        label(cell, fw, 2, 2, pose)
        cx, cy = (k % cols) * fw, (k // cols) * fh
        for y in range(fh):
            d = ((cy + y) * sw + cx) * 4
            sheet[d:d + fw * 4] = cell[y * fw * 4:(y + 1) * fw * 4]
    write_png(path, sw, sh, sheet)


def main():
    if len(sys.argv) < 5:
        sys.exit(__doc__)
    prof_path, game, out = sys.argv[1:4]
    chars = sys.argv[4:]
    sp = load_profile(prof_path, ('sprites.archives', 'sprites.characters'))['sprites']
    unknown = [c for c in chars if c not in sp['characters']]
    if unknown:
        sys.exit('no sprites in the profile for --char %s.  Valid names: %s'
                 % (', '.join(unknown), ', '.join(sp['characters'])))
    entries = {}                                    # name -> (archive path, (offset, size))
    for a in sp['archives']:
        arc = os.path.join(game, a)
        for name, entry in read_index(arc).items():
            entries[name] = (arc, entry)
    workers = min(MAX_WORKERS, os.cpu_count() or 1)
    with concurrent.futures.ProcessPoolExecutor(workers) as pool:
        for ch in chars:
            base = os.path.join(out, ch)
            for sub in ('full', 'sheets'):
                os.makedirs(os.path.join(base, sub), exist_ok=True)
            for prefix in sp['characters'][ch]:
                shape = re.compile(re.escape(prefix) + r'(\d\d[a-z]?)([nedx])')
                found = [(n, m.group(1), m.group(2)) for n, m in
                         ((n, shape.fullmatch(n)) for n in sorted(entries)) if m]
                if not found:
                    sys.exit('no sprites with prefix %s in %s' % (prefix, ', '.join(sp['archives'])))
                jobs = [(entries[n][0], n, entries[n][1], os.path.join(base, 'full', n + '.png'), light == 'n')
                        for n, _pose, light in found]
                thumbs = [(pose, t) for (_n, pose, _light), t in zip(found, pool.map(convert, jobs)) if t]
                write_sheet(os.path.join(base, 'sheets', prefix + '.png'), thumbs)
                print(prefix, '%d images, %d poses' % (len(found), len(thumbs)))


if __name__ == '__main__':
    main()
