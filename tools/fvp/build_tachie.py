#!/usr/bin/env python3
"""
Layered sprite ("tachie") archive builder for FVP games.  Standard library only.

Usage:  python -I build_tachie.py <profile.json> <game_dir> <character_dir> <out.tachie.zip>
                                  [--char NAME] [--verify <extracted_sprites_char_dir>]

Reads the sprite archive named in the profile (see extract_sprites.py for the sprite names and the image
formats) and writes one ZIP with every body, every face frame and a tachie.json manifest.
A viewer draws a face frame over the body at the stored offset.

<character_dir> holds:
  emotions/<char>_motions.tsv   pose -> pose name (columns: pose, motion, act_motion, description).
                                The pose name is the image file name.  The first row is the default pose.
  tachie_emotions.json          emotion -> face frame number (null = no face change).
                                Written with default values on the first run.  Edit it freely.

ZIP layout (ASCII paths only):
  tachie.json
  bodies/<outfit-id>/<pose name>[_close_up].png
  faces/<outfit-id>/<pose name>[_close_up]/f00.png ... fNN.png

--verify composites body + face for every normal-size body and face frame, and compares the pixels
with <extracted_sprites_char_dir>/full/<sprite>_fNN.png (made by extract_sprites.py).
The exit code is 1 when one composite differs.
"""
import argparse
import json
import os
import struct
import sys
import zipfile
import zlib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from extract_sprites import bgra_to_rgba, blit, png_bytes  # noqa: E402
from fvp_archive import read_index, decode_hzc  # noqa: E402

OUTFIT_IDS = {'白衣制服': 'white-coat-uniform', '夏私服': 'summer-casual', '夏制服': 'summer-uniform',
              'エプロン': 'apron', '浴衣': 'yukata'}
SIZE_SUFFIXES = {'': '', 'L': '_close_up'}   # sprite name suffix -> pose name suffix

FORMAT = 'airi-tachie-layered'
DEFAULT_OUTFIT = 'white-coat-uniform'

EMOTIONS_FILE = 'tachie_emotions.json'
DEFAULT_EMOTIONS = {
    'neutral': 1, 'gentle': 1, 'drunk': 1,
    'happy': 3, 'relieved': 3, 'excited': 3,
    'serious': 5, 'worried': 5,
    'sad': 7, 'think': 7, 'embarrassed': 7, 'sleepy': 7,
    'awkward': 9, 'pained': 9,
    'pouty': 11, 'teasing': 11, 'exasperated': 11, 'smug': 11,
    'question': 13, 'curious': 13,
    'surprised': 14, 'enchanted': 15, 'powerful': 17,
    'crying': 19, 'pleading': 19, 'shout': 19,
    'angry': 20, 'fierce': 21,
    'whisper': None, 'phone': None, 'narration': None, 'echo': None, 'hurried': None,
}


def load_emotions(char_dir):
    path = os.path.join(char_dir, EMOTIONS_FILE)
    if not os.path.exists(path):
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(DEFAULT_EMOTIONS, f, ensure_ascii=False, indent=2)
            f.write('\n')
        print('wrote', path)
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def load_poses(char_dir, char):
    """sprite pose -> pose name from <char>_motions.tsv, in file order."""
    path = os.path.join(char_dir, 'emotions', '%s_motions.tsv' % char)
    poses = {}
    with open(path, encoding='utf-8') as f:
        for number, line in enumerate(f, 1):
            if line.startswith('#') or not line.strip():
                continue
            cols = line.rstrip('\n').split('\t')
            if len(cols) < 2:
                raise SystemExit('%s line %d: expected 2 tab-separated columns, got %d' % (path, number, len(cols)))
            poses[cols[0]] = cols[1]
    if not poses:
        raise SystemExit('%s: no poses' % path)
    return poses


def split_sprite_name(name, stem):
    """'<stem>_<pose>_<outfit>[L]' -> (pose, outfit, size suffix)."""
    rest = name[len(stem) + 1:]
    size = 'L' if rest.endswith('L') else ''
    pose, outfit = rest[:len(rest) - len(size)].split('_', 1)
    return pose, outfit, size


def read_png_rgba(path):
    """Pixels of an 8-bit RGBA PNG without filters (what write_png makes)."""
    with open(path, 'rb') as f:
        data = f.read()
    pos, idat, w, h = 8, b'', 0, 0
    while pos < len(data):
        n, kind = struct.unpack_from('>I4s', data, pos)
        body = data[pos + 8:pos + 8 + n]
        if kind == b'IHDR':
            w, h = struct.unpack_from('>II', body)
        elif kind == b'IDAT':
            idat += body
        pos += 12 + n
    raw = zlib.decompress(idat)
    stride = w * 4
    rows = [raw[y * (stride + 1) + 1:(y + 1) * (stride + 1)] for y in range(h)]
    assert all(raw[y * (stride + 1)] == 0 for y in range(h)), 'PNG filters are not supported: ' + path
    return b''.join(rows)


def collect_bodies(ix, prefix, char, face_sfx):
    """Body sprite names for the character, in archive order."""
    stem = '%s%s' % (prefix, char)
    return [n for n in ix if n.startswith(stem + '_') and not n.endswith(face_sfx)]


def build(args):
    with open(args.profile, encoding='utf-8') as f:
        sp = json.load(f)['sprites']
    prefix = sp['name_prefix'].split('/', 1)[-1]
    face_sfx = sp['face_suffix']
    stem = '%s%s' % (prefix, args.char)
    arc = os.path.join(args.game_dir, sp['archive'])
    ix = read_index(arc)
    emotions = load_emotions(args.character_dir)
    poses = load_poses(args.character_dir, args.char)

    outfits, bodies, zfiles, order = [], [], {}, {}
    skipped, missing_faces, verify = [], [], {'compared': 0, 'mismatches': []}
    with open(arc, 'rb') as f:
        def load(name):
            off, sz = ix[name]
            f.seek(off)
            return decode_hzc(f.read(sz))

        for name in collect_bodies(ix, prefix, args.char, face_sfx):
            pose, outfit, size = split_sprite_name(name, stem)
            if pose not in poses or outfit not in OUTFIT_IDS or size not in SIZE_SUFFIXES:
                skipped.append(name)
                continue
            oid, key = OUTFIT_IDS[outfit], poses[pose] + SIZE_SUFFIXES[size]
            if outfit not in [o[0] for o in outfits]:
                outfits.append((outfit, oid))
            body, face = load(name), load(name + face_sfx)
            brgba, frgba = bgra_to_rgba(body['data']), bgra_to_rgba(face['data'])
            fw, fh, nf = face['w'], face['h'], face['frames']
            fsz = fw * fh * 4
            zfiles['bodies/%s/%s.png' % (oid, key)] = png_bytes(body['w'], body['h'], brgba)
            face_paths = []
            for k in range(nf):
                fr = frgba[k * fsz:(k + 1) * fsz]
                path = 'faces/%s/%s/f%02d.png' % (oid, key, k)
                zfiles[path] = png_bytes(fw, fh, fr)
                face_paths.append(path)
                if args.verify and size == '':
                    full = bytearray(brgba)
                    blit(full, body['w'], body['h'], fr, fw, fh, face['ox'], face['oy'])
                    ref = os.path.join(args.verify, 'full', '%s_f%02d.png' % (name, k))
                    verify['compared'] += 1
                    if not os.path.exists(ref) or read_png_rgba(ref) != bytes(full):
                        verify['mismatches'].append('%s_f%02d' % (name, k))
            bodies.append({
                'outfit': oid, 'image': 'bodies/%s/%s.png' % (oid, key),
                'face': {'x': face['ox'], 'y': face['oy'], 'width': fw, 'height': fh},
                'faces': face_paths})
            order[bodies[-1]['image']] = (list(SIZE_SUFFIXES).index(size), list(poses).index(pose))
            wanted = sorted({n for n in emotions.values() if n is not None and n >= nf})
            if wanted:
                missing_faces.append((name, nf, wanted))

    # white-coat-uniform first, the other outfits in archive order
    outfits.sort(key=lambda o: o[1] != DEFAULT_OUTFIT)
    # The viewer lists the poses in body order: the order of the motions file, then the close-ups.
    bodies.sort(key=lambda b: order[b['image']])
    default_pose = next(iter(poses.values()))
    manifest = {
        'format': FORMAT, 'version': 2, 'name': args.char,
        'defaults': {'outfit': DEFAULT_OUTFIT, 'pose': default_pose}, 'fallbackPose': default_pose,
        'outfits': [{'id': oid, 'label': label} for label, oid in outfits],
        'bodies': bodies, 'expressions': emotions}
    zfiles['tachie.json'] = json.dumps(manifest, ensure_ascii=False, indent=2).encode('utf-8')

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with zipfile.ZipFile(args.out, 'w', zipfile.ZIP_STORED) as z:
        for path, data in zfiles.items():
            z.writestr(path, data)
    report(args, outfits, bodies, skipped, missing_faces, verify)
    return 1 if verify['mismatches'] else 0


def report(args, outfits, bodies, skipped, missing_faces, verify):
    print('outfit sets: %s' % ', '.join('%s (%s)' % (oid, label) for label, oid in outfits))
    for b in bodies:
        print('  %s: %d faces %dx%d at (%d,%d)' % (
            b['image'], len(b['faces']),
            b['face']['width'], b['face']['height'], b['face']['x'], b['face']['y']))
    for name in skipped:
        print('skipped (unknown pose, outfit or size):', name)
    for name, nf, nums in missing_faces:
        print('MISSING face numbers in %s (%d frames): %s' % (name, nf, ', '.join(map(str, nums))))
    print('archive: %s, %.1f MiB, %d bodies' % (args.out, os.path.getsize(args.out) / 1048576, len(bodies)))
    if args.verify:
        print('verify: %d composites compared, %d mismatches' % (verify['compared'], len(verify['mismatches'])))
        for m in verify['mismatches'][:20]:
            print('  mismatch:', m)


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    ap = argparse.ArgumentParser(description='Build a layered sprite (tachie) ZIP from an FVP sprite archive.')
    ap.add_argument('profile')
    ap.add_argument('game_dir')
    ap.add_argument('character_dir')
    ap.add_argument('out')
    ap.add_argument('--char', default='真紅')
    ap.add_argument('--verify', metavar='SPRITES_CHAR_DIR')
    sys.exit(build(ap.parse_args()))


if __name__ == '__main__':
    main()
