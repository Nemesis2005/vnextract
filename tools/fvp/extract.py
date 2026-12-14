#!/usr/bin/env python3
"""
Extract an FVP game's scenario, one character's voice clips, or that character's sprites.
Standard library only.  Reads the game files only and never modifies them.

Usage:  python -I extract.py <profile.json> <game_dir> <out_dir> [--script] [--voice] [--sprites] [--char NAME]

  --script     per-chapter .txt, stats.txt and script.jsonl under <out_dir>/script/
  --voice      original Ogg clips and a TSV under <out_dir>/voice/   (needs --char)
  --sprites    body, face, composite and contact-sheet images under <out_dir>/sprites/<char>/   (needs --char)
  --char NAME  canonical speaker name, which is also the sprite file name; one character

Any non-empty combination of --script, --voice and --sprites.  --script does not need --char.
"""
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def parse_args(argv):
    if len(argv) < 3:
        sys.exit(__doc__)
    prof_path, game_dir, out_dir = argv[:3]
    script = voice = sprites = False
    char = None
    i = 3
    while i < len(argv):
        a = argv[i]
        if a == '--script':
            script = True
        elif a == '--voice':
            voice = True
        elif a == '--sprites':
            sprites = True
        elif a == '--char' and i + 1 < len(argv):
            char = argv[i + 1]
            i += 1
        else:
            sys.exit(__doc__)
        i += 1
    if not (script or voice or sprites):
        sys.exit(__doc__)
    if (voice or sprites) and not char:
        sys.exit(__doc__)
    return prof_path, game_dir, out_dir, script, voice, sprites, char


def run_py(script_name, args):
    """Run a sibling tool in its own process so its sys.exit does not end this one."""
    cmd = [sys.executable, '-I', os.path.join(HERE, script_name)] + list(args)
    rc = subprocess.call(cmd)
    if rc != 0:
        sys.exit(rc)


def speech_text(t):
    """Drop the engine's outer 「」 when the line is wrapped in that pair."""
    if len(t) >= 2 and t[0] == '「' and t[-1] == '」':
        return t[1:-1]
    return t


def extract_voice(prof_path, game_dir, out_dir, char, prof):
    import fvp_archive
    import fvp_hcb

    if not prof.get('voice_archive'):
        sys.exit('profile has no "voice_archive": %s' % prof_path)
    fvp_hcb.use_profile(prof_path)
    hcb_path = os.path.join(game_dir, prof['hcb'])
    h = fvp_hcb.HCB(hcb_path, prof.get('encoding', 'cp932'))
    ex = fvp_hcb.Extractor(h)
    rows = []
    for _fa, stem, _title in fvp_hcb.CHAPTERS:
        scene = None
        for r in ex.extract(_fa):
            if r[0] == 'scene':
                scene = '%s-%03d' % (stem, r[1])
            elif r[0] == 'line' and r[3] == char and r[5] is not None:
                rows.append((fvp_hcb.VOICE_FMT % r[5], stem, scene if scene else '', speech_text(r[2])))
    arc = os.path.join(game_dir, prof['voice_archive'])
    index = fvp_archive.read_index(arc)
    needed = []
    seen = set()
    for voice, _stem, _scene, _text in rows:
        if voice not in seen:
            seen.add(voice)
            needed.append(voice)
    missing = [v for v in needed if v not in index]
    if missing:
        for vid in missing:
            print(vid, file=sys.stderr)
        sys.exit(1)
    clip_dir = os.path.join(out_dir, 'voice', char)
    os.makedirs(clip_dir, exist_ok=True)
    for voice in needed:
        data = fvp_archive.read_entry(arc, index, voice)
        with open(os.path.join(clip_dir, voice + '.ogg'), 'wb') as f:
            f.write(data)
    tsv = os.path.join(out_dir, 'voice', char + '.tsv')
    with open(tsv, 'w', encoding='utf-8', newline='\n') as f:
        f.write('voice\tfile\tscene\ttext\n')
        for voice, stem, scene, text in rows:
            f.write('%s\t%s\t%s\t%s\n' % (voice, stem, scene, text))
    print('voice %d lines, %d clips' % (len(rows), len(needed)))


def main():
    prof_path, game_dir, out_dir, script, voice, sprites, char = parse_args(sys.argv[1:])
    with open(prof_path, encoding='utf-8') as f:
        prof = json.load(f)
    if script:
        run_py('fvp_hcb.py', [prof_path, os.path.join(game_dir, prof['hcb']),
                               os.path.join(out_dir, 'script')])
    if voice:
        extract_voice(prof_path, game_dir, out_dir, char, prof)
    if sprites:
        run_py('extract_sprites.py', [prof_path, game_dir, os.path.join(out_dir, 'sprites'), char])


if __name__ == '__main__':
    main()
