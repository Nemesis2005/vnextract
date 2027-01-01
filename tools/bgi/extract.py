#!/usr/bin/env python3
"""
Extract a BGI game's scenario, one character's voice clips, or that character's sprites.
Standard library only.  Reads the game files only and never modifies them.

Usage:  python -I extract.py <profile.json> <game_dir> <out_dir> [--script] [--voice] [--sprites] [--char NAME]

  --script     per-chapter .txt, stats.txt and script.jsonl under <out_dir>/script/
  --voice      original Ogg clips and a TSV under <out_dir>/voice/   (needs --char)
  --sprites    full images and contact sheets under <out_dir>/sprites/<char>/   (needs --char)
  --char NAME  canonical speaker name, which is also the name in the profile's sprite list; one character

Any non-empty combination of --script, --voice and --sprites.  --script does not need --char.
"""
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..', 'common'))
from cli import load_profile, parse_args, run_py, speech_text  # noqa: E402


def voice_prefix(voice):
    """The speaker part of a clip name: the letters before the numbers."""
    return re.match(r'[A-Za-z_]*', voice).group()


def write_clips(clip_dir, arc, index, voices):
    import bgi_archive

    os.makedirs(clip_dir, exist_ok=True)
    for voice in voices:
        data = bgi_archive.ogg_bytes(bgi_archive.read_entry(arc, index, voice))
        with open(os.path.join(clip_dir, voice + '.ogg'), 'wb') as f:
            f.write(data)


def write_rows(path, rows, last='text'):
    with open(path, 'w', encoding='utf-8', newline='\n') as f:
        f.write('voice\tfile\tscene\t%s\n' % last)
        for row in rows:
            f.write('%s\t%s\t%s\t%s\n' % row)


def extract_voice(prof_path, game_dir, out_dir, char):
    import bgi_archive
    import bgi_script

    prof = load_profile(prof_path, bgi_script.REQUIRED)
    lines, missing, played = bgi_script.voice_lines(prof_path, game_dir)
    # (voice id, speaker) of every line that has a voice, with or without a clip in the archive
    voiced = [(x.voice, x.char) for x in lines if x.voice and x.char] + [(v, x.char) for v, x in missing]
    names = list(dict.fromkeys(c for _v, c in voiced))
    if char not in names:
        sys.exit('no voiced lines for --char %s.  Valid names: %s' % (char, ', '.join(names)))

    def row(voice, x):
        return (voice, x.file, x.scene, speech_text(x.text))

    rows = [row(x.voice, x) for x in lines if x.voice and x.char == char]
    absent = [row(v, x) for v, x in missing if x.char == char]
    needed = list(dict.fromkeys(r[0] for r in rows))
    arc = os.path.join(game_dir, prof['voice_archive'])
    index = bgi_archive.read_index(arc)
    voice_dir = os.path.join(out_dir, 'voice')
    write_clips(os.path.join(voice_dir, char), arc, index, needed)
    write_rows(os.path.join(voice_dir, char + '.tsv'), rows)
    if absent:
        write_rows(os.path.join(voice_dir, char + '_missing.txt'), absent)
        print('voiced lines without a clip:')
        for r in absent:
            print('  %s  %s  %s' % (r[0], r[2], r[3]))

    # clips with this character's prefix that belong to no line
    used = {v for v, _c in voiced}
    places = {}                                     # clip played without a line -> [(file, scene)]
    for v, x in played:
        if x.text is None:
            places.setdefault(v, []).append((x.file, x.scene))
    unlinked = []
    for prefix in sorted({voice_prefix(v) for v, c in voiced if c == char}):
        extra = [v for v in index if voice_prefix(v) == prefix and v not in used]
        speakers = list(dict.fromkeys(c for v, c in voiced if voice_prefix(v) == prefix))
        if len(speakers) > 1:
            print('voice prefix %s is shared by %s: its %d unlinked clips are not exported'
                  % (prefix, ', '.join(speakers), len(extra)))
        else:
            unlinked += extra
    if unlinked:
        write_clips(os.path.join(voice_dir, char, 'unlinked'), arc, index, unlinked)
        write_rows(os.path.join(voice_dir, char + '_unlinked.txt'),
                   [(v, stem, scene, 'played without a text line') for v in unlinked for stem, scene in places.get(v, [])]
                   + [(v, '', '', 'nothing plays it') for v in unlinked if v not in places], last='note')
    print('voice %d lines, %d clips, %d lines without a clip, %d unlinked clips (%d of them never played)'
          % (len(rows), len(needed), len(absent), len(unlinked), sum(1 for v in unlinked if v not in places)))


def main():
    sys.stdout.reconfigure(errors='replace')        # game text has characters that a cp932 console lacks
    prof_path, game_dir, out_dir, script, voice, sprites, char = parse_args(sys.argv[1:], __doc__)
    if script:
        run_py(HERE, 'bgi_script.py', [prof_path, game_dir, os.path.join(out_dir, 'script')])
    if voice:
        extract_voice(prof_path, game_dir, out_dir, char)
    if sprites:
        sys.stdout.flush()
        run_py(HERE, 'extract_sprites.py', [prof_path, game_dir, os.path.join(out_dir, 'sprites'), char])


if __name__ == '__main__':
    main()
