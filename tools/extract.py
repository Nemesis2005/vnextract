#!/usr/bin/env python3
"""
Extract a visual novel's scenario, one character's voice clips, or that character's sprites, with the
tool of the engine found in the game folder.  Standard library only.  Reads the game files only.

Usage:  python -I extract.py <profile.json> <game_dir> <out_dir> [--script] [--voice] [--sprites] [--char NAME]
                             [--engine fvp|bgi]

  FVP  the game folder has a .hcb file                  runs fvp/extract.py
  BGI  the game folder has .arc files with "PackFile"   runs bgi/extract.py

--engine skips the detection and runs the tool of the engine you name.

Give at least one of --script, --voice and --sprites.  The other arguments, outputs and exit code
are those of the engine's extract.py.
"""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ENGINES = ('fvp', 'bgi')
BGI_MAGIC = b'PackFile    '


def is_bgi_archive(path):
    if not path.lower().endswith('.arc') or not os.path.isfile(path):
        return False
    with open(path, 'rb') as f:
        return f.read(len(BGI_MAGIC)) == BGI_MAGIC


def detect_engine(game_dir):
    """The tool folder ('fvp' or 'bgi') for the files in game_dir."""
    if not os.path.isdir(game_dir):
        sys.exit('game folder not found: %s' % game_dir)
    names = os.listdir(game_dir)
    found = []
    if any(n.lower().endswith('.hcb') for n in names):
        found.append('fvp')
    if any(is_bgi_archive(os.path.join(game_dir, n)) for n in names):
        found.append('bgi')
    if not found:
        sys.exit('unknown engine: no .hcb file (FVP) and no "PackFile" .arc file (BGI) in %s' % game_dir)
    if len(found) > 1:
        sys.exit('both FVP and BGI files in %s; choose one with --engine fvp or --engine bgi' % game_dir)
    return found[0]


def take_engine(argv):
    """Remove --engine NAME from argv.  The name, or None if the option is not given."""
    if '--engine' not in argv:
        return None
    i = argv.index('--engine')
    engine = argv[i + 1].lower() if i + 1 < len(argv) else None
    if engine not in ENGINES:
        sys.exit('--engine must be one of: %s' % ', '.join(ENGINES))
    del argv[i:i + 2]
    return engine


def main():
    argv = sys.argv[1:]
    engine = take_engine(argv)
    if len(argv) < 3:
        sys.exit(__doc__)
    tool = os.path.join(HERE, engine or detect_engine(argv[1]), 'extract.py')
    sys.exit(subprocess.call([sys.executable, '-I', tool] + argv))


if __name__ == '__main__':
    main()
