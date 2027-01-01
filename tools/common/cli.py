#!/usr/bin/env python3
"""
Command-line, profile and text helpers shared by the engine tools.  Standard library only.
"""
import json
import os
import subprocess
import sys


def parse_args(argv, usage):
    """The arguments of an engine's extract.py.  Exits with the usage text if they are not valid."""
    if len(argv) < 3:
        sys.exit(usage)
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
            sys.exit(usage)
        i += 1
    if not (script or voice or sprites):
        sys.exit(usage)
    if (voice or sprites) and not char:
        sys.exit(usage)
    return prof_path, game_dir, out_dir, script, voice, sprites, char


def run_py(tool_dir, script_name, args):
    """Run a tool of tool_dir in its own process so its sys.exit does not end this one."""
    cmd = [sys.executable, '-I', os.path.join(tool_dir, script_name)] + list(args)
    rc = subprocess.call(cmd)
    if rc != 0:
        sys.exit(rc)


def load_profile(path, required):
    """The profile as a dict.  Exits if a required key ('key' or 'key.subkey') is missing or empty."""
    with open(path, encoding='utf-8') as f:
        prof = json.load(f)
    for key in required:
        value = prof
        for part in key.split('.'):
            value = value.get(part) if isinstance(value, dict) else None
        if value in (None, ''):
            sys.exit('profile has no "%s": %s' % (key, path))
    return prof


def speech_text(t):
    """Drop the engine's outer 「」 when the line is wrapped in that pair."""
    if len(t) >= 2 and t[0] == '「' and t[-1] == '」':
        return t[1:-1]
    return t
