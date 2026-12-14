# vnextract

Tools for extracting a visual novel you own. One command writes any combination of three outputs:

1. **Script** — the scenario as UTF-8 `.txt` files, one per chapter, in story order, plus `script.jsonl` and `stats.txt`.
2. **Voice** — one character's voice clips, copied as the original Ogg from the voice archive, and a text listing of each voice id and line.
3. **Sprites** — that character's body, face frames, full composites and contact sheets.

The tools are standard-library Python 3.8+. They read the game files only and never modify them. The FAVORITE View Point (FVP) engine is supported.

This repository contains only the tools. Nothing from any game is included: no game files, extracted text, profiles, audio or sprites.

## Layout

```
tools/
  fvp/                     FVP engine (FAVORITE View Point: one .hcb bytecode file + .bin archives)
    extract.py             --script, --voice and --sprites
    fvp_hcb.py             .hcb bytecode → normalized script (extract.py --script runs this)
    fvp_archive.py         .bin archive index and hzc1/NVSG image decoding
    extract_sprites.py     sprite bodies, face strips, composites and contact sheets (extract.py --sprites runs this)
```

Local-only folders (git-ignored): `games/<title>/` for profiles and notes, and `.claude/skills/` for workflow skills.

`extract.py` prints its usage when run without a selection. Run Python with `-I`.

## Workflow

`<vn>` is this repository. `<game_dir>` is the folder that contains the `.hcb` and the `.bin` archives. `<profile.json>` is `games/<title>/fvp_profile.json`. `<out>` is the folder the command writes; it is not inside the game folder.

```
python -I <vn>\tools\fvp\extract.py <profile.json> <game_dir> <out> --script
python -I <vn>\tools\fvp\extract.py <profile.json> <game_dir> <out> --voice --char 真紅
python -I <vn>\tools\fvp\extract.py <profile.json> <game_dir> <out> --sprites --char 真紅
python -I <vn>\tools\fvp\extract.py <profile.json> <game_dir> <out> --script --voice --sprites --char 真紅
```

- `--script` does not need `--char`. It writes `<out>\script\`: one `NN_<area>.txt` per chapter, `stats.txt`, and `script.jsonl`.
- `--voice` needs `--char` (the canonical speaker name). It writes `<out>\voice\<char>\<voice-id>.ogg` (the archive bytes, one file per distinct voice id) and `<out>\voice\<char>.tsv` with the header `voice`, `file`, `scene`, `text` (one row per voiced line, story order; the engine's outer 「」 stripped). A voice id that is not in the archive exits non-zero and writes no clips.
- `--sprites` needs `--char`, the same name the sprite files use. It writes `<out>\sprites\<char>\{body,faces,full,sheets}\`.
- Any combination of the three flags is valid. With none of them, or with `--voice` or `--sprites` and no `--char`, the command prints its usage and exits non-zero.
- `--voice` needs `voice_archive` in the profile (the voice `.bin` filename). If that key is missing, the command exits non-zero.

## Normalized script format

One UTF-8 file per chapter or route, `NN_<area>.txt`, named so that sorting gives story order, plus
`script.jsonl` (one record per line, same order) and `stats.txt`. Line numbers in the `.txt` files are
the stable reference for the script output, and a re-extract must not shift them.

```
# <game title> — <chapter title>                   file header
=== scene: 01_common_ch01-002 ===                  scene boundary
# bg: <location label>                             background change
# bgm: 25   /   # bgm: stop                        BGM track or stop
# screen: clear kind=-1                            full-screen clear (scene boundaries follow these)
【Name】「Speech.」  # char=<real name> alt=<internal name> voice=00000020
Narration has no prefix.
# choice: 1) A | 2) B                              choice menu
# branch: choice → B                               text from here on runs after option B
# if (g10 == 3) … # else … # endif                 conditional text (raw condition)
# call: <file stem> (<title>)                      that file's text plays at this point
```

- `【plate】` is the name plate as shown; `char=` gives the real speaker when the plate differs (e.g. an
  unknown-speaker plate). Select a character's lines by `char`, not by plate.
- The engine's 「」 are kept as the game shows them; lines with their own 『』 or （） keep those.
- Ruby `[reading|base]` is reduced to the base text.
- `script.jsonl`: `{"file","scene","type":"narration|speech|meta","name","char","alt","text","voice"}`.

## FVP profile

A JSON file per game. Addresses are strings (hex allowed), globals are numbers. Find each value by
disassembling the `.hcb` (`fvp_hcb.HCB(path).ins` is the full instruction list) and confirm it by
reading the code around it.

```json
{
  "title": "<game title>", "hcb": "<Name>.hcb", "voice_archive": "voice.bin", "encoding": "cp932",
  "functions": {
    "text": "0x…",        "wait": "0x…",         "name": "0x…",
    "choice_add": "0x…",  "choice_show": "0x…",  "bg_label": "0x…",
    "bgm_play": "0x…",    "bgm_stop": "0x…",     "screen": "0x…"
  },
  "globals": {"speaker": 0, "choice": 0, "screen_flag": 0},
  "chapters": [["0x…", "01_common_ch01", "<chapter title>"]],
  "sprites": {
    "archive": "<sprite archive>.bin", "loader": "0x…", "hide": "0x…", "cg_show": "0x…",
    "name_prefix": "<archive>/<prefix>", "face_suffix": "<face strip suffix>",
    "arg_char": -14, "arg_pose": -13, "arg_outfit": -12,
    "size_suffix": {"0": "L", "1": "", "2": "S", "-1": "LL"},
    "no_size_outfits": [], "cg_ignore_prefix": "BG"
  }
}
```

| key | what to find |
|---|---|
| `functions.text`, `functions.wait` | the text function (most-called, string first argument, 4 args) and the page wait called after it |
| `functions.name`, `globals.speaker` | the name-plate function and the current-speaker global; speaker functions are then found automatically |
| `functions.choice_add`, `choice_show`, `globals.choice` | add option, show menu, result global |
| `functions.bg_label`, `bgm_play`, `bgm_stop` | background label function, BGM play and stop |
| `globals.screen_flag`, `functions.screen` | the screen-clear helpers' flag global and fade function |
| `chapters` | every chapter, route and inline-scene entry point; a debug chapter menu, if the game has one, lists them |
| `sprites.*` | for `--sprites`: the sprite archive, loader, its argument slots, hide and CG functions, and sprite naming |
| `voice_archive` | filename of the voice `.bin` in the game folder (for example `voice.bin`); `--voice` reads it |
| `voice_digits` | optional, default 8: digits of the entry names in the voice archive, so that `voice=` matches them (9 in いろとりどりのヒカリ) |

Check the result: the `done <N>` line from the script step equals the number of text-function call sites, there
are no U+FFFD characters, and `stats.txt` names every main character once under `[speaker functions]`.

## License

MIT (see `LICENSE`). The license covers the tools in this repository only. Use them only with games
you own; the games and their content belong to their publishers.
