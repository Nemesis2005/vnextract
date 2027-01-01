# vnextract

Tools for extracting a visual novel you own. One command writes any combination of three outputs:

1. **Script** — the scenario as UTF-8 `.txt` files, one per chapter, in story order, plus `script.jsonl` and `stats.txt`.
2. **Voice** — one character's voice clips, copied as the original Ogg from the voice archive, and a text listing of each voice id and line.
3. **Sprites** — that character's body, face frames, full composites and contact sheets (BGI: complete images and contact sheets).

The tools are standard-library Python 3.8+. They read the game files only and never modify them. Two engines are supported: FAVORITE View Point (FVP) and Buriko General Interpreter (BGI).

This repository contains only the tools. Nothing from any game is included: no game files, extracted text, profiles, audio or sprites.

## Layout

```
tools/
  extract.py               detects the engine from the game folder and runs its extract.py
  common/
    cli.py                 command-line, profile and text helpers for both engines
    png.py                 PNG writing and drawing helpers for both engines
  fvp/                     FVP engine (FAVORITE View Point: one .hcb bytecode file + .bin archives)
    extract.py             --script, --voice and --sprites
    fvp_hcb.py             .hcb bytecode → normalized script (extract.py --script runs this)
    fvp_archive.py         .bin archive index and hzc1/NVSG image decoding
    extract_sprites.py     sprite bodies, face strips, composites and contact sheets (extract.py --sprites runs this)
  bgi/                     BGI engine (Buriko General Interpreter: .arc archives)
    extract.py             --script, --voice and --sprites
    bgi_script.py          scenario bytecode → normalized script (extract.py --script runs this)
    bgi_archive.py         .arc index, DSC and CompressedBG decoding, Ogg audio entries
    extract_sprites.py     sprite images and contact sheets (extract.py --sprites runs this)
```

Local-only folders (git-ignored): `games/<title>/` for profiles and notes, and `.claude/skills/` for workflow skills.

`extract.py` prints its usage when run without a selection. Run Python with `-I`.

## Workflow

`<vn>` is this repository. `<game_dir>` is the folder that contains the `.hcb` and the `.bin` archives (FVP) or the `.arc` archives (BGI). `<profile.json>` is `games/<title>/fvp_profile.json` or `games/<title>/bgi_profile.json`. `<out>` is the folder the command writes: use `<game_dir>\Extracted`, so each game keeps its own output. A second run overwrites the earlier output there; the game files are never changed.

```
python -I <vn>\tools\extract.py <profile.json> <game_dir> <out> --script
python -I <vn>\tools\extract.py <profile.json> <game_dir> <out> --voice --char 真紅
python -I <vn>\tools\extract.py <profile.json> <game_dir> <out> --sprites --char 真紅
python -I <vn>\tools\extract.py <profile.json> <game_dir> <out> --script --voice --sprites --char 真紅
```

`tools\extract.py` picks the engine by the files in `<game_dir>`: a `.hcb` file means FVP, `.arc` files that start with `PackFile` mean BGI. A folder that is missing, or has neither or both, exits non-zero. To skip the detection, add `--engine fvp` or `--engine bgi`. The per-engine commands (`tools\fvp\extract.py`, `tools\bgi\extract.py`) take the same arguments and still work.

Sample command, with placeholder folders. Replace them with your own paths. In Windows PowerShell, use `py -3.10` when `python` is not on PATH:

```
py -3.10 -I C:\vnextract\tools\extract.py C:\vnextract\games\example_game\fvp_profile.json C:\Games\ExampleGame C:\Games\ExampleGame\Extracted --script
```

The same sample for voice and sprites of one character:

```
py -3.10 -I C:\vnextract\tools\extract.py C:\vnextract\games\example_game\fvp_profile.json C:\Games\ExampleGame C:\Games\ExampleGame\Extracted --voice --sprites --char 真紅
```

For a BGI game only the profile and the folder change:

```
py -3.10 -I C:\vnextract\tools\extract.py C:\vnextract\games\example_game\bgi_profile.json C:\Games\ExampleGame C:\Games\ExampleGame\Extracted --script --voice --sprites --char <name>
```

- `--script` does not need `--char`. It writes `<out>\script\`: one `NN_<area>.txt` per chapter, `stats.txt`, and `script.jsonl`.
- `--voice` needs `--char` (the canonical speaker name). It writes `<out>\voice\<char>\<voice-id>.ogg` (the archive bytes, one file per distinct voice id) and `<out>\voice\<char>.tsv` with the header `voice`, `file`, `scene`, `text` (one row per voiced line, story order; the engine's outer 「」 stripped). A voice id that is not in the archive exits non-zero and writes no clips.
- `--sprites` needs `--char`, the same name the sprite files use. It writes `<out>\sprites\<char>\{body,faces,full,sheets}\`.
- Any combination of the three flags is valid. With none of them, or with `--voice` or `--sprites` and no `--char`, the command prints its usage and exits non-zero.
- `--voice` needs `voice_archive` in the profile (the voice `.bin` filename). If that key is missing, the command exits non-zero.

The bullets above describe FVP. BGI differs in these ways:

- `--script` writes one `NN_<chapter title>.txt` per chapter.
- `--voice` writes the same clips and TSV. `--char` also covers the lines where a masked plate hides that character, and an unknown name exits non-zero with the list of valid names. A voiced line whose clip is not in the archive does not stop the run: it is printed and listed in `<out>\voice\<char>_missing.txt` (same columns as the TSV).
- A line that several characters say together keeps its joint name plate as `char`, for example `A＆B`. It does not count as a line of either character; to get its clip, give the joint name to `--char`.
- `--voice` also writes the clips that carry the character's voice prefix but belong to no text line to `<out>\voice\<char>\unlinked\`. `<out>\voice\<char>_unlinked.txt` (columns `voice`, `file`, `scene`, `note`) says where the game plays each one without a text line, one row per place, or that nothing plays it. If several speakers share a prefix, the command says so and does not give those clips to any of them.
- `--sprites` needs a name from `sprites.characters` in the profile. Each sprite is a complete image with the face in it, so there are no `body` or `faces` folders: `<out>\sprites\<char>\full\` has every pose in all four lightings (name suffix `n`, `e`, `d`, `x`), and `sheets\<prefix>.png` shows the normal (`n`) poses, one sheet per outfit.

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

BGI scripts use the same format, with these additions:

```
# title: <scenario title>                          after each scene header
# branch: end                                      end of the text that a choice option adds
# call: <scene id> (<title>) -- that scene's text plays here
<narration>  # char=<real name> voice=<clip name>  voiced narration (also in script.jsonl)
# voice: <clip name>                               a clip that plays here and is not the voice of a text line
```

- `voice=` is the clip's name in the voice archive.
- Some clips are played by a `mainscript` function of their own. Such a clip is the `voice=` of the next message
  only if it still plays when that message appears, the message has no other voice, and the speaker is clear.
  Otherwise it is a `# voice:` comment: for example, the game shows the words as an image, or plays the clip to its end first.
- There is no `# screen:` line, and no `alt=` in the `.txt` files.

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

## BGI profile

A JSON file per game. Addresses are strings (hex allowed). The scripts are in `mainscript` (route logic and
functions) and the `Scenario<NNNN>` entries of the script archive; `bgi_script.disasm` lists their
instructions. The voice functions are found automatically. Keys that start with `_` are comments.
The script and voice steps stop with `profile has no "<key>"` if a key that is not marked optional is missing.

```json
{
  "title": "<game title>", "encoding": "cp932",
  "script_archive": "<scripts>.arc", "voice_archive": "<voice>.arc",
  "functions": {"bg": "0x…", "bgm_play": "0x…", "bgm_stop": "0x…"},
  "entry_flag": 0, "locals": {"0x…": "<variable name>"},
  "masked": ["？？？"], "placeholder": "<regular expression>", "glyphs": "<characters>",
  "sprites": {"archives": ["<graphics>.arc"], "characters": {"<name>": ["<prefix>", "<prefix>"]}}
}
```

| key | what to find |
|---|---|
| `title`, `encoding` | game title for the file headers; text encoding of the scripts |
| `script_archive`, `voice_archive` | filenames of the `.arc` with `mainscript` and the scenarios, and of the voice `.arc` |
| `functions` | required, but each entry (`bg`, `bgm_play`, `bgm_stop`) is optional and only adds its comments: addresses of the `mainscript` functions that the scenarios call for background, BGM play and stop |
| `entry_flag` | the save flag that the main function dispatches on; its value for the main story picks the branch to follow |
| `locals` | optional: names for the main function's route variables, by offset, used in the `# if` conditions |
| `masked` | optional: name plates that hide a speaker; the real name is the other speaker registered with the same voice prefix |
| `placeholder` | optional: regular expression for the only message of an unused scenario; those scenes are counted apart in `stats.txt`. Default: none, so every scene that the route never plays is in one list |
| `glyphs` | optional: the game's own characters, in order: the text has them as byte 0xff and a number from 1. A character that is not in the list becomes 〓 |
| `sprites.archives` | only for `--sprites`: the graphics archives |
| `sprites.characters` | only for `--sprites`: character name to sprite prefixes, one per outfit; a sprite is `<prefix><two digits><optional letter><n, e, d or x>` |

Check the result: there are no U+FFFD characters, `stats.txt` names every main character, and its
`voiced lines without a clip` and `clips that belong to no line` (nothing plays them) lists are short enough
to explain. `clips played by a function of their own` lists the scene, and the line if there is one.

## License

MIT (see `LICENSE`). The license covers the tools in this repository only. Use them only with games
you own; the games and their content belong to their publishers.
