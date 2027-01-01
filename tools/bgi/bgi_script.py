#!/usr/bin/env python3
"""
Scenario extractor for BGI (Buriko General Interpreter) games.  Standard library only.

Reads the script and voice archives (read-only) and writes human-readable script files (UTF-8), a
script.jsonl companion and stats.txt, in the normalized script format (repository README).

Usage:  python -I bgi_script.py <profile.json> <game_dir> <output_dir>

The opcode meanings and the output format are engine-generic.  Everything game-specific (archive
names, function addresses, variable names) comes from the profile.

  * Script archive     : mainscript (route logic and helper functions), Scenario<NNNN> (one scene each),
                         ScenarioDB (u32 count, 64-byte titles; the index is the Scenario number),
                         BitmapNameDB (u32 count, then u32 id + 28-byte resource name).
  * Bytecode           : u32 words, see OPERANDS; strings are at the end of each file.
  * Resource id        : category << 20 | group << 10 | number.
  * Voice clip name    : prefix + voice scene + 3-digit counter + sub number.  Each voiced message
                         raises the counter of its prefix; a new voice scene restarts all counters.
                         A sub number (1-9) set before a message plays an extra clip instead, and the
                         counter stays.  Such a message can be narration: it has a voice but no plate.
  * Fixed voice clips  : some mainscript functions play the clip with a fixed resource number.  If the
                         function returns while the clip plays, the clip can voice the message that
                         comes next.  If it waits for the end of the clip, no message is on screen.
"""
import bisect
import collections
import json
import os
import re
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..', 'common'))
import bgi_archive  # noqa: E402
from cli import load_profile  # noqa: E402

REQUIRED = ('title', 'encoding', 'script_archive', 'voice_archive', 'functions', 'entry_flag')     # profile keys

# ----------------------------------------------------------------------------- bytecode
PUSH_INT, PUSH_CODE, PUSH_LOCAL, PUSH_STR = 0, 1, 2, 3
LOAD, STORE, STORE_TO = 0x08, 0x09, 0x0a        # STORE takes (address, value), STORE_TO (value, address)
FUNC, JUMP, JUMP_FALSE, PROLOGUE_END, RETURN = 0x10, 0x18, 0x19, 0x1e, 0x1f
ADD, MUL = 0x20, 0x22
ARGC, LINE = 0x3f, 0x7f
GET_FLAG, GET_GLOBAL = 0xe1, 0xe3
PLAY, CALL_MAIN = 0xf1, 0xf2                    # play a scenario by title; call a mainscript function
TITLE_CARD, MESSAGE, RUBY, CHOICE = 0x11a, 0x140, 0x14b, 0x160
CLIP_PLAY, CLIP_WAIT = 0x1a4, 0x1a7             # play a voice clip by resource; wait until it ends
VOICE_LINK, VOICE_SCENE, VOICE_REGISTER, VOICE_COUNTER, VOICE_SUB = 0x1b2, 0x1b4, 0x1b5, 0x1b6, 0x1b7

OPERANDS = {PUSH_INT: 1, PUSH_CODE: 1, PUSH_LOCAL: 1, PUSH_STR: 1, LOAD: 1, STORE: 1, STORE_TO: 1,
            JUMP_FALSE: 1, ARGC: 1, LINE: 2}    # operand words; every other opcode has none
OPSYM = {0x30: '==', 0x31: '!=', 0x32: '<=', 0x33: '>=', 0x34: '<', 0x35: '>', 0x38: '&&', 0x39: '||'}
CATEGORY_BG, CATEGORY_BGM, CATEGORY_CLIP = 1000, 1010, 1020

Ins = collections.namedtuple('Ins', 'addr op arg')
Line = collections.namedtuple('Line', 'file scene name char text voice')
Choice = collections.namedtuple('Choice', 'no options')     # result of a choice menu; options None: entry number


def decode_text(raw, prof):
    """Engine text to str.  Byte 0xff + n is character n of the game's own glyph sheet (〓 if not in the profile)."""
    glyphs = prof.get('glyphs', '')
    parts = re.split(b'\xff(.)', raw, flags=re.S)
    parts[0::2] = [p.decode(prof['encoding']) for p in parts[0::2]]
    parts[1::2] = [glyphs[p[0] - 1:p[0]] or '〓' for p in parts[1::2]]
    return ''.join(parts)


def disasm(code, prof):
    """All instructions before the string area, without the line information."""
    out = []
    p, end = 0, len(code)
    while p < end:
        op = struct.unpack_from('<I', code, p)[0]
        n = OPERANDS.get(op, 0)
        arg = struct.unpack_from('<i', code, p + 4)[0] if n else None
        if op == PUSH_STR:
            end = min(end, arg)
            arg = decode_text(code[arg:code.index(b'\0', arg)], prof)
        if op != LINE:
            out.append(Ins(p, op, arg))
        p += 4 + 4 * n
    return out


def read_names(blob, size, prof):
    """(u32 id or None, name) per record of a name table: 64-byte titles or 32-byte resource names."""
    skip = 4 if size == 32 else 0
    out = []
    for p in range(4, 4 + size * struct.unpack_from('<I', blob)[0], size):
        name = blob[p + skip:p + size].split(b'\0')[0].decode(prof['encoding'])
        out.append((struct.unpack_from('<I', blob, p)[0] if skip else None, name))
    return out


# ----------------------------------------------------------------------------- route logic (main function)
class Route:
    """The main function as a tree: lists of
    ('voice', name, prefix), ('voice_scene', number), ('card', title, month, day), ('play', title),
    ('choice', Choice) and ('if', condition, then-list, else-list)."""

    def __init__(self, ins, prof):
        self.ins = ins
        self.addrs = [x.addr for x in ins]
        self.entry_flag = prof['entry_flag']
        self.locals = {int(k, 0): v for k, v in prof.get('locals', {}).items()}
        self.mem = {}           # (local, offset) -> value
        self.stack = []
        self.choices = 0
        ops = [x.op for x in ins]
        self.tree = self.parse(ops.index(PROLOGUE_END) + 1, ops.index(RETURN))

    def index(self, addr):
        """Instruction at addr, or the next one where addr holds line information."""
        return bisect.bisect_left(self.addrs, addr)

    def jump_at(self, i):
        """Target index of the jump whose opcode is at i, or None."""
        if self.ins[i].op == JUMP and self.ins[i - 1].op == PUSH_CODE:
            return self.index(self.ins[i - 1].arg)
        return None

    def parse(self, i, end):
        out = []
        while i < end:
            op = self.ins[i].op
            if op == JUMP_FALSE:
                # a then-part always ends with a jump to the end of the else-part.  In a switch case the
                # break comes before it, and the last jump falls through into the next case.
                target = self.index(self.stack.pop())
                cond = self.stack.pop()
                then_end = target - 2
                join = self.jump_at(target - 1)
                after_break = self.jump_at(target - 3)
                if after_break is not None and after_break >= target:
                    then_end, join = target - 4, after_break
                before = dict(self.mem)
                then = self.parse(i + 1, then_end)
                self.mem = before
                other = self.parse(target, join)
                common = []
                while then and other and then[-1] == other[-1]:     # scenes that both paths end with
                    common.insert(0, then.pop())
                    other.pop()
                out.append(('if', cond, then, other))
                out += common
                i = join
            else:
                self.step(self.ins[i], out)
                i += 1
        return out

    def step(self, x, out):
        st, op = self.stack, x.op
        if op in (PUSH_INT, PUSH_CODE, PUSH_STR):
            st.append(x.arg)
        elif op == PUSH_LOCAL:
            st.append((x.arg, 0))
        elif op == MUL:
            b, a = st.pop(), st.pop()
            st.append(a * b)
        elif op == ADD:
            b, a = st.pop(), st.pop()
            st.append((a[0], a[1] + b) if isinstance(a, tuple) else '(%s + %s)' % (a, b))
        elif op == LOAD:
            a = st.pop()
            v = self.mem.get(a)
            st.append(v if isinstance(v, Choice) else self.locals.get(a[0], 'local[0x%x]' % a[0]))
        elif op == STORE:
            v, a = st.pop(), st.pop()
            self.mem[a] = v
        elif op == STORE_TO:
            a, v = st.pop(), st.pop()
            self.mem[a] = v
        elif op in OPSYM:
            b, a = st.pop(), st.pop()
            st.append((a, b) if isinstance(b, Choice) else '(%s %s %s)' % (a, OPSYM[op], b))
        elif op == GET_FLAG:
            n = st.pop()
            st.append(Choice(0, None) if n == self.entry_flag else 'flag[%s]' % n)
        elif op == GET_GLOBAL:
            st.append('global[%s]' % st.pop())
        elif op == CHOICE:
            a, n = st.pop(), st.pop()
            self.choices += 1
            st.append(Choice(self.choices, tuple(self.mem[a[0], 4 * k] for k in range(n))))
            out.append(('choice', st[-1]))
        elif op != ARGC:
            if op == VOICE_REGISTER and isinstance(st[-1], str):
                out.append(('voice', st[-2], st[-1]))
            elif op == VOICE_SCENE:
                out.append(('voice_scene', st[-1]))
            elif op == TITLE_CARD:
                out.append(('card',) + tuple(st[-4:-1]))
            elif op == PLAY:
                out.append(('play', st[-1]))
            st.clear()


# ----------------------------------------------------------------------------- voice numbering
class VoiceState:
    def __init__(self, other=None):
        self.prefixes = dict(other.prefixes) if other else {}       # speaker name -> voice prefix
        self.scene = other.scene if other else None
        self.counters = collections.Counter(other.counters if other else None)

    def join(self, a, b):
        """Continue after an if.  In the same voice scene, the path that got further sets the counter."""
        self.prefixes, self.scene = a.prefixes, a.scene
        self.counters = a.counters | b.counters if a.scene == b.scene else a.counters

    def next_id(self, prefix, sub):
        if not sub:
            self.counters[prefix] += 1
        return '%s%s%03d%d' % (prefix, self.scene, self.counters[prefix], sub)


# ----------------------------------------------------------------------------- extraction
class Extractor:
    def __init__(self, prof_path, game_dir):
        self.prof = prof = load_profile(prof_path, REQUIRED)
        self.arc = os.path.join(game_dir, prof['script_archive'])
        self.index = bgi_archive.read_index(self.arc)
        self.clips = bgi_archive.read_index(os.path.join(game_dir, prof['voice_archive']))
        self.titles = [name for _, name in read_names(self.entry('ScenarioDB'), 64, prof)]
        self.resources = dict(read_names(self.entry('BitmapNameDB'), 32, prof))
        self.functions = {int(a, 0): name for name, a in prof['functions'].items()}
        main = disasm(self.entry('mainscript'), prof)
        self.speaker_tables = {}
        for name, op in (('voice_link', VOICE_LINK), ('voice_counter', VOICE_COUNTER), ('voice_sub', VOICE_SUB)):
            addr, strings = find_function(main, op)
            self.functions[addr] = name
            self.speaker_tables[name] = strings
        self.clip_calls = clip_functions(main, find_function(main, CLIP_PLAY)[0], find_function(main, CLIP_WAIT)[0])
        self.scenarios = {t: self.events('Scenario%04d' % n) for n, t in enumerate(self.titles)}
        self.chapters = []          # (file stem, title, records), in story order
        self.missing = []           # (voice id, Line): voiced lines whose clip is not in the archive
        self.played = []            # (voice id, Line): clips that a function plays; text None: not the voice of a line
        self.scene_of = {}          # scenario title -> scene id
        self.prefixes = {}          # every registered speaker name -> voice prefix
        self.card = None            # title card shown since the last scene
        self.chapter = None         # title card of the current file
        self.wanted = []            # branches the next scene is in: (id, open text, switch text, close text)
        self.shown = []             # branches opened in the current file
        self.branches = 0
        self.walk(Route(main, prof).tree, VoiceState())
        self.close_chapter()
        self.unplayed = [t for t in self.titles if t not in self.scene_of]
        self.placeholders = [t for t in self.unplayed if all(
            re.search(prof.get('placeholder', '(?!)'), text) for text in self.messages(t))]

    def entry(self, name):
        return bgi_archive.decode_dsc(bgi_archive.read_entry(self.arc, self.index, name))

    def events(self, name):
        """The ('message', text, plate or None, clip or None), ('clip', voice id) and (function name, *arguments)
        events of a scenario.  The clip of a message is one that starts right before it and still plays."""
        out = []
        st = []
        clip = None
        for x in disasm(self.entry(name), self.prof):
            if x.op in (PUSH_INT, PUSH_CODE, PUSH_STR):
                st.append(x.arg)
            elif x.op == MUL:
                b, a = st.pop(), st.pop()
                st.append(a * b)
            elif x.op != ARGC:
                if clip and x.op not in (RUBY, MESSAGE):
                    out.append(('clip', clip))
                    clip = None
                if x.op == MESSAGE:
                    out.append(('message', st[0], st[1] or None, clip))
                    clip = None
                elif x.op == CALL_MAIN and st[-1] in self.functions:
                    out.append((self.functions[st[-1]],) + tuple(st[:-1]))
                elif x.op == CALL_MAIN and st[-1] in self.clip_calls:
                    numbers, waits = self.clip_calls[st[-1]]
                    clips = [self.clip_name(n) for n in numbers]
                    if not waits:
                        clip = clips.pop()
                    out += [('clip', c) for c in clips]
                st = []
        return out

    def messages(self, title):
        return [e[1] for e in self.scenarios[title] if e[0] == 'message']

    def resource(self, category, number):
        return self.resources[category << 20 | number // 1000 << 10 | number % 1000]

    def clip_name(self, number):
        """Archive name of a fixed clip.  The resource table can differ from it in upper and lower case."""
        name = self.resource(CATEGORY_CLIP, number)
        return next((c for c in self.clips if c.lower() == name.lower()), name)

    def clip_speaker(self, clip, plate, prefixes):
        """The speaker if a clip that starts right before an unvoiced message is clearly its voice, else None.
        Without a plate that is the one owner of the clip's prefix; a plate must name several speakers."""
        names = {n: p for n, p in prefixes.items() if n not in self.prof.get('masked', [])}
        owners = [n for n, p in names.items() if clip.startswith(p)]
        if plate:
            return plate if not owners and sum(1 for n in names if n in plate) > 1 else None
        return owners[0] if len(owners) == 1 else None

    def canon(self, plate, prefixes):
        """The real speaker of a plate: another name with the same voice prefix, if the plate is a mask."""
        masked = self.prof.get('masked', [])
        if plate in masked and plate in prefixes:
            return next((n for n, p in prefixes.items() if p == prefixes[plate] and n not in masked), plate)
        return plate

    # ---- route walk
    def walk(self, items, state):
        for item in items:
            kind = item[0]
            if kind == 'voice':
                state.prefixes[item[1]] = self.prefixes[item[1]] = item[2]
            elif kind == 'voice_scene':
                if state.scene != item[1]:
                    state.counters.clear()
                state.scene = item[1]
            elif kind == 'card':
                self.card = item[1:]
            elif kind == 'choice':
                self.sync_branches()
                self.recs.append(('comment', 'choice: ' + ' | '.join(
                    '%d) %s' % (k + 1, o) for k, o in enumerate(item[1].options))))
            elif kind == 'if':
                self.walk_if(item, state)
            elif kind == 'play':
                self.play(item[1], state)

    def walk_if(self, item, state):
        _, cond, then, other = item
        self.branches += 1
        arms = [(('if', self.branches), 'if %s' % (cond,), None, 'endif'),
                (('if', self.branches), 'if !%s' % (cond,), 'else', 'endif')]
        is_entry = False
        if isinstance(cond, tuple):                                 # (number, Choice)
            k, choice = cond
            is_entry = choice.options is None
            arms = [None, None]
            if not is_entry:
                text = 'branch: choice → %s' % choice.options[k]
                arms[0] = (('choice', choice.no), text, text, 'branch: end')
        states = []
        chapter, files = self.chapter, len(self.chapters)
        for arm, part in zip(arms, (then, other)):
            if is_entry:
                self.close_chapter()
            elif len(self.chapters) > files:                        # the else-part goes on with the old chapter
                self.card = chapter
            if arm:
                self.wanted.append(arm)
            states.append(VoiceState(state))
            self.walk(part, states[-1])
            if arm:
                self.wanted.pop()
        state.join(*states)

    def sync_branches(self):
        """Close and open branch comments so that the next record is in the wanted branches."""
        n = 0
        while n < min(len(self.shown), len(self.wanted)) and self.shown[n] == self.wanted[n]:
            n += 1
        switch = n < min(len(self.shown), len(self.wanted)) and self.shown[n][0] == self.wanted[n][0]
        while len(self.shown) > n + switch:
            self.recs.append(('comment', self.shown.pop()[3]))
        if switch:
            self.shown[n] = self.wanted[n]
            self.recs.append(('comment', self.wanted[n][2]))
        for branch in self.wanted[len(self.shown):]:
            self.shown.append(branch)
            self.recs.append(('comment', branch[1]))

    def close_chapter(self):
        while self.shown:
            self.recs.append(('comment', self.shown.pop()[3]))
        self.recs = None
        self.card = None

    def open_chapter(self, title, month=0, day=0):
        self.close_chapter()
        self.chapter = (title, month, day)
        stem = '%02d_%s' % (len(self.chapters) + 1, re.sub(r'[\\/:*?"<>|]', '_', title))
        self.recs = []
        self.chapters.append((stem, title + (' (%d/%d)' % (month, day) if month else ''), self.recs))

    def play(self, title, state):
        if title in self.scene_of:
            if self.recs is not None:                               # otherwise a replay of a single scene
                self.sync_branches()
                self.recs.append(('comment', "call: %s (%s) -- that scene's text plays here"
                                  % (self.scene_of[title], title)))
            return
        if self.card or self.recs is None:
            self.open_chapter(*(self.card or (title,)))
        self.sync_branches()
        stem = self.chapters[-1][0]
        no = sum(1 for r in self.recs if r[0] == 'scene') + 1
        scene = self.scene_of[title] = '%s-%03d' % (stem, no)
        self.recs.append(('scene', no))
        self.recs.append(('comment', 'title: %s' % title))
        plate = None                                                # speaker whose bracket is still open
        depth = 0
        link, sub = None, 0                                         # set for the next message
        for e in self.scenarios[title]:
            if e[0] == 'bg':
                self.recs.append(('comment', 'bg: %s' % self.resource(CATEGORY_BG, e[1])))
            elif e[0] == 'bgm_play':
                self.recs.append(('comment', 'bgm: %s' % e[1]))
            elif e[0] == 'bgm_stop':
                self.recs.append(('comment', 'bgm: stop'))
            elif e[0] == 'voice_link':
                link = self.speaker_tables['voice_link'][e[1]]
            elif e[0] == 'voice_sub':
                sub = e[1]
            elif e[0] == 'voice_counter':
                speaker = self.speaker_tables['voice_counter'][e[1]]
                state.counters[state.prefixes[speaker]] = e[2] - 1
            elif e[0] == 'clip':
                self.play_clip(e[1], stem, scene)
            else:
                _, text, name, clip = e
                if name or not depth:
                    plate, depth = name, 0
                if plate:
                    depth = max(0, depth + len(re.findall('[「『（“]', text)) - len(re.findall('[」』）”]', text)))
                char = self.canon(plate or link, state.prefixes)
                prefix = state.prefixes.get(plate or link)
                voice = state.next_id(prefix, sub) if prefix else None
                if voice and voice not in self.clips:
                    self.missing.append((voice, Line(stem, scene, plate, char, text, None)))
                    voice = None
                if clip:
                    speaker = None if prefix else self.clip_speaker(clip, plate or link, state.prefixes)
                    if speaker and clip in self.clips:
                        char, voice = speaker, clip
                        self.played.append((clip, Line(stem, scene, plate, char, text, clip)))
                    else:
                        self.play_clip(clip, stem, scene)
                self.recs.append(('line', plate, text, char, voice) if plate else ('narr', text, char, voice))
                link, sub = None, 0

    def play_clip(self, clip, stem, scene):
        """A clip that is not the voice of a line."""
        self.recs.append(('comment', 'voice: %s' % clip))
        self.played.append((clip, Line(stem, scene, None, None, None, clip)))

    def lines(self):
        """Every message in story order, as Line(file, scene, name, char, text, voice)."""
        for stem, _title, recs in self.chapters:
            scene = None
            for r in recs:
                if r[0] == 'scene':
                    scene = '%s-%03d' % (stem, r[1])
                elif r[0] == 'narr':
                    yield Line(stem, scene, None, r[2], r[1], r[3])
                elif r[0] == 'line':
                    yield Line(stem, scene, r[1], r[3], r[2], r[4])


def find_function(ins, op):
    """(address, strings in order) of the mainscript function that contains op."""
    at = next(i for i, x in enumerate(ins) if x.op == op)
    start = max(i for i in range(at) if ins[i].op == FUNC)
    return ins[start].addr, [x.arg for x in ins[start:at] if x.op == PUSH_STR]


def clip_functions(ins, play, wait):
    """{address: ([clip numbers], True if it waits for the end of a clip)} of the mainscript functions that call play."""
    numbers, waits = collections.defaultdict(list), set()
    for i, x in enumerate(ins):
        if x.op == FUNC:
            start = x.addr
        elif x.op == PUSH_CODE and x.arg == play:       # the arguments are (slot, number, volume)
            assert ins[i - 2].op == PUSH_INT, 'clip number is not fixed in function 0x%x' % start
            numbers[start].append(ins[i - 2].arg)
        elif x.op == PUSH_CODE and x.arg == wait:
            waits.add(start)
    return {a: (n, a in waits) for a, n in numbers.items()}


def voice_lines(prof_path, game_dir):
    """(all lines as a list of Line, [(voice id, Line)] for the voiced lines whose clip is absent,
    [(voice id, Line)] for the clips played by a function of their own; text None: not the voice of a line).

    Line = (file, scene, name, char, text, voice).  name is the plate (None: no plate), char the real
    speaker (None: narration), voice the clip name in the voice archive (None: unvoiced or absent)."""
    ex = Extractor(prof_path, game_dir)
    return list(ex.lines()), ex.missing, ex.played


# ----------------------------------------------------------------------------- output
def render(recs, stem, title, game_title, source_name):
    L = ['# %s — %s' % (game_title, title),
         '# source: %s' % source_name,
         '']
    for r in recs:
        k = r[0]
        if k == 'scene':
            L.append('')
            L.append('=== scene: %s-%03d ===' % (stem, r[1]))
        elif k == 'comment':
            L.append('# ' + r[1])
        else:
            plate, text, char, voice = r[1:] if k == 'line' else (None,) + r[1:]
            meta = []
            if plate != char:
                meta.append('char=%s' % char)
            if voice:
                meta.append('voice=%s' % voice)
            L.append('%s%s%s' % ('【%s】' % plate if plate else '', text,
                                 ('  # ' + ' '.join(meta)) if meta else ''))
    return '\n'.join(L) + '\n'


def write_stats(path, ex):
    lines = list(ex.lines())
    speech = sum(1 for x in lines if x.name)
    with open(path, 'w', encoding='utf-8', newline='\n') as f:
        f.write('total text lines: %d (narration %d, speech %d)\n' % (len(lines), len(lines) - speech, speech))
        f.write('messages in the scenario files: %d\n' % sum(len(ex.messages(t)) for t in ex.titles))
        f.write('voiced lines: %d (%d without a clip)\n'
                % (sum(1 for x in lines if x.voice) + len(ex.missing), len(ex.missing)))
        f.write('\n[per file: text lines, scenes]\n')
        per_file = collections.Counter(x.file for x in lines)
        for stem, _title, recs in ex.chapters:
            f.write('%s\t%d\t%d\n' % (stem, per_file[stem], sum(1 for r in recs if r[0] == 'scene')))
        f.write('\n[speaker by character (canonical)]\n')
        by_char = collections.Counter(x.char for x in lines if x.char)
        for k, v in by_char.most_common():
            f.write('%s\t%d\n' % (k, v))
        f.write('\n[speaker by displayed name plate]\n')
        for k, v in collections.Counter(x.name for x in lines if x.name).most_common():
            f.write('%s\t%d\n' % (k, v))
        f.write('\n[character lines per file]\n')
        for c, _n in by_char.most_common():
            cnt = collections.Counter(x.file for x in lines if x.char == c)
            f.write('%s\t%s\n' % (c, ', '.join('%s:%d' % (k, v) for k, v in sorted(cnt.items()))))
        f.write('\n[voice prefixes: clips used]\n')
        used = {x.voice for x in lines if x.voice}
        for name, prefix in ex.prefixes.items():
            f.write('%s\t%s\t%d\n' % (prefix, name, sum(1 for v in used if v.startswith(prefix))))
        f.write('\n[voiced lines without a clip: %d]\n' % len(ex.missing))
        for voice, x in ex.missing:
            f.write('%s\t%s\t%s\t%s\n' % (voice, x.scene, x.char, x.text))
        played = {voice for voice, _x in ex.played}
        f.write('\n[clips played by a function of their own: %d clips, %d calls]\n' % (len(played), len(ex.played)))
        for voice, x in ex.played:
            f.write('%s\t%s\t%s\n' % (voice, x.scene, x.text or '(no line)'))
        unused = [v for v in ex.clips if v not in used and v not in played]
        f.write('\n[clips that belong to no line: %d]\n' % len(unused))
        for voice in unused:
            f.write('%s\n' % voice)
        for head, titles in (('placeholder scenes, not written', ex.placeholders),
                             ('other scenes that the route never plays',
                              [t for t in ex.unplayed if t not in ex.placeholders])):
            f.write('\n[%s: %d scenes, %d messages]\n' % (head, len(titles), sum(len(ex.messages(t)) for t in titles)))
            for t in titles:
                f.write('Scenario%04d\t%s\t%s\n' % (ex.titles.index(t), t, ' / '.join(ex.messages(t))))


def main():
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    prof_path, game_dir, outdir = sys.argv[1:]
    ex = Extractor(prof_path, game_dir)
    os.makedirs(outdir, exist_ok=True)
    for stem, title, recs in ex.chapters:
        with open(os.path.join(outdir, stem + '.txt'), 'w', encoding='utf-8', newline='\n') as f:
            f.write(render(recs, stem, title, ex.prof['title'], ex.prof['script_archive']))
    write_stats(os.path.join(outdir, 'stats.txt'), ex)
    # machine-readable companion: one JSON object per text line, story order per file
    with open(os.path.join(outdir, 'script.jsonl'), 'w', encoding='utf-8', newline='\n') as f:
        for stem, _title, recs in ex.chapters:
            scene = None
            for r in recs:
                if r[0] == 'scene':
                    scene = '%s-%03d' % (stem, r[1])
                    continue
                rec = {'file': stem, 'scene': scene}
                if r[0] == 'narr':
                    rec.update(type='narration', text=r[1])
                    if r[2]:                                        # voiced, but shown without a plate
                        rec.update(char=r[2], voice=r[3])
                elif r[0] == 'line':
                    rec.update(type='speech', name=r[1], char=r[3], alt=r[1], text=r[2], voice=r[4])
                else:
                    rec.update(type='meta', text=r[1])
                f.write(json.dumps(rec, ensure_ascii=False) + '\n')
    print('done', sum(1 for _ in ex.lines()))


if __name__ == '__main__':
    main()
