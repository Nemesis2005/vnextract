#!/usr/bin/env python3
"""
BGI (Buriko General Interpreter) archive helpers.  Standard library only.

  * .arc archives (scripts, graphics, voice, ...): "PackFile    ", u32 count, count x 32-byte entries
    (16-byte NUL-padded cp932 name, u32 data_off from the end of the index, u32 size, 8 unused).
  * "DSC FORMAT 1.00" entries: u32 key at 0x10, u32 raw size at 0x14, u32 code count at 0x18,
    512 encrypted code depths at 0x20 and an MSB-first canonical Huffman bitstream at 0x220.
    A code >= 256 copies (code & 0xff) + 2 bytes from <next 12 bits> + 2 bytes back.
  * "CompressedBG___" version 1 images (version u16 at 0x2e): u16 w, h at 0x10, u32 bpp at 0x14,
    u32 intermediate length at 0x20, key at 0x24, encrypted table length at 0x28, table at 0x30.
    Then Huffman data, which unpacks to zero runs and literals, which are differences from the
    average of the left and upper pixels.
  * Audio entries: u32 header size (0x40), "bw  ", u32 Ogg size, then the Ogg data at 0x40.
"""
import heapq
import struct

DSC_MAGIC = b'DSC FORMAT 1.00\0'
CBG_MAGIC = b'CompressedBG___\0'
AUDIO_HEADER = 0x40


def read_index(path):
    with open(path, 'rb') as f:
        head = f.read(16)
        assert head[:12] == b'PackFile    ', head[:12]
        n = struct.unpack_from('<I', head, 12)[0]
        table = f.read(32 * n)
    base = 16 + 32 * n
    out = {}
    for i in range(n):
        name, off, sz = struct.unpack_from('<16sII', table, 32 * i)
        out[name.split(b'\0')[0].decode('cp932')] = (base + off, sz)
    return out


def read_entry(path, index, name):
    """Raw bytes of one archive entry."""
    off, sz = index[name]
    with open(path, 'rb') as f:
        f.seek(off)
        return f.read(sz)


def _decrypt(data, key, magic=0):
    """Subtract the engine's key stream from data.  magic is the DSC file's first u16, shifted left 16."""
    out = bytearray(len(data))
    for i, c in enumerate(data):
        v0 = 20021 * (key & 0xffff)
        v1 = ((magic | (key >> 16)) * 20021 + key * 346 + (v0 >> 16)) & 0xffff
        key = ((v1 << 16) + (v0 & 0xffff) + 1) & 0xffffffff     # "+", not "|": the carry matters
        out[i] = (c - v1) & 0xff
    return out


def _bit_string(data):
    """data as a str of '0'/'1', MSB first."""
    return bin(int.from_bytes(b'\1' + data, 'big'))[3:]


def decode_dsc(blob):
    """Decompress a DSC entry.  Any other blob is returned unchanged."""
    if blob[:16] != DSC_MAGIC:
        return blob
    magic = struct.unpack_from('<H', blob)[0] << 16
    key, size, count = struct.unpack_from('<III', blob, 0x10)
    depths = _decrypt(blob[0x20:0x220], key, magic)
    codes = {}                                                  # bit string -> symbol
    code = prev = 0
    for depth, sym in sorted((d, s) for s, d in enumerate(depths) if d):
        code <<= depth - prev
        prev = depth
        codes[format(code, '0%db' % depth)] = sym
        code += 1
    bits = _bit_string(blob[0x220:])
    out = bytearray()
    p = 0
    for _ in range(count):
        q = p + 1
        while bits[p:q] not in codes:
            assert q <= len(bits), 'DSC: bad code'
            q += 1
        sym = codes[bits[p:q]]
        p = q
        if sym < 256:
            out.append(sym)
        else:
            back = int(bits[p:p + 12], 2) + 2
            p += 12
            for _ in range((sym & 0xff) + 2):
                out.append(out[-back])
    assert len(out) == size, (len(out), size)
    return bytes(out)


def _varint(buf, p):
    """Little-endian base-128 number at buf[p].  Returns (value, next position)."""
    value = shift = 0
    while True:
        c = buf[p]
        p += 1
        value |= (c & 0x7f) << shift
        shift += 7
        if c < 0x80:
            return value, p


def _huffman_decode(freqs, data, length):
    """Decode length bytes.  The two lightest nodes join first; ties go to the lower node number."""
    heap = [(f, i) for i, f in enumerate(freqs) if f]
    heapq.heapify(heap)
    children = [None] * len(freqs)
    while len(heap) > 1:
        f0, n0 = heapq.heappop(heap)
        f1, n1 = heapq.heappop(heap)
        heapq.heappush(heap, (f0 + f1, len(children)))
        children.append((n0, n1))
    root = heap[0][1]
    bits = _bit_string(data)
    out = bytearray(length)
    p = 0
    for i in range(length):
        node = root
        while node >= 256:
            node = children[node][bits[p] == '1']
            p += 1
        out[i] = node
    return out


def _unpack_zero_runs(data):
    """Alternating <varint n><n literal bytes> and <varint n> (n zero bytes), starting with literals."""
    out = bytearray()
    p = 0
    zeros = False
    while p < len(data):
        n, p = _varint(data, p)
        if zeros:
            out += bytes(n)
        else:
            out += data[p:p + n]
            p += n
        zeros = not zeros
    return out


def _unpredict(data, w, h, step):
    """Undo in place the prediction from the left and upper pixels (their average where both exist)."""
    stride = w * step
    for i in range(step, stride):                               # first row: left only
        data[i] = (data[i] + data[i - step]) & 0xff
    for row in range(stride, stride * h, stride):
        for i in range(row, row + step):                        # first column: up only
            data[i] = (data[i] + data[i - stride]) & 0xff
        for i in range(row + step, row + stride):
            data[i] = (data[i] + ((data[i - step] + data[i - stride]) >> 1)) & 0xff


def decode_cbg(blob):
    """Decode a CompressedBG version 1 image to top-down BGRA, BGR or grey bytes (bpp 32, 24, 8)."""
    assert blob[:16] == CBG_MAGIC, blob[:16]
    version = struct.unpack_from('<H', blob, 0x2e)[0]
    assert version == 1, 'CompressedBG version %d' % version
    w, h, bpp = struct.unpack_from('<HHI', blob, 0x10)
    assert bpp in (8, 24, 32), 'CompressedBG bpp %d' % bpp
    length, key, table_size = struct.unpack_from('<III', blob, 0x20)
    table = _decrypt(blob[0x30:0x30 + table_size], key)
    freqs = []
    p = 0
    for _ in range(256):
        f, p = _varint(table, p)
        freqs.append(f)
    data = _unpack_zero_runs(_huffman_decode(freqs, blob[0x30 + table_size:], length))
    step = bpp // 8
    assert len(data) == w * h * step, (len(data), w, h, bpp)
    _unpredict(data, w, h, step)
    return {'w': w, 'h': h, 'bpp': bpp, 'data': bytes(data)}


def ogg_bytes(blob):
    """The Ogg data of a 'bw  ' audio entry; ValueError if blob is not one."""
    if len(blob) < AUDIO_HEADER or blob[4:8] != b'bw  ':
        raise ValueError('not a "bw  " audio entry')
    header, size = struct.unpack_from('<I4xI', blob)
    if header != AUDIO_HEADER or len(blob) < AUDIO_HEADER + size:
        raise ValueError('bad audio header: header size 0x%x, Ogg size %d, entry size %d' % (header, size, len(blob)))
    ogg = blob[AUDIO_HEADER:AUDIO_HEADER + size]
    if ogg[:4] != b'OggS':
        raise ValueError('audio entry does not hold Ogg data')
    return ogg
