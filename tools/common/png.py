#!/usr/bin/env python3
"""
PNG writing and RGBA drawing helpers shared by the engine tools.  Standard library only.
"""
import struct
import zlib


def bgra_to_rgba(b):
    a = bytearray(b)
    a[0::4], a[2::4] = b[2::4], b[0::4]
    return a


def png_bytes(w, h, rgba):
    def chunk(t, d):
        c = struct.pack('>I', len(d)) + t + d
        return c + struct.pack('>I', zlib.crc32(t + d) & 0xffffffff)
    stride = w * 4
    raw = b''.join(b'\0' + bytes(rgba[y * stride:(y + 1) * stride]) for y in range(h))
    return (b'\x89PNG\r\n\x1a\n'
            + chunk(b'IHDR', struct.pack('>IIBBBBB', w, h, 8, 6, 0, 0, 0))
            + chunk(b'IDAT', zlib.compress(raw, 6))
            + chunk(b'IEND', b''))


def write_png(path, w, h, rgba):
    with open(path, 'wb') as f:
        f.write(png_bytes(w, h, rgba))


def blit(dst, dw, dh, src, sw, sh, x0, y0):
    """Alpha-composite src (RGBA, straight alpha) onto dst at (x0, y0)."""
    for y in range(sh):
        dy = y0 + y
        if not 0 <= dy < dh:
            continue
        for x in range(sw):
            dx = x0 + x
            if not 0 <= dx < dw:
                continue
            s = (y * sw + x) * 4
            sa = src[s + 3]
            if sa == 0:
                continue
            d = (dy * dw + dx) * 4
            if sa == 255:
                dst[d:d + 4] = src[s:s + 4]
                continue
            da = dst[d + 3]
            oa = sa + da * (255 - sa) // 255
            for c in range(3):
                dst[d + c] = min(255, (src[s + c] * sa + dst[d + c] * da * (255 - sa) // 255) // max(oa, 1))
            dst[d + 3] = oa


DIGITS = {  # 3x5 bitmap font for sheet labels
    '0': '111101101101111', '1': '010110010010111', '2': '111001111100111',
    '3': '111001111001111', '4': '101101111001001', '5': '111100111001111',
    '6': '111100111101111', '7': '111001001001001', '8': '111101111101111',
    '9': '111101111001111', 'a': '010101111101101'}


def label(img, w, x0, y0, text, scale=3):
    for k, ch in enumerate(text):
        bits = DIGITS[ch]
        for i, bit in enumerate(bits):
            if bit != '1':
                continue
            for yy in range(scale):
                for xx in range(scale):
                    x = x0 + k * 4 * scale + (i % 3) * scale + xx
                    y = y0 + (i // 3) * scale + yy
                    p = (y * w + x) * 4
                    img[p:p + 4] = b'\xff\x00\x00\xff'
