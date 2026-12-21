# dta_padding.py
# Byte-level check of Stata .dta files for text left behind in string padding.
#
# Stata stores str# variables, and the variable names, formats, value-label names
# and variable labels, in fixed-width fields. A shorter value ends with a NUL byte
# and Stata does not clear the bytes after it, so when a value is replaced by a
# shorter one (e.g. a name blanked during anonymization) the rest of the old value
# stays in the saved file. Stata, pandas and pyreadstat all stop reading at the
# NUL, so this text is invisible in the data but readable in the raw file.
#
# A field is flagged if the bytes after its NUL contain a word of at least
# MIN_WORD_LEN letters, or a run of at least MIN_DIGITS digits, that is not visible
# anywhere in the same file (values, names, labels, value labels, notes, strLs) —
# neither as a whole word nor as the end of one, since a leftover usually lost its
# first characters. Leftovers that only repeat visible content (e.g. part of another
# row's value) are not flagged, and neither is binary noise: NUL-separated pieces
# with control bytes or invalid UTF-8 are skipped, and in formats 114-117 (which
# have no fixed encoding) only ASCII letters count. Hex strings mixing letters and
# digits (UUID/hash fragments, e.g. SurveyCTO instance IDs) and runs of a single
# repeated character (fillers such as 'xxxx' or '0000000') are ignored.
#
# Header leftovers are mostly old variable names, formats or value-label names, so a
# header field is only flagged if its leftover is free text (at least two words), and
# header flags are reported as one row per field type, listing the affected variables.
#
# Deterministic and local: the leftover text is never sent to the LLM, logged or
# written to the results — only counts and row numbers are reported. Files are only
# read, never modified.
#
# Supported: .dta formats 114-115 (Stata 10-12) and 117-119 (Stata 13 and later).
# Older formats are skipped.

import re
import bisect
import struct
import logging
import numpy as np

logger = logging.getLogger(__name__)

MIN_WORD_LEN = 3
MIN_DIGITS = 7
MAX_ROWS_LISTED = 10
CHUNK_ROWS = 50000

_TOKEN_RE = {True : re.compile(rf'[^\W\d_]{{{MIN_WORD_LEN},}}|[0-9]{{{MIN_DIGITS},}}'),  # UTF-8 (118-119)
             False: re.compile(rf'[A-Za-z]{{{MIN_WORD_LEN},}}|[0-9]{{{MIN_DIGITS},}}')}  # 114-117
_CONTROL_RE = re.compile(rb'[\x01-\x08\x0b\x0c\x0e-\x1f\x7f]')
_HEX_RE = re.compile(r'[0-9A-Fa-f-]{8,}')
_FREE_TEXT_RE = re.compile(r'[^\W\d_]{2,}\s+[^\W\d_]{2,}')
_NEW_WIDTHS = {32768: 8, 65526: 8, 65527: 4, 65528: 4, 65529: 2, 65530: 1}  # strL + numeric, formats 117-119
_OLD_WIDTHS = {251: 1, 252: 2, 253: 4, 254: 4, 255: 8}                       # numeric, formats 114-115


def _tokens(raw: bytes, utf8: bool) -> set:
    """Words and digit runs in visible content (decoded leniently)."""
    text = raw.decode('utf-8' if utf8 else 'latin-1', errors='replace')
    text = _HEX_RE.sub(lambda m: ' ' if re.search(r'\d', m.group()) and re.search(r'[A-Fa-f]', m.group())
                       else m.group(), text)
    return {t.lower() for t in _TOKEN_RE[utf8].findall(text) if len(set(t.lower())) > 1}


def _leftover_tokens(raw: bytes, utf8: bool) -> set:
    """Words and digit runs in leftover bytes, skipping pieces that look like binary noise."""
    tokens = set()
    for piece in raw.split(b'\x00'):
        if not piece or _CONTROL_RE.search(piece):
            continue
        if utf8:
            try:
                piece.decode('utf-8')
            except UnicodeDecodeError:
                continue
        tokens |= _tokens(piece, utf8)
    return tokens


def _free_text(raw: bytes, utf8: bool) -> bool:
    """True if a non-binary piece of the leftover holds at least two words."""
    return any(piece and not _CONTROL_RE.search(piece)
               and _FREE_TEXT_RE.search(piece.decode('utf-8' if utf8 else 'latin-1', errors='replace'))
               for piece in raw.split(b'\x00'))


def _hidden(tokens: set, vocab: set, reversed_vocab: list) -> bool:
    """True if a token is not visible in the file, neither as a whole word nor as the end of one."""
    for token in tokens - vocab:
        r = token[::-1]
        i = bisect.bisect_left(reversed_vocab, r)
        if i == len(reversed_vocab) or not reversed_vocab[i].startswith(r):
            return True
    return False


def _layout_new(f, head: bytes) -> dict:
    """Header of formats 117-119 (XML-like tags with a map of section offsets)."""
    release = int(head[head.index(b'<release>') + 9:head.index(b'</release>')])
    bo = '<' if b'<byteorder>LSF' in head else '>'
    wide = release >= 118
    i = head.index(b'<K>') + 3
    k = struct.unpack(bo + ('I' if release == 119 else 'H'), head[i:i + (4 if release == 119 else 2)])[0]
    i = head.index(b'<N>') + 3
    n = struct.unpack(bo + ('I' if release == 117 else 'Q'), head[i:i + (4 if release == 117 else 8)])[0]
    i = head.index(b'<map>') + 5
    m = struct.unpack(bo + '14Q', head[i:i + 112])
    f.seek(m[2] + 16)
    types = struct.unpack(bo + f'{k}H', f.read(2 * k))
    return {
        'release': release, 'n': n, 'k': k,
        'is_str': [t <= 2045 for t in types],
        'widths': [t if t <= 2045 else _NEW_WIDTHS[t] for t in types],
        'header': [('variable name', m[3] + 10, 129 if wide else 33, k),
                   ('format', m[5] + 9, 57 if wide else 49, k),
                   ('value label name', m[6] + 19, 129 if wide else 33, k),
                   ('variable label', m[7] + 17, 321 if wide else 81, k)],
        'data': m[9] + 6,
        'other': [(m[8], m[9]), (m[10], m[12])],  # notes/characteristics; strLs and value labels
    }


def _layout_old(f, head: bytes) -> dict:
    """Header of formats 114-115 (fixed 109-byte header, then fixed-width descriptor lists)."""
    release = head[0]
    bo = '>' if head[1] == 1 else '<'
    k, n = struct.unpack(bo + 'Hi', head[4:10])
    f.seek(109)
    types = list(f.read(k))
    pos = 109 + k
    header = [('data label', 10, 81, 1), ('variable name', pos, 33, k)]
    pos += 33 * k + 2 * (k + 1)                                  # varlist, srtlist
    header += [('format', pos, 49, k), ('value label name', pos + 49 * k, 33, k),
               ('variable label', pos + 82 * k, 81, k)]
    pos += 163 * k
    f.seek(pos)
    while True:                                                  # expansion fields: type (1), length (4)
        typ, length = struct.unpack(bo + 'Bi', f.read(5))
        if typ == 0 and length == 0:
            break
        f.seek(length, 1)
    data = f.tell()
    widths = [t if t <= 244 else _OLD_WIDTHS[t] for t in types]
    return {
        'release': release, 'n': n, 'k': k,
        'is_str': [t <= 244 for t in types],
        'widths': widths,
        'header': header,
        'data': data,
        'other': [(pos, data), (data + sum(widths) * n, None)],  # characteristics; value labels
    }


def _short_list(items: list) -> str:
    listed = ', '.join(str(i) for i in items[:MAX_ROWS_LISTED])
    return listed + (f" (+{len(items) - MAX_ROWS_LISTED} more)" if len(items) > MAX_ROWS_LISTED else '')


def check_dta_padding(file_path) -> list:
    """
    Scans a .dta file for hidden text in string padding (see module comment).
    Returns one row per variable with flagged values, and one row per header field type
    with flagged fields:
        {'variable', 'location', 'n_flagged', 'rows'}
    'location' is 'values' ('rows' lists the first observation numbers) or the header field
    type ('variable name', 'format', 'value label name', 'variable label', 'data label'),
    with 'variable' listing the first affected variables.
    The leftover text itself is never returned. Returns [] if nothing is flagged or the
    format is not supported; raises on a malformed file.
    """
    with open(file_path, 'rb') as f:
        head = f.read(4096)
        if head.startswith(b'<stata_dta>'):
            layout = _layout_new(f, head)
        elif head[:1] and head[0] in (114, 115):
            layout = _layout_old(f, head)
        else:
            logger.info("Skipping padding check for %s — .dta format not supported", file_path)
            return []

        utf8 = layout['release'] >= 118
        n, k, widths = layout['n'], layout['k'], layout['widths']
        reclen = sum(widths)
        offsets = np.cumsum([0] + widths[:-1])

        # --- header fields: split into visible part and leftover ---
        header_fields = []
        for location, pos, width, count in layout['header']:
            f.seek(pos)
            raw = f.read(width * count)
            for j in range(count):
                field = raw[j * width:(j + 1) * width]
                end = field.find(b'\x00')
                header_fields.append((location, j, field[:end] if end >= 0 else field,
                                      field[end + 1:] if end >= 0 else b''))
        names = [visible.decode('utf-8' if utf8 else 'latin-1', errors='replace')
                 for location, _, visible, _ in header_fields if location == 'variable name']

        # --- visible content of the file: header fields, notes, strLs, value labels ---
        vocab = set()
        for _, _, visible, _ in header_fields:
            vocab |= _tokens(visible, utf8)
        for start, end in layout['other']:
            f.seek(start)
            vocab |= _tokens(f.read(end - start) if end else f.read(), utf8)

        str_cols = [(j, offsets[j], widths[j]) for j in range(k) if layout['is_str'][j]]

        def _chunks():
            f.seek(layout['data'])
            for first in range(0, n, CHUNK_ROWS):
                n_rows = min(CHUNK_ROWS, n - first)
                block = f.read(reclen * n_rows)
                if len(block) < reclen * n_rows:
                    raise ValueError("file ends before the last observation")
                yield first, np.frombuffer(block, dtype=np.uint8).reshape(n_rows, reclen)

        def _ends(values):
            is_nul = values == 0
            return np.where(is_nul.any(axis=1), is_nul.argmax(axis=1), values.shape[1])

        # --- pass 1: visible string values ---
        for _, rows in _chunks():
            for j, off, width in str_cols:
                values = np.ascontiguousarray(rows[:, off:off + width])
                raw, ends = values.tobytes(), _ends(values)
                for value in {raw[r * width:r * width + ends[r]] for r in range(len(ends))}:
                    vocab |= _tokens(value, utf8)
        reversed_vocab = sorted(token[::-1] for token in vocab)

        # --- pass 2: leftovers in string values ---
        flagged = {}
        for first, rows in _chunks():
            for j, off, width in str_cols:
                values = np.ascontiguousarray(rows[:, off:off + width])
                ends = _ends(values)
                after_end = np.arange(width)[None, :] > ends[:, None]
                raw = values.tobytes()
                for r in np.nonzero(((values != 0) & after_end).any(axis=1))[0]:
                    leftover = raw[r * width + ends[r] + 1:(r + 1) * width]
                    if _hidden(_leftover_tokens(leftover, utf8), vocab, reversed_vocab):
                        flagged.setdefault(j, []).append(first + int(r) + 1)

    results = [{'variable': names[j], 'location': 'values', 'n_flagged': len(rows), 'rows': _short_list(rows)}
               for j, rows in sorted(flagged.items())]
    header_flagged = {}
    for location, j, _, leftover in header_fields:
        if leftover and _free_text(leftover, utf8) and _hidden(_leftover_tokens(leftover, utf8), vocab, reversed_vocab):
            header_flagged.setdefault(location, []).append(names[j] if location != 'data label' else '—')
    for location, variables in header_flagged.items():
        results.append({'variable': _short_list(variables), 'location': location,
                        'n_flagged': len(variables), 'rows': ''})
    return results
