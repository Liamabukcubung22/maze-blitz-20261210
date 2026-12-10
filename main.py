"""64-Maze Blitz: fastest Python solver.

Reads a batch of mazes from /input/<id>.in (or $MAKEFUN_INPUT_DIR) and
writes one shortest-path length per maze to /output/<id>.out (or
$MAKEFUN_OUTPUT_DIR). Falls back to stdin/stdout only when no input file
exists (sample check).

Algorithm: bidirectional breadth-first search over the whole grid packed
into Python big ints (one bit per cell, one padding bit per row so shifts
never wrap across rows). Each BFS layer is a handful of big-int shifts /
ORs / ANDs. When the search stays narrow after 128 layers (a long
corridor / perfect maze), it restarts with a flat padded bytearray deque
BFS, which is far faster for 1-wide corridors.
"""

import os
import sys

# blob chars -> '0'/'1' for int(..., 2): open cells 1, walls 0, '\n' 0.
_TBL = bytes.maketrans(b'.#SE\n', b'10110')
# row chars -> padded-grid bytes: open 0, wall 1.
_TD = bytes.maketrans(b'.#SE', b'\x00\x01\x00\x00')


def _solve_deque(rows, R, C):
    """Flat padded bytearray BFS. Fast when the search is narrow."""
    W = C + 2
    g = bytearray(b'\x01' * ((R + 2) * W))
    s = e = -1
    for r in range(R):
        row = rows[r]
        base = (r + 1) * W + 1
        g[base:base + C] = row.translate(_TD)
        j = row.find(b'S')
        if j >= 0:
            s = base + j
        j = row.find(b'E')
        if j >= 0:
            e = base + j
    q = [s]
    g[s] = 1
    head = 0
    d = 0
    lvl = 1
    ap = q.append
    while head < len(q):
        d += 1
        for _ in range(lvl):
            u = q[head]
            head += 1
            v = u - 1
            if not g[v]:
                if v == e:
                    return d
                g[v] = 1
                ap(v)
            v = u + 1
            if not g[v]:
                if v == e:
                    return d
                g[v] = 1
                ap(v)
            v = u - W
            if not g[v]:
                if v == e:
                    return d
                g[v] = 1
                ap(v)
            v = u + W
            if not g[v]:
                if v == e:
                    return d
                g[v] = 1
                ap(v)
        lvl = len(q) - head
    return -1


def _solve(rows, R, C):
    """Bidirectional bitset BFS over the whole grid as big ints."""
    blob = b'\n'.join(rows) + b'\n'
    N = R * (C + 1)
    ks = blob.find(b'S')
    ke = blob.find(b'E')
    O = int(blob.translate(_TBL), 2)
    # bit N-1-k is char k: right = >>1, left = <<1,
    # down = >>(C+1), up = <<(C+1); '\n' padding bits are 0 in O.
    FA = 1 << (N - 1 - ks)
    FB = 1 << (N - 1 - ke)
    AVA = O ^ FA
    AVB = O ^ FB
    S1 = C + 1
    da = db = 0
    while True:
        nA = ((FA >> 1) | (FA << 1) | (FA >> S1) | (FA << S1)) & AVA
        if nA & FB:
            return da + 1 + db
        if not nA:
            return -1
        AVA ^= nA
        FA = nA
        da += 1
        if da + db == 128 and N > 3000:
            if (O ^ AVA).bit_count() + (O ^ AVB).bit_count() < 300:
                return _solve_deque(rows, R, C)
        nB = ((FB >> 1) | (FB << 1) | (FB >> S1) | (FB << S1)) & AVB
        if nB & FA:
            return da + db + 1
        if not nB:
            return -1
        AVB ^= nB
        FB = nB
        db += 1
        if da + db == 128 and N > 3000:
            if (O ^ AVA).bit_count() + (O ^ AVB).bit_count() < 300:
                return _solve_deque(rows, R, C)


def solve_all(data):
    lines = data.split(b'\n')
    t = int(lines[0])
    idx = 1
    out = []
    ap = out.append
    for _ in range(t):
        p = lines[idx].split()
        r = int(p[0])
        c = int(p[1])
        idx += 1
        rows = lines[idx:idx + r]
        idx += r
        ap(str(_solve(rows, r, c)))
    return ('\n'.join(out) + '\n').encode()


def main():
    in_dir = os.environ.get('MAKEFUN_INPUT_DIR') or '/input'
    out_dir = os.environ.get('MAKEFUN_OUTPUT_DIR') or '/output'
    in_path = None
    try:
        for nm in os.listdir(in_dir):
            if nm.endswith('.in'):
                in_path = os.path.join(in_dir, nm)
                break
    except OSError:
        pass
    if in_path:
        with open(in_path, 'rb') as f:
            data = f.read()
        res = solve_all(data)
        try:
            os.makedirs(out_dir, exist_ok=True)
        except OSError:
            pass
        out_name = os.path.splitext(os.path.basename(in_path))[0] + '.out'
        with open(os.path.join(out_dir, out_name), 'wb') as f:
            f.write(res)
        return
    # No input file: stdin/stdout mode (sample check). Never block on a TTY.
    try:
        if sys.stdin.isatty():
            return
    except Exception:
        pass
    data = sys.stdin.buffer.read()
    if data:
        sys.stdout.buffer.write(solve_all(data))


main()
