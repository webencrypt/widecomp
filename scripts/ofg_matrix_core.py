"""Shared OFG / DEG5 / DEG6 core for matrix experiment."""
from __future__ import annotations

import hashlib
from typing import List

P = 2**31 - 2**24 + 1
N = 64

# DEG6 tap offsets (dispersed, not 0,16,32,48 blocks)
DEG6_A = [0, 7, 19, 31, 43, 55]
# DEG5: previous spread step-13
DEG5_A = [0, 13, 26, 39, 52]
# Quadratic OFG lanes
QOFG_STRIDE = 16


def add_mod(a, b, p=P):
    return (a + b) % p


def mul_mod(a, b, p=P):
    return (a * b) % p


def nums_const(i: int, j: int, tag: str, p: int = P) -> int:
    """NUMS finalizer constant c_{i,j} for the given tag.

    Seed format: ``"WideComp:{tag}:{i}:{j}"`` is hashed with SHA-256; the
    first four little-endian bytes of the digest are read as a 32-bit integer
    and reduced into ``{1, ..., p-1}`` via ``(v mod (p-1)) + 1``.
    """
    h = hashlib.sha256(f"WideComp:{tag}:{i}:{j}".encode()).digest()
    v = int.from_bytes(h[:4], "little") % (p - 1) + 1
    return v


def build_constants(t: int, n_terms: int, tag: str, p: int = P) -> list[list[int]]:
    tab = [[nums_const(i, j, tag, p) for j in range(n_terms)] for i in range(t)]
    # sanity: all nonzero, no row duplicates
    for i in range(t):
        assert all(c != 0 for c in tab[i])
        assert len(set(tab[i])) == n_terms
    return tab


def wh_int64(x: list[int]) -> list[int]:
    n = len(x)
    st = [int(v) for v in x]
    stride = 1
    while stride < n:
        for base in range(0, n, 2 * stride):
            for k in range(stride):
                a, b = st[base + k], st[base + stride + k]
                st[base + k] = a + b
                st[base + stride + k] = a - b
        stride <<= 1
    return st


def wh_modp(x: list[int], p: int = P) -> list[int]:
    return [int(v % p) for v in wh_int64(x)]


def cube_vec(v, p=P):
    return [pow(x, 3, p) for x in v]


def nums_rc(r: int, p: int = P) -> list[int]:
    """NUMS round constants RC_r for round r.

    Each cell i in {0, ..., N-1} is derived from an independent SHA-256 hash
    of the seed ``"WideComp:rc:{r}:{i}"``; the first four little-endian bytes
    of the digest are read as a 32-bit integer and reduced modulo p.  Using a
    per-(r, i) seed rules out the spurious "32-byte digest reused as 64
    limbs" pattern, which would silently set RC_r[i] = 0 for i >= 8.
    """
    out: list[int] = []
    for i in range(N):
        h = hashlib.sha256(f"WideComp:rc:{r}:{i}".encode()).digest()
        out.append(int.from_bytes(h[:4], "little") % p)
    return out


def nums_widehash_iv(dom: str = "", p: int = P, t_out: int = 16) -> list[int]:
    """NUMS WideHash initial value for a given application domain tag.

    IV(dom)_i = int_LE(SHA-256("WideHash:iv:{dom}:{i}")[0:4]) mod p,
    for i in {0, ..., t_out-1}.  The default domain is the empty string,
    matching the unflavoured benchmark harness.
    """
    out: list[int] = []
    for i in range(t_out):
        seed = f"WideHash:iv:{dom}:{i}".encode()
        h = hashlib.sha256(seed).digest()
        out.append(int.from_bytes(h[:4], "little") % p)
    return out


def wisp_round(x, r, p=P):
    rc = nums_rc(r, p)
    t = cube_vec([add_mod(xi, rc[i], p) for i, xi in enumerate(x)], p)
    return wh_modp(t, p)


def wisp_perm(x, R, p=P):
    for r in range(R):
        x = wisp_round(x, r, p)
        x = x[1:] + x[:1]
    return x


def wisp_rounds_prefix(x, R, p=P):
    cur = list(x)
    out = [list(cur)]
    for r in range(R):
        rc = nums_rc(r, p)
        cur = cube_vec([add_mod(cur[i], rc[i], p) for i in range(N)], p)
        cur = wh_modp(cur, p)
        cur = cur[1:] + cur[:1]
        out.append(list(cur))
    return out


def deg_extract(x, t, offsets, ctab, p=P) -> list[int]:
    out = []
    for i in range(t):
        prod = 1
        for j, aj in enumerate(offsets):
            idx = (i + aj) % N
            prod = mul_mod(prod, add_mod(x[idx], ctab[i][j], p), p)
        out.append(add_mod(x[i % N], prod, p))
    return out


def qofg_extract(x, t, p=P) -> list[int]:
    c = [nums_const(i, 0, "qc", p) for i in range(32)]
    d = [nums_const(i, 1, "qd", p) for i in range(32)]
    out = []
    for i in range(t):
        a = add_mod(x[(i + 0 * QOFG_STRIDE) % N], x[(i + 1 * QOFG_STRIDE) % N], p)
        u = add_mod(x[(i + 2 * QOFG_STRIDE) % N], c[i % 32], p)
        v = add_mod(x[(i + 3 * QOFG_STRIDE) % N], d[i % 32], p)
        out.append(add_mod(a, mul_mod(u, v, p), p))
    return out


# Prebuild constant tables
CTAB_DEG5_16 = build_constants(16, 5, "deg5")
CTAB_DEG6_16 = build_constants(16, 6, "deg6")
CTAB_DEG5_8 = build_constants(8, 5, "deg5b")
CTAB_DEG6_8 = build_constants(8, 6, "deg6b")


def scheme_hash(name: str, x, p=P) -> list[int]:
    if name == "WH5_t16":
        return wisp_perm(x, 5, p)[:16]
    if name == "WH5_t32":
        return wisp_perm(x, 5, p)[:32]
    if name == "WH3_DEG5_t8":
        return deg_extract(wisp_perm(x, 3, p), 8, DEG5_A, CTAB_DEG5_8, p)
    if name == "WH3_DEG5_t16":
        return deg_extract(wisp_perm(x, 3, p), 16, DEG5_A, CTAB_DEG5_16, p)
    if name == "WH3_DEG6_t8":
        return deg_extract(wisp_perm(x, 3, p), 8, DEG6_A, CTAB_DEG6_8, p)
    if name == "WH3_DEG6_t16":
        return deg_extract(wisp_perm(x, 3, p), 16, DEG6_A, CTAB_DEG6_16, p)
    if name == "WH4_qOFG_t16":
        return qofg_extract(wisp_perm(x, 4, p), 16, p)
    raise ValueError(name)


def visible_degree(name: str) -> int:
    if "WH5" in name:
        return 3**5
    core = 3**3
    if "DEG5" in name:
        return core * 5
    if "DEG6" in name:
        return core * 6
    if "qOFG" in name:
        return 3**4 * 2
    return 0
