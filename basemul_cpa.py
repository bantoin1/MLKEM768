"""CPA on the first basemul in mlkem-native indcpa_dec (ML-KEM-768, C path).
 
The arithmetic below is copied from mlkem-native's C source:
  poly.h      mlk_montgomery_reduce
  poly.c      mlk_fqmul, mlk_poly_ntt_c (7 layers, no final reduction), mlk_poly_mulcache_compute_c
  compress.h  mlk_scalar_decompress_d10
  poly_k.c    mlk_polyvec_basemul_acc_montgomery_cached_c, inner loop for k = 0:
      t[0]  = a[2i+1] * b_cache[i]        <- clean product, depends only on a[2i+1]
      t[0] += a[2i]   * b[2i]             <- sum, depends on a[2i] and a[2i+1]
      t[1]  = a[2i]   * b[2i+1]           <- clean product, depends only on a[2i]
      t[1] += a[2i+1] * b[2i]             <- sum, depends on both
"""
import numpy as np
 
Q, K, N_COEF = 3329, 3, 256
ZETAS = np.array([
 -1044,-758,-359,-1517,1493,1422,287,202,-171,622,1577,182,962,-1202,-1474,1468,
 573,-1325,264,383,-829,1458,-1602,-130,-681,1017,732,608,-1542,411,-205,-1571,
 1223,652,-552,1015,-1293,1491,-282,-1544,516,-8,-320,-666,-1618,-1162,126,1469,
 -853,-90,-271,830,107,-1421,-247,-951,-398,961,-1508,-725,448,-1065,677,-1275,
 -1103,430,555,843,-1251,871,1550,105,422,587,177,-235,-291,-460,1574,1653,
 -246,778,1159,-147,-777,1483,-602,1119,-1590,644,-872,349,418,329,-156,-75,
 817,1097,603,610,1322,-1285,-1465,384,-1215,-136,1218,-1335,-874,220,-1187,-1659,
 -1185,-1530,-1278,794,-1510,-854,-870,478,-108,-308,996,991,958,-1460,1522,1628], np.int64)
 
# ---------- exact integer emulation of mlkem-native ----------
HW8 = np.array([bin(i).count("1") for i in range(256)], np.uint8)
def hw32(x):
    x = np.asarray(x, np.int64) & 0xFFFFFFFF
    return (HW8[x & 255] + HW8[(x >> 8) & 255] + HW8[(x >> 16) & 255] + HW8[x >> 24]).astype(np.uint8)
 
def s16(x):                                   # reinterpret as int16 (C cast)
    x = np.asarray(x, np.int64) & 0xFFFF
    return np.where(x >= 0x8000, x - 0x10000, x)
 
def montgomery_reduce(a):
    a = np.asarray(a, np.int64)
    t = s16(((a & 0xFFFF) * 62209) & 0xFFFF)
    return (a - t * Q) >> 16                  # arithmetic shift, as in C
 
def fqmul(a, b):
    return montgomery_reduce(np.asarray(a, np.int64) * np.asarray(b, np.int64))
 
def decompress_d10(ct_u):                     # ct_u: (n, 320) bytes of one polynomial
    by = ct_u.reshape(ct_u.shape[0], 64, 5).astype(np.int64)
    t = np.stack([(by[..., 0] | (by[..., 1] << 8)) & 0x3FF,
                  ((by[..., 1] >> 2) | (by[..., 2] << 6)) & 0x3FF,
                  ((by[..., 2] >> 4) | (by[..., 3] << 4)) & 0x3FF,
                  ((by[..., 3] >> 6) | (by[..., 4] << 2)) & 0x3FF], -1).reshape(ct_u.shape[0], 256)
    return (t * Q + 512) >> 10                # in [0, q-1]
 
def ntt(r):                                   # r: (n, 256); mlk_poly_ntt_c, NO reduction at the end
    r = np.array(r, np.int64); k = 1
    for layer in range(1, 8):
        ln = 256 >> layer
        for start in range(0, 256, 2 * ln):
            z = ZETAS[k]; k += 1
            t = fqmul(r[:, start + ln:start + 2 * ln], z)
            r[:, start + ln:start + 2 * ln] = s16(r[:, start:start + ln] - t)
            r[:, start:start + ln] = s16(r[:, start:start + ln] + t)
    return r                                  # signed, |coeff| < 8q: the exact int16 the chip holds
 
def mulcache(b):                              # mlk_poly_mulcache_compute_c
    bc = np.empty((b.shape[0], 128), np.int64)
    for i in range(64):
        bc[:, 2 * i]     = fqmul(b[:, 4 * i + 1],  ZETAS[64 + i])
        bc[:, 2 * i + 1] = fqmul(b[:, 4 * i + 3], -ZETAS[64 + i])
    return bc
 
def known_inputs(cts, poly=0):
    """cts: (n, 1088) ciphertext bytes. Returns b, b_cache for polynomial `poly` of u."""
    cts = np.asarray(cts, np.uint8)
    b = ntt(decompress_d10(cts[:, 320 * poly:320 * (poly + 1)]))
    return b, mulcache(b)
 
# ---------- leakage models (hypotheses x traces) ----------
def model_clean(j, b, bc, hyps):
    """The first value written to an accumulator that depends on coefficient j alone."""
    m, h = j // 2, np.asarray(hyps, np.int64)[:, None] #J is the index of secret key. B known ciphertext numbers afterntt, BC the recomputed numbers from 
    #mulcache and hyps the list of guesses for the key value 0-3328
    x = b[:, 2 * m + 1] if j % 2 == 0 else bc[:, m]       # a0*b1  or  a1*b_cache
    return hw32(h * x[None, :]).astype(np.float32)
 
# ---------- CPA helpers ----------
def corr(H, T):
    """|Pearson| of every hypothesis row of H (h x n) with every column of T (n x s)."""
    Hc = H - H.mean(1, keepdims=True); Tc = T - T.mean(0)
    num = Hc @ Tc
    den = np.sqrt((Hc ** 2).sum(1))[:, None] * np.sqrt((Tc ** 2).sum(0))[None, :]
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.abs(np.nan_to_num(num / den))
 
def remove_operand_leakage(T, b, bc, i):
    """Regress out of every sample what the KNOWN operands of pair i explain on their own:
    HW and sign of b[2i], b[2i+1], b_cache[i] (their loads, sign extension, ...).
    Without this, the guesses 1, 2, 4, ..., 128 (which just predict HW(b)) win the CPA."""
    ops = (b[:, 2 * i], b[:, 2 * i + 1], bc[:, i])
    X = np.column_stack([np.ones(len(T))] + [hw32(o) for o in ops] + [(o < 0) for o in ops]).astype(np.float64)
    beta, *_ = np.linalg.lstsq(X, T.astype(np.float64), rcond=None)
    return (T - X @ beta).astype(np.float32)
 
 
def attack_pair(i, traces, b, bc, win, top=8, deconfound=True):
    """Recover a[2i], a[2i+1] from the samples `win` that cover basemul iteration i.
    Stage 1: CPA on each clean product -> short candidate lists (contain the ghost family k, 2k, k/2).
    Stage 2: score every candidate pair on the two accumulated sums, which are not
             invariant under doubling, and keep the best pair."""
    T = traces[:, win]; G = np.arange(Q)
    if deconfound:
        T = remove_operand_leakage(T, b, bc, i)
    c0 = corr(model_clean(2 * i, b, bc, G), T).max(1); c0[0] = 0
    c1 = corr(model_clean(2 * i + 1, b, bc, G), T).max(1); c1[0] = 0
    cand0 = np.argsort(c0)[::-1][:top]; cand1 = np.argsort(c1)[::-1][:top]
    a0 = cand0[:, None, None]; a1 = cand1[None, :, None]
    s0 = a1 * bc[None, None, :, i] + a0 * b[None, None, :, 2 * i]         # t[0] after k = 0
    s1 = a0 * b[None, None, :, 2 * i + 1] + a1 * b[None, None, :, 2 * i]   # t[1] after k = 0
    H0 = hw32(s0).reshape(top * top, -1).astype(np.float32)
    H1 = hw32(s1).reshape(top * top, -1).astype(np.float32)
    score = corr(H0, T).max(1) + corr(H1, T).max(1)
    best = int(score.argmax())
    return (int(cand0[best // top]), int(cand1[best % top]),
            int(cand0[0]), int(cand1[0]))       # pair after stage 2, and stage-1-only answers
 