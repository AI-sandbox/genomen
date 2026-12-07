"""Numba-accelerated kernels for Variant Interaction Discovery (vID) LD matching, eligibility, and clumping."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

try:
    from numba import njit, prange

    _HAS_NUMBA = True
except ImportError:  # pragma: no cover
    _HAS_NUMBA = False


if _HAS_NUMBA:

    @njit(cache=True)
    def _popcount64(x: np.uint64) -> np.int64:
        x = x - ((x >> np.uint64(1)) & np.uint64(0x5555555555555555))
        x = (x & np.uint64(0x3333333333333333)) + (
            (x >> np.uint64(2)) & np.uint64(0x3333333333333333)
        )
        x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
        return np.int64((x * np.uint64(0x0101010101010101)) >> np.uint64(56))

    @njit(cache=True)
    def _bsearch_i64(arr: np.ndarray, lo: int, hi: int, val: np.int64) -> int:
        while lo < hi:
            mid = (lo + hi) >> 1
            v = arr[mid]
            if v < val:
                lo = mid + 1
            elif v > val:
                hi = mid
            else:
                return mid
        return -1

    @njit(cache=True)
    def _cand_less_dedup(
        r2_a: np.int64,
        rmin_a: np.float32,
        rsum_a: np.float32,
        r2_b: np.int64,
        rmin_b: np.float32,
        rsum_b: np.float32,
    ) -> bool:
        if r2_a != r2_b:
            return r2_a < r2_b
        if rmin_a != rmin_b:
            return rmin_a > rmin_b
        return rsum_a > rsum_b

    @njit(cache=True)
    def _cand_less_order(
        u_a: np.int64,
        rmin_a: np.float32,
        rsum_a: np.float32,
        z_a: np.float64,
        r2_a: np.int64,
        u_b: np.int64,
        rmin_b: np.float32,
        rsum_b: np.float32,
        z_b: np.float64,
        r2_b: np.int64,
    ) -> bool:
        if u_a != u_b:
            return u_a < u_b
        if rmin_a != rmin_b:
            return rmin_a > rmin_b
        if rsum_a != rsum_b:
            return rsum_a > rsum_b
        if z_a != z_b:
            return z_a > z_b
        return r2_a < r2_b

    @njit(cache=True)
    def _sort_slice_dedup(
        rid2: np.ndarray,
        u2: np.ndarray,
        rmin: np.ndarray,
        rsum: np.ndarray,
        z2: np.ndarray,
        st: int,
        en: int,
    ) -> None:
        m = en - st
        if m <= 32:
            for i in range(st + 1, en):
                kr = rid2[i]
                ku = u2[i]
                km = rmin[i]
                ks = rsum[i]
                kz = z2[i]
                j = i - 1
                while j >= st and _cand_less_dedup(kr, km, ks, rid2[j], rmin[j], rsum[j]):
                    rid2[j + 1] = rid2[j]
                    u2[j + 1] = u2[j]
                    rmin[j + 1] = rmin[j]
                    rsum[j + 1] = rsum[j]
                    z2[j + 1] = z2[j]
                    j -= 1
                rid2[j + 1] = kr
                u2[j + 1] = ku
                rmin[j + 1] = km
                rsum[j + 1] = ks
                z2[j + 1] = kz
            return
        # Heapsort (O(m log m) worst case, zero extra allocations)
        for start in range(m // 2 - 1, -1, -1):
            root = start
            while True:
                child = 2 * root + 1
                if child >= m:
                    break
                if child + 1 < m and _cand_less_dedup(
                    rid2[st + child],
                    rmin[st + child],
                    rsum[st + child],
                    rid2[st + child + 1],
                    rmin[st + child + 1],
                    rsum[st + child + 1],
                ):
                    child += 1
                if _cand_less_dedup(
                    rid2[st + root],
                    rmin[st + root],
                    rsum[st + root],
                    rid2[st + child],
                    rmin[st + child],
                    rsum[st + child],
                ):
                    a, b = st + root, st + child
                    rid2[a], rid2[b] = rid2[b], rid2[a]
                    u2[a], u2[b] = u2[b], u2[a]
                    rmin[a], rmin[b] = rmin[b], rmin[a]
                    rsum[a], rsum[b] = rsum[b], rsum[a]
                    z2[a], z2[b] = z2[b], z2[a]
                    root = child
                else:
                    break
        for end in range(m - 1, 0, -1):
            a, b = st, st + end
            rid2[a], rid2[b] = rid2[b], rid2[a]
            u2[a], u2[b] = u2[b], u2[a]
            rmin[a], rmin[b] = rmin[b], rmin[a]
            rsum[a], rsum[b] = rsum[b], rsum[a]
            z2[a], z2[b] = z2[b], z2[a]
            root = 0
            while True:
                child = 2 * root + 1
                if child >= end:
                    break
                if child + 1 < end and _cand_less_dedup(
                    rid2[st + child],
                    rmin[st + child],
                    rsum[st + child],
                    rid2[st + child + 1],
                    rmin[st + child + 1],
                    rsum[st + child + 1],
                ):
                    child += 1
                if _cand_less_dedup(
                    rid2[st + root],
                    rmin[st + root],
                    rsum[st + root],
                    rid2[st + child],
                    rmin[st + child],
                    rsum[st + child],
                ):
                    a, b = st + root, st + child
                    rid2[a], rid2[b] = rid2[b], rid2[a]
                    u2[a], u2[b] = u2[b], u2[a]
                    rmin[a], rmin[b] = rmin[b], rmin[a]
                    rsum[a], rsum[b] = rsum[b], rsum[a]
                    z2[a], z2[b] = z2[b], z2[a]
                    root = child
                else:
                    break

    @njit(cache=True)
    def _sort_slice_order(
        rid2: np.ndarray,
        u2: np.ndarray,
        rmin: np.ndarray,
        rsum: np.ndarray,
        z2: np.ndarray,
        st: int,
        en: int,
    ) -> None:
        m = en - st
        if m <= 32:
            for i in range(st + 1, en):
                kr = rid2[i]
                ku = u2[i]
                km = rmin[i]
                ks = rsum[i]
                kz = z2[i]
                j = i - 1
                while j >= st and _cand_less_order(
                    ku, km, ks, kz, kr, u2[j], rmin[j], rsum[j], z2[j], rid2[j]
                ):
                    rid2[j + 1] = rid2[j]
                    u2[j + 1] = u2[j]
                    rmin[j + 1] = rmin[j]
                    rsum[j + 1] = rsum[j]
                    z2[j + 1] = z2[j]
                    j -= 1
                rid2[j + 1] = kr
                u2[j + 1] = ku
                rmin[j + 1] = km
                rsum[j + 1] = ks
                z2[j + 1] = kz
            return
        for start in range(m // 2 - 1, -1, -1):
            root = start
            while True:
                child = 2 * root + 1
                if child >= m:
                    break
                if child + 1 < m and _cand_less_order(
                    u2[st + child],
                    rmin[st + child],
                    rsum[st + child],
                    z2[st + child],
                    rid2[st + child],
                    u2[st + child + 1],
                    rmin[st + child + 1],
                    rsum[st + child + 1],
                    z2[st + child + 1],
                    rid2[st + child + 1],
                ):
                    child += 1
                if _cand_less_order(
                    u2[st + root],
                    rmin[st + root],
                    rsum[st + root],
                    z2[st + root],
                    rid2[st + root],
                    u2[st + child],
                    rmin[st + child],
                    rsum[st + child],
                    z2[st + child],
                    rid2[st + child],
                ):
                    a, b = st + root, st + child
                    rid2[a], rid2[b] = rid2[b], rid2[a]
                    u2[a], u2[b] = u2[b], u2[a]
                    rmin[a], rmin[b] = rmin[b], rmin[a]
                    rsum[a], rsum[b] = rsum[b], rsum[a]
                    z2[a], z2[b] = z2[b], z2[a]
                    root = child
                else:
                    break
        for end in range(m - 1, 0, -1):
            a, b = st, st + end
            rid2[a], rid2[b] = rid2[b], rid2[a]
            u2[a], u2[b] = u2[b], u2[a]
            rmin[a], rmin[b] = rmin[b], rmin[a]
            rsum[a], rsum[b] = rsum[b], rsum[a]
            z2[a], z2[b] = z2[b], z2[a]
            root = 0
            while True:
                child = 2 * root + 1
                if child >= end:
                    break
                if child + 1 < end and _cand_less_order(
                    u2[st + child],
                    rmin[st + child],
                    rsum[st + child],
                    z2[st + child],
                    rid2[st + child],
                    u2[st + child + 1],
                    rmin[st + child + 1],
                    rsum[st + child + 1],
                    z2[st + child + 1],
                    rid2[st + child + 1],
                ):
                    child += 1
                if _cand_less_order(
                    u2[st + root],
                    rmin[st + root],
                    rsum[st + root],
                    z2[st + root],
                    rid2[st + root],
                    u2[st + child],
                    rmin[st + child],
                    rsum[st + child],
                    z2[st + child],
                    rid2[st + child],
                ):
                    a, b = st + root, st + child
                    rid2[a], rid2[b] = rid2[b], rid2[a]
                    u2[a], u2[b] = u2[b], u2[a]
                    rmin[a], rmin[b] = rmin[b], rmin[a]
                    rsum[a], rsum[b] = rsum[b], rsum[a]
                    z2[a], z2[b] = z2[b], z2[a]
                    root = child
                else:
                    break

    @njit(parallel=True, cache=True)
    def _numba_build_proxy_matches(
        lo_loc: np.ndarray,
        hi_loc: np.ndarray,
        unit_dense: np.ndarray,
        z: np.ndarray,
        p_ptr: np.ndarray,
        p_dst: np.ndarray,
        p_r2: np.ndarray,
        pk_keys: np.ndarray,
        pk_ptr: np.ndarray,
        pk_rids: np.ndarray,
    ):
        n = len(lo_loc)
        n_pk = len(pk_keys)
        raw_cnt = np.zeros(n, dtype=np.int64)
        for r in prange(n):
            a = lo_loc[r]
            b = hi_loc[r]
            ur = unit_dense[r]
            cnt = np.int64(0)
            for ia in range(p_ptr[a], p_ptr[a + 1]):
                ua = p_dst[ia]
                for ib in range(p_ptr[b], p_ptr[b + 1]):
                    ub = p_dst[ib]
                    if ua == ub:
                        continue
                    k = ua if ua < ub else ub
                    l = ub if ua < ub else ua
                    qkey = (k << np.int64(32)) | l
                    pos = _bsearch_i64(pk_keys, 0, n_pk, qkey)
                    if pos >= 0:
                        for q in range(pk_ptr[pos], pk_ptr[pos + 1]):
                            if unit_dense[pk_rids[q]] != ur:
                                cnt += 1
            raw_cnt[r] = cnt

        raw_off = np.zeros(n + 1, dtype=np.int64)
        for r in range(n):
            raw_off[r + 1] = raw_off[r] + raw_cnt[r]
        total_raw = raw_off[n]
        if total_raw == 0:
            return (
                np.zeros(n + 1, dtype=np.int64),
                np.empty(0, dtype=np.int64),
                np.empty(0, dtype=np.int64),
                np.empty(0, dtype=np.int64),
                np.empty(0, dtype=np.int64),
            )

        raw_rid2 = np.empty(total_raw, dtype=np.int64)
        raw_u2 = np.empty(total_raw, dtype=np.int64)
        raw_rmin = np.empty(total_raw, dtype=np.float32)
        raw_rsum = np.empty(total_raw, dtype=np.float32)
        raw_z2 = np.empty(total_raw, dtype=np.float64)
        dedup_cnt = np.zeros(n, dtype=np.int64)
        link_cnt = np.zeros(n, dtype=np.int64)

        for r in prange(n):
            st = raw_off[r]
            en = raw_off[r + 1]
            if st == en:
                continue
            a = lo_loc[r]
            b = hi_loc[r]
            ur = unit_dense[r]
            w = st
            for ia in range(p_ptr[a], p_ptr[a + 1]):
                ua = p_dst[ia]
                ra = p_r2[ia]
                for ib in range(p_ptr[b], p_ptr[b + 1]):
                    ub = p_dst[ib]
                    if ua == ub:
                        continue
                    rb = p_r2[ib]
                    k = ua if ua < ub else ub
                    l = ub if ua < ub else ua
                    qkey = (k << np.int64(32)) | l
                    pos = _bsearch_i64(pk_keys, 0, n_pk, qkey)
                    if pos >= 0:
                        rm = ra if ra < rb else rb
                        rs = ra + rb
                        for q in range(pk_ptr[pos], pk_ptr[pos + 1]):
                            r2_idx = pk_rids[q]
                            u2_v = unit_dense[r2_idx]
                            if u2_v != ur:
                                raw_rid2[w] = r2_idx
                                raw_u2[w] = u2_v
                                raw_rmin[w] = rm
                                raw_rsum[w] = rs
                                raw_z2[w] = z[r2_idx]
                                w += 1

            m = w - st
            if m > 1:
                _sort_slice_dedup(raw_rid2, raw_u2, raw_rmin, raw_rsum, raw_z2, st, w)
                # Keep first (best rmin, rsum) per unique rid2
                out_w = st + 1
                prev = raw_rid2[st]
                for i in range(st + 1, w):
                    cur = raw_rid2[i]
                    if cur != prev:
                        raw_rid2[out_w] = cur
                        raw_u2[out_w] = raw_u2[i]
                        raw_rmin[out_w] = raw_rmin[i]
                        raw_rsum[out_w] = raw_rsum[i]
                        raw_z2[out_w] = raw_z2[i]
                        out_w += 1
                        prev = cur
                m = out_w - st
                if m > 1:
                    _sort_slice_order(raw_rid2, raw_u2, raw_rmin, raw_rsum, raw_z2, st, out_w)
            dedup_cnt[r] = m
            lc = np.int64(0)
            for i in range(st, st + m):
                r2_idx = raw_rid2[i]
                if r2_idx > r and (lo_loc[r2_idx] != a or hi_loc[r2_idx] != b):
                    lc += 1
            link_cnt[r] = lc

        m_ptr = np.zeros(n + 1, dtype=np.int64)
        l_ptr = np.zeros(n + 1, dtype=np.int64)
        for r in range(n):
            m_ptr[r + 1] = m_ptr[r] + dedup_cnt[r]
            l_ptr[r + 1] = l_ptr[r] + link_cnt[r]

        m_u2 = np.empty(m_ptr[n], dtype=np.int64)
        m_r2 = np.empty(m_ptr[n], dtype=np.int64)
        lk_r1 = np.empty(l_ptr[n], dtype=np.int64)
        lk_r2 = np.empty(l_ptr[n], dtype=np.int64)

        for r in prange(n):
            cnt = dedup_cnt[r]
            if cnt == 0:
                continue
            st_in = raw_off[r]
            st_out = m_ptr[r]
            a = lo_loc[r]
            b = hi_loc[r]
            lw = l_ptr[r]
            for j in range(cnt):
                r2_idx = raw_rid2[st_in + j]
                m_u2[st_out + j] = raw_u2[st_in + j]
                m_r2[st_out + j] = r2_idx
                if r2_idx > r and (lo_loc[r2_idx] != a or hi_loc[r2_idx] != b):
                    lk_r1[lw] = r
                    lk_r2[lw] = r2_idx
                    lw += 1

        return m_ptr, m_u2, m_r2, lk_r1, lk_r2

    @njit(cache=True)
    def _numba_extract_exact_tuples(
        pk_ptr: np.ndarray,
        pk_rids: np.ndarray,
        unit: np.ndarray,
        z: np.ndarray,
    ):
        n_pk = len(pk_ptr) - 1
        cnt = np.int64(0)
        for s in range(n_pk):
            st = pk_ptr[s]
            en = pk_ptr[s + 1]
            if en - st < 2:
                continue
            for i in range(st, en):
                ui = unit[pk_rids[i]]
                for j in range(st, en):
                    if ui < unit[pk_rids[j]]:
                        cnt += 1
        za = np.empty(cnt, dtype=np.float64)
        zb = np.empty(cnt, dtype=np.float64)
        w = np.int64(0)
        for s in range(n_pk):
            st = pk_ptr[s]
            en = pk_ptr[s + 1]
            if en - st < 2:
                continue
            for i in range(st, en):
                ra = pk_rids[i]
                ui = unit[ra]
                z_a = z[ra]
                for j in range(st, en):
                    rb = pk_rids[j]
                    if ui < unit[rb]:
                        za[w] = z_a
                        zb[w] = z[rb]
                        w += 1
        return za, zb

    @njit(cache=True)
    def _numba_greedy_group(
        order: np.ndarray,
        unit_dense: np.ndarray,
        n_units: int,
        z: np.ndarray,
        m_ptr: np.ndarray,
        m_u2: np.ndarray,
        m_r2: np.ndarray,
    ):
        n = len(order)
        used = np.zeros(n, dtype=np.uint8)
        unit_stamp = np.full(n_units, -1, dtype=np.int64)

        anchors = np.empty(n, dtype=np.int64)
        m_rep = np.empty(n, dtype=np.int64)
        zsum = np.empty(n, dtype=np.float64)
        g_ptr = np.empty(n + 1, dtype=np.int64)
        g_members = np.empty(n, dtype=np.int64)

        n_g = np.int64(0)
        mem_w = np.int64(0)
        g_ptr[0] = 0

        for idx in range(n):
            r = order[idx]
            if used[r]:
                continue
            used[r] = 1
            anchors[n_g] = r
            g_members[mem_w] = r
            mem_w += 1
            zs = z[r]
            g_len = np.int64(1)
            st = m_ptr[r]
            en = m_ptr[r + 1]
            if st < en:
                unit_stamp[unit_dense[r]] = n_g
                for q in range(st, en):
                    u2 = m_u2[q]
                    r2_idx = m_r2[q]
                    if unit_stamp[u2] == n_g or used[r2_idx]:
                        continue
                    used[r2_idx] = 1
                    unit_stamp[u2] = n_g
                    g_members[mem_w] = r2_idx
                    mem_w += 1
                    zs += z[r2_idx]
                    g_len += 1
            m_rep[n_g] = g_len
            zsum[n_g] = zs
            n_g += 1
            g_ptr[n_g] = mem_w

        return anchors[:n_g], m_rep[:n_g], zsum[:n_g], g_ptr[: n_g + 1], g_members[:mem_w]

    @njit(cache=True)
    def _numba_slot_bitmask_build(
        mv_u: np.ndarray,
        slot_ids: np.ndarray,
        ai: np.ndarray,
        bi: np.ndarray,
        n_u: int,
        n_words: int,
    ):
        bits_exact = np.zeros((n_u, n_words), dtype=np.uint64)
        for i in range(len(mv_u)):
            u = mv_u[i]
            s = slot_ids[i]
            bits_exact[u, s >> 6] |= np.uint64(1) << np.uint64(s & 63)
        bits_tag = bits_exact.copy()
        for e in range(len(ai)):
            a = ai[e]
            b = bi[e]
            for w in range(n_words):
                bits_tag[a, w] |= bits_exact[b, w]
                bits_tag[b, w] |= bits_exact[a, w]
        return bits_exact, bits_tag

    @njit(parallel=True, cache=True)
    def _numba_both_bits(
        bits_tag: np.ndarray, ui: np.ndarray, uj: np.ndarray
    ) -> np.ndarray:
        n = len(ui)
        n_words = bits_tag.shape[1]
        out = np.empty((n, n_words), dtype=np.uint64)
        for r in prange(n):
            a = ui[r]
            b = uj[r]
            for w in range(n_words):
                out[r, w] = bits_tag[a, w] & bits_tag[b, w]
        return out

    @njit(parallel=True, cache=True)
    def _numba_cis_disjoint_fix_bits(
        both_bits: np.ndarray,
        bits_exact: np.ndarray,
        cis_close: np.ndarray,
        ui: np.ndarray,
        uj: np.ndarray,
        ptr: np.ndarray,
        dst: np.ndarray,
    ) -> None:
        """64-way bit-parallel exact check requiring distinct proxies (x != y) in each slot."""
        n_words = both_bits.shape[1]
        for k in prange(len(cis_close)):
            idx_row = cis_close[k]
            u_a = ui[idx_row]
            u_b = uj[idx_row]
            sa, ea = ptr[u_a], ptr[u_a + 1]
            sb, eb = ptr[u_b], ptr[u_b + 1]
            for w in range(n_words):
                cur = both_bits[idx_row, w]
                if cur == np.uint64(0):
                    continue
                a1 = np.uint64(0)
                a2 = np.uint64(0)
                for ia in range(sa, ea):
                    b = bits_exact[dst[ia], w]
                    a2 |= a1 & b
                    a1 |= b
                b1 = np.uint64(0)
                b2 = np.uint64(0)
                for ib in range(sb, eb):
                    b = bits_exact[dst[ib], w]
                    b2 |= b1 & b
                    b1 |= b
                both = a1 & b1
                need_common = both & (~a2) & (~b2)
                if need_common != np.uint64(0):
                    common = np.uint64(0)
                    ia = sa
                    ib = sb
                    while ia < ea and ib < eb:
                        xa = dst[ia]
                        xb = dst[ib]
                        if xa < xb:
                            ia += 1
                        elif xb < xa:
                            ib += 1
                        else:
                            common |= bits_exact[xa, w]
                            ia += 1
                            ib += 1
                    both = both & (~(need_common & common))
                both_bits[idx_row, w] = both

    @njit(parallel=True, cache=True)
    def _numba_popcount_rows(both_bits: np.ndarray) -> np.ndarray:
        n = both_bits.shape[0]
        n_words = both_bits.shape[1]
        counts = np.zeros(n, dtype=np.int64)
        for r in prange(n):
            c = np.int64(0)
            for w in range(n_words):
                x = both_bits[r, w]
                if x != np.uint64(0):
                    c += _popcount64(x)
            counts[r] = c
        return counts

    @njit(parallel=True, cache=True)
    def _numba_count_multifold_elig(
        both_bits: np.ndarray, n_est: int, n_folds: int, req: int
    ) -> np.ndarray:
        n = both_bits.shape[0]
        counts = np.zeros(n, dtype=np.int64)
        for r in prange(n):
            valid_e = np.int64(0)
            for e in range(n_est):
                base = e * n_folds
                hits = np.int64(0)
                for f in range(n_folds):
                    s = base + f
                    if (both_bits[r, s >> 6] >> np.uint64(s & 63)) & np.uint64(1):
                        hits += 1
                        if hits >= req:
                            valid_e += 1
                            break
            counts[r] = valid_e
        return counts

    @njit(cache=True)
    def _same_locus_numba(
        v1: np.int64,
        c1: np.int32,
        p1: np.int64,
        v2: np.int64,
        c2: np.int32,
        p2: np.int64,
        adj_ptr: np.ndarray,
        adj_dst: np.ndarray,
        h_bp: float,
    ) -> bool:
        if v1 == v2:
            return True
        if h_bp > 0.0 and c1 == c2:
            diff = p1 - p2
            if diff < 0:
                diff = -diff
            if diff <= h_bp:
                return True
        st = adj_ptr[v1]
        en = adj_ptr[v1 + 1]
        if st < en:
            return _bsearch_i64(adj_dst, st, en, v2) >= 0
        return False

    @njit(cache=True)
    def _numba_clump_pairs(
        vi_loc: np.ndarray,
        vj_loc: np.ndarray,
        ci: np.ndarray,
        cj: np.ndarray,
        pi: np.ndarray,
        pj: np.ndarray,
        adj_ptr: np.ndarray,
        adj_dst: np.ndarray,
        h_bp: float,
    ):
        n = len(vi_loc)
        kept_rows = np.empty(n, dtype=np.int64)
        kept_vi = np.empty(n, dtype=np.int64)
        kept_vj = np.empty(n, dtype=np.int64)
        kept_ci = np.empty(n, dtype=np.int32)
        kept_cj = np.empty(n, dtype=np.int32)
        kept_pi = np.empty(n, dtype=np.int64)
        kept_pj = np.empty(n, dtype=np.int64)
        absorbed = np.zeros(n, dtype=np.int64)
        n_kept = np.int64(0)

        for idx in range(n):
            v_i = vi_loc[idx]
            c_i = ci[idx]
            p_i = pi[idx]
            v_j = vj_loc[idx]
            c_j = cj[idx]
            p_j = pj[idx]
            hit = np.int64(-1)
            for k in range(n_kept):
                qv_i = kept_vi[k]
                qc_i = kept_ci[k]
                qp_i = kept_pi[k]
                qv_j = kept_vj[k]
                qc_j = kept_cj[k]
                qp_j = kept_pj[k]
                if (
                    _same_locus_numba(v_i, c_i, p_i, qv_i, qc_i, qp_i, adj_ptr, adj_dst, h_bp)
                    and _same_locus_numba(v_j, c_j, p_j, qv_j, qc_j, qp_j, adj_ptr, adj_dst, h_bp)
                ) or (
                    _same_locus_numba(v_i, c_i, p_i, qv_j, qc_j, qp_j, adj_ptr, adj_dst, h_bp)
                    and _same_locus_numba(v_j, c_j, p_j, qv_i, qc_i, qp_i, adj_ptr, adj_dst, h_bp)
                ):
                    hit = k
                    break
            if hit < 0:
                kept_rows[n_kept] = idx
                kept_vi[n_kept] = v_i
                kept_vj[n_kept] = v_j
                kept_ci[n_kept] = c_i
                kept_cj[n_kept] = c_j
                kept_pi[n_kept] = p_i
                kept_pj[n_kept] = p_j
                absorbed[n_kept] = 1
                n_kept += 1
            else:
                absorbed[hit] += 1

        return kept_rows[:n_kept], absorbed[:n_kept]


def build_sorted_unique_csr(
    n_nodes: int,
    ai: npt.NDArray[np.int64],
    bi: npt.NDArray[np.int64],
    *,
    include_self: bool = True,
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]]:
    """Build undirected CSR `(ptr, dst)` with strictly sorted unique neighbors per node."""
    if include_self:
        self_nodes = np.arange(n_nodes, dtype=np.int64)
        src = np.r_[self_nodes, ai, bi]
        dst = np.r_[self_nodes, bi, ai]
    else:
        src = np.r_[ai, bi]
        dst = np.r_[bi, ai]
    if len(src) == 0:
        return np.zeros(n_nodes + 1, dtype=np.int64), np.empty(0, dtype=np.int64)
    ord_sd = np.lexsort((dst, src))
    src = src[ord_sd]
    dst = dst[ord_sd]
    if len(src) > 1:
        keep = np.ones(len(src), dtype=np.bool_)
        keep[1:] = (src[1:] != src[:-1]) | (dst[1:] != dst[:-1])
        src = src[keep]
        dst = dst[keep]
    ptr = np.r_[0, np.cumsum(np.bincount(src, minlength=n_nodes))].astype(np.int64, copy=False)
    return ptr, dst.astype(np.int64, copy=False)
