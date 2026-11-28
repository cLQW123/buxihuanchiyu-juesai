"""Preserve the reference's two BF16 products when rotating H3's projections."""
import ninetoothed as nt
import ninetoothed.language as ntl


def arrangement(query_out, key_out, query, key, positions, cache, cache_rows):
    return query_out.tile((8, 2, 128)), key_out.tile((8, 2, 128)), query, key, positions, cache, cache_rows


def application(query_out, key_out, query, key, positions, cache, cache_rows):
    row = query_out.offsets(0)[:, None, None]
    head = query_out.offsets(1)[None, :, None]
    channel = query_out.offsets(2)[None, None, :]
    position = positions[row]
    position = ntl.where((position >= 0) & (position < cache_rows), position, 0)
    # The packed cache holds 48 cosines followed by 48 sines per row.
    frequency = channel % 48
    cosine = ntl.cast(cache[position, frequency], ntl.float32)
    sine = ntl.cast(cache[position, frequency + 48], ntl.float32)
    partner = (channel + 48) % 96
    sign = ntl.where(channel < 48, -1.0, 1.0)
    q = query[row, head, channel]
    k = key[row, head, channel]
    paired_q = ntl.cast(query[row, head, partner], ntl.float32) * sign
    paired_k = ntl.cast(key[row, head, partner], ntl.float32) * sign
    # The reference rounds each product before adding the rotated terms.
    q_cos = (ntl.cast(q, ntl.float32) * cosine).to(query.dtype)
    q_sin = (paired_q * sine).to(query.dtype)
    k_cos = (ntl.cast(k, ntl.float32) * cosine).to(key.dtype)
    k_sin = (paired_k * sine).to(key.dtype)
    query_out = ntl.where(channel < 96, ntl.cast(q_cos, ntl.float32) + ntl.cast(q_sin, ntl.float32), q)
    key_out = ntl.where(channel < 96, ntl.cast(k_cos, ntl.float32) + ntl.cast(k_sin, ntl.float32), k)


def premake():
    q = nt.Tensor(3, dtype=nt.bfloat16, other=0)
    k = nt.Tensor(3, dtype=nt.bfloat16, other=0)
    indices = nt.Tensor(1, dtype=nt.int64, other=0)
    cache = nt.Tensor(2, dtype=nt.bfloat16, other=0)
    q_out = nt.Tensor(3, dtype=nt.bfloat16)
    k_out = nt.Tensor(3, dtype=nt.bfloat16)
    cache_rows = nt.Tensor(0, dtype=nt.int64)
    return arrangement, application, (q_out, k_out, q, k, indices, cache, cache_rows)
