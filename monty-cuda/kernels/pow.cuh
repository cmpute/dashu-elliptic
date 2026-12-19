/* pow.cuh: a^e mod N for every instance, the whole bit loop in one kernel
   of square and multiply by windows.

Copyright 2026 dashu-monty-cuda contributors.

This file is part of dashu-monty-cuda, a free program; you can redistribute
it and/or modify it under the terms of the GNU General Public License as
published by the Free Software Foundation; either version 3 of the License,
or (at your option) any later version.  See COPYING.
*/

/* Square and multiply from the top window down, W bits of the exponent a
   round (DMC_POW_W in inst.cu) and the same number of rounds for the whole
   batch: as many as the longest exponent takes.  An instance with a shorter
   exponent has zeros above its own top bit, and a zero digit squares a
   value that is still 1 W times: it starts its exponent where its first
   non-zero digit is.  A round does not branch on the digit (the products
   need whole groups in step): the factor a^digit is chosen among the
   powers a^1 ... a^(2^W - 1), which the kernel makes at its start, by
   selects.

   W = 1 is the plain square and multiply, two products a bit.  A wider
   window takes W + 1 products for W bits, 1.33 at W = 3 and 1.25 at W = 4,
   and the registers of 2^W - 1 more numbers.

   The base is the instance's number at Frame.a, the result goes to Frame.r.
   Frame.b is R^2 mod N, one number for all instances when bcast is set and
   else the instance's: the kernel makes the Montgomery form of 1 from it
   first.  The exponents are little-endian 32-bit words, `e_words` per
   instance, bit j of word i being bit 32 i + j of e.  The batch runs
   ceil(b_count / W) rounds, b_count being the bit length of the longest
   exponent: the windows tile the exponents from bit 0 up.

   The blocks are the DMC_TPB threads of every kernel.  A batch of up to a
   few hundred instances is one wave, and what it waits for is the latency
   of a chain of dependent products, one chain to a group of threads: the
   chain is what the window shortens.  Wider blocks did not help: the
   padding instances that fill the block are real work, and a warp of a
   chain seems to keep its scheduler near busy.

   ---------------------------------------------------------------------
   Bounds (R = 2^(32n), 16N <= R).  A Montgomery product of inputs whose
   product is below 16N^2 comes out below 2N.

     one   = 1 * R^2 / R = R mod N      < N
     a                           < 4N        (at any level)
     a^2   = a * a                    < 2N        (16N^2)
     a^d   = a^(d-k) * a^k             < 2N        (d > 2: 4N^2)
     r     = r^2                      < 2N        (r < 2N: 4N^2), W times
     t     = a^digit                  < 4N        (one, or a table entry)
     r     = r * t                    < 2N        (8N^2)

   The entry state is r = one < N, so r < 2N holds at every round, and the
   result is at LAZY2.  With b_count = 0 nothing runs and one comes out:
   a^0 = 1.
   ---------------------------------------------------------------------

   Every thread of the grid runs to the end of the kernel: the shuffles,
   ballots and barriers of the products need whole groups.  No branch
   depends on data: the digit is the same in every lane of a group, and the
   others are on the round number. */

#ifndef _DMC_POW_CUH
#define _DMC_POW_CUH 1

#include "monty_ctx.cuh"

struct dmc_pow
{
  const uint32_t *e_bits;   /* the exponents, `e_words` words per instance */
  uint32_t e_words;         /* words per exponent */
  uint32_t b_count;         /* bits: the bit length of the longest exponent */
};

template<int L, bool SOLO, int W, class G>
GM_DEV void dmc_pow_body (const G &g, const dmc_frame &f, const dmc_pow &p)
{
  dmc_monty<L, SOLO, G> m;
  m.init (g, f);
  /* the powers a^1 ... a^(2^W - 1) */
  uint32_t one[L], r[L], t[L], tab[(1 << W) - 1][L];

  m.load (tab[0], f.a, m.inst);
  /* one: the Montgomery form of 1, R mod N */
  dmc_monty<L, SOLO, G>::zero (one);
  one[0] = m.g.lane == 0;
  m.load (t, f.b, f.bcast ? 0 : m.inst);
  m.mul (one, one, t);
#pragma unroll
  for (int k = 0; k < L; k++)
    r[k] = one[k];
  /* the table: a^2, a^3; from a^4, the powers above by one more product */
  if constexpr (W >= 2)
    {
      m.sqr (tab[1], tab[0]);
      m.mul (tab[2], tab[1], tab[0]);
    }
  if constexpr (W >= 3)
    {
      m.sqr (t, tab[1]);
#pragma unroll
      for (int k = 0; k < L; k++)
        tab[3][k] = t[k];
      m.mul (tab[4], tab[3], tab[0]);
      m.mul (tab[5], tab[3], tab[1]);
      m.mul (tab[6], tab[3], tab[2]);
    }
  if constexpr (W >= 4)
    {
      m.sqr (t, tab[3]);
#pragma unroll
      for (int k = 0; k < L; k++)
        tab[7][k] = t[k];
#pragma unroll
      for (int d = 1; d < 8; d++)
        m.mul (tab[7 + d], tab[7], tab[d - 1]);
    }

  const uint32_t *e = p.e_bits + (size_t) m.inst * p.e_words;
  const uint32_t rounds = (p.b_count + W - 1) / W;
  for (uint32_t j = 0; j < rounds; j++)
    {
      /* the highest of the W bits this round handles.  The windows tile the
         exponent from bit 0 up, so the first may lie partly above the top
         bit of the longest exponent: those bits are zero.  With 3 not
         dividing 32 it may even reach past the exponent's last word. */
      const uint32_t nth = (rounds - j) * W - 1;
      const uint32_t wi = nth >> 5, s = nth & 31;
      const uint32_t hi = wi < p.e_words ? e[wi] : 0;
      /* the W bits may reach into the word below */
      const uint32_t lo = wi > 0 ? e[wi - 1] : 0;
      const uint32_t digit = (((uint64_t) hi << 32 | lo) >> (33 + s - W))
                             & ((1u << W) - 1u);
      /* r = r^(2^W) */
#pragma unroll
      for (int i = 0; i < W; i++)
        m.sqr (r, r);
      /* t = a^digit: one for 0, else the table's */
#pragma unroll
      for (int k = 0; k < L; k++)
        t[k] = one[k];
#pragma unroll
      for (int d = 1; d < (1 << W); d++)
        {
          const uint32_t msk = 0 - (digit == d);
#pragma unroll
          for (int k = 0; k < L; k++)
            t[k] = (t[k] & ~msk) | (tab[d - 1][k] & msk);
        }
      m.mul (r, r, t);
    }
  m.store (f.r, m.inst, r);
}

#endif /* _DMC_POW_CUH */
