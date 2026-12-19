/* pow.cuh: a^e mod N for every instance, the whole bit loop in one kernel.

Copyright 2026 dashu-monty-cuda contributors.

This file is part of dashu-monty-cuda, a free program; you can redistribute
it and/or modify it under the terms of the GNU General Public License as
published by the Free Software Foundation; either version 3 of the License,
or (at your option) any later version.  See COPYING.
*/

/* Square and multiply from the top bit down, the same number of rounds for
   the whole batch: b_count, the bit length of the longest exponent.  An
   instance with a shorter exponent has zeros above its own top bit, and a
   zero bit squares a value that is still 1: it starts its exponent where
   its first 1 bit is.  The round does not branch on the bit (the products
   need whole groups in step): the factor is chosen between the base and 1
   by a select.

   The base is the instance's number at Frame.a, the result goes to Frame.r.
   Frame.b is R^2 mod N, one number for all instances when bcast is set and
   else the instance's: the kernel makes the Montgomery form of 1 from it
   first.  The exponents are little-endian 32-bit words, `e_words` per
   instance, bit j of word i being bit 32 i + j of e.

   ---------------------------------------------------------------------
   Bounds (R = 2^(32n), 16N <= R).  A Montgomery product of inputs whose
   product is below 16N^2 comes out below 2N.

     one = 1 * R^2 / R = R mod N         < N
     t   = r^2                           < 2N      (r < 2N: 4N^2)
     r   = bit ? a : one                 < 4N      (a at any level)
     r   = t * r                         < 2N      (8N^2)

   The entry state is r = one < N, so r < 2N holds at every round, and the
   result is at LAZY2.  With b_count = 0 nothing runs and one comes out:
   a^0 = 1.
   ---------------------------------------------------------------------

   Every thread of the grid runs to the end of the kernel: the shuffles,
   ballots and barriers of the products need whole groups.  The one branch
   in the loop is on the round number, the same in every lane. */

#ifndef _DMC_POW_CUH
#define _DMC_POW_CUH 1

#include "monty_ctx.cuh"

struct dmc_pow
{
  const uint32_t *e_bits;   /* the exponents, `e_words` words per instance */
  uint32_t e_words;         /* words per exponent */
  uint32_t b_count;         /* rounds: the bit length of the longest exponent */
};

template<int L, bool SOLO, class G>
GM_DEV void dmc_pow_body (const G &g, const dmc_frame &f, const dmc_pow &p)
{
  dmc_monty<L, SOLO, G> m;
  m.init (g, f);
  uint32_t a[L], one[L], r[L], t[L];

  m.load (a, f.a, m.inst);
  /* one: the Montgomery form of 1, R mod N */
  dmc_monty<L, SOLO, G>::zero (one);
  one[0] = m.g.lane == 0;
  m.load (t, f.b, f.bcast ? 0 : m.inst);
  m.mul (one, one, t);
#pragma unroll
  for (int k = 0; k < L; k++)
    r[k] = one[k];

  const uint32_t *e = p.e_bits + (size_t) m.inst * p.e_words;
  uint32_t word = 0;        /* the current exponent word */
  if (p.b_count > 0)
    word = e[(p.b_count - 1) >> 5];
  for (uint32_t j = 0; j < p.b_count; j++)
    {
      const uint32_t nth = p.b_count - 1 - j;      /* the bit this round handles */
      if (j > 0 && (nth & 31) == 31)               /* the next word down */
        word = e[nth >> 5];
      const uint32_t bit = (word >> (nth & 31)) & 1u;
      /* r = r^2 * (bit ? a : 1): the square into t, the factor into the
         r it no longer needs */
      m.sqr (t, r);
      m.select (r, a, one, bit);
      m.mul (r, t, r);
    }
  m.store (f.r, m.inst, r);
}

#endif /* _DMC_POW_CUH */
