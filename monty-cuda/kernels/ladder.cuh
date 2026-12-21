/* ladder.cuh: the loop of the ladder kernels, shared by the curve forms.

Copyright 2026 dashu-monty-cuda contributors.

This file is part of dashu-monty-cuda, a free program; you can redistribute
it and/or modify it under the terms of the GNU General Public License as
published by the Free Software Foundation; either version 3 of the License,
or (at your option) any later version.  See COPYING.
*/

/* A ladder multiplies a point P by an integer m, most significant bit
   first, and keeps two points that differ by P:

       a = [m'] P,   b = [m' + 1] P        (m' = the bits of m handled so far)

   One step handles one bit: a is doubled and a + b is formed, which are
   [2m'] P and [2m' + 1] P.  For a 1 bit the two points are exchanged first,
   so that they come out in order again.  What the curve is lives in the
   step: ladder_monty.cuh, ladder_weier.cuh.

   The entry state is (aX, aZ, bX, bZ), four numbers of `limbs` words per
   instance one after the other, at `state`; a is written to rx, rz at the
   end.  The caller provides the entry state a = P, b = 2P, which stands
   for m' = 1: the top bit of m needs no step.

   The loop is the same in whatever domain the step computes (dmc_ladder_loop
   below): its context brings the state into the domain (`enter`, and
   `restore` for an instance that takes its entry state back), zeroes a
   number, and writes the result out (`exit`).  The schoolbook kernels
   compute on the limbs themselves (dmc_monty in monty_ctx.cuh); the
   transform family on digit vectors (dmc_nm_lctx in nmul_kernels.cuh).

   The scalars are little-endian 32-bit words, `s_words` per instance (one
   for all with s_shared), and the number an instance multiplies by is their
   content: bit j of word i is bit 32 i + j of m.  The batch loops
   b_count times, for the longest m of the batch: the caller sets b_count to
   one less than the bit length of the longest.  A shorter m waits: until
   the step that handles the bit below its top, the instance runs the step
   like everyone else (the shuffles and barriers of the products need whole
   groups) and then takes its entry state back.  m = 0 gives [0] P, the
   point at infinity, as (0 : 0).

   Every thread of the grid runs to the end of the kernel.  The branches in
   the loop are on j, or on values that are the same in all lanes of a
   group (every lane reads the same scalar words), and none of them holds a
   synchronising operation: the step itself is outside them. */

#ifndef _DMC_LADDER_CUH
#define _DMC_LADDER_CUH 1

#include "monty_ctx.cuh"

/* Modes of the Montgomery ladder kernel (Frame.d). */
#define DMC_LADDER_SUYAMA  0   /* a24 = sigma / 2^32 and x(P) = 2 */
#define DMC_LADDER_MONTY   1   /* a24 and x(P) are given: consts = a24, x(P) */

struct dmc_ladder
{
  const uint32_t *s_bits;   /* the scalars, `s_words` words per instance */
  const uint32_t *d_list;   /* Suyama mode: one sigma per instance; else NULL */
  const uint32_t *consts;   /* the constants of the step, per instance */
  const uint32_t *state;    /* on entry, per instance: aX, aZ, bX, bZ */
  uint32_t *rx;             /* on exit, per instance: aX */
  uint32_t *rz;             /*             and aZ */
  uint32_t s_words;         /* words per scalar */
  uint32_t b_count;         /* steps: one less than the bit length of the longest scalar */
  uint32_t s_shared;        /* 1: one scalar for all instances */
};

template<int L>
struct dmc_lstate
{
  uint32_t ax[L], az[L], bx[L], bz[L];
};

template<int L>
GM_DEV void dmc_swap (uint32_t (&a)[L], uint32_t (&b)[L])
{
#pragma unroll
  for (int k = 0; k < L; k++)
    {
      const uint32_t t = a[k];
      a[k] = b[k];
      b[k] = t;
    }
}

/* the same for numbers that the state holds by address */
GM_DEV void dmc_swap (int32_t *&a, int32_t *&b)
{
  int32_t *t = a;
  a = b;
  b = t;
}

/* The loop.  M is the context of the domain: it has `inst` and `limbs`,
   a member type `state` with the four numbers ax, az, bx, bz (which
   dmc_swap exchanges), `enter (state &, state array, inst)` and
   `restore (...)`, a static `zero` for a number of the state, and
   `exit (rx, rz, inst, state &, red)`, which stores a, reduced below N
   when `red`.  STEP::CONSTS is how many numbers its step takes from
   `consts` (per instance); STEP::REDUCE says whether a is reduced below N
   before it is written.  STEP::operator () (m, s, mode, d, consts) does
   one step, with `mode` the Frame.d of the kernel and `d` the instance's
   word of d_list (0 without one). */
template<class M, class STEP>
GM_DEV void dmc_ladder_loop (M &m, const dmc_frame &f, const dmc_ladder &p,
                             const STEP &step)
{
  typedef typename M::state state;
  const uint32_t inst = m.inst;
  /* this instance's constants: the step loads its own slices of them */
  const uint32_t *consts = p.consts + (size_t) inst * STEP::CONSTS * m.limbs;
  const uint32_t *s_bits = p.s_bits + (p.s_shared ? 0 : (size_t) inst * p.s_words);
  const uint32_t d = p.d_list != NULL ? p.d_list[inst] : 0;

  state s;
  m.enter (s, p.state, inst);

  uint32_t hi = 0;        /* OR of the scalar words above the current one */
  uint32_t word = 0;      /* the current scalar word */
  uint32_t started = 0;   /* the top bit of m has been handled */
  uint32_t swapped = 0;   /* a and b are exchanged */
  /* The first step handles the bit below the top of the longest m: every
     word from that top bit's word up counts as "above". */
  for (uint32_t w = ((p.b_count - 1) >> 5) + 1; w < p.s_words; w++)
    hi |= s_bits[w];
  for (uint32_t j = 0; j < p.b_count; j++)
    {
      const uint32_t nth = p.b_count - 1 - j;      /* the bit this step handles */
      const uint32_t wi = nth >> 5;
      if (j == 0)
        word = s_bits[wi];
      else if (wi != (nth + 1) >> 5)               /* the next word down */
        {
          hi |= word;
          word = s_bits[wi];
        }
      /* bit nth, and above it the bits of the same word */
      const uint32_t rest = word >> (nth & 31);
      const uint32_t bit = rest & 1u;
      /* m has bits above the one this step handles: the state is its own */
      started |= (hi != 0) | ((rest & ~1u) != 0);
      if (bit != swapped)
        {
          swapped = bit;
          dmc_swap (s.ax, s.bx);
          dmc_swap (s.az, s.bz);
        }
      step (m, s, f.d, d, consts);
      if (!started)
        {
          swapped = 0;
          m.restore (s, p.state, inst);
        }
    }
  if (swapped)
    {
      dmc_swap (s.ax, s.bx);
      dmc_swap (s.az, s.bz);
    }

  /* m = 0: [0] P is the point at infinity.  After the loop `hi` and `word`
     hold the whole scalar (the loop ends on word 0); without a loop m is
     at most one bit. */
  const uint32_t nonzero = p.b_count > 0 ? (hi | word) : (s_bits[0] & 1u);
  if (nonzero == 0)
    {
      M::zero (s.ax);
      M::zero (s.az);
    }
  m.exit (p.rx, p.rz, inst, s, STEP::REDUCE);
}

/* The loop on the limbs of the buffers, with the context of the schoolbook
   kernels. */
template<int L, bool SOLO, class G, class STEP>
GM_DEV void dmc_ladder_body (const G &g, const dmc_frame &f, const dmc_ladder &p,
                             const STEP &step)
{
  dmc_monty<L, SOLO, G> m;
  m.init (g, f);
  dmc_ladder_loop (m, f, p, step);
}

#endif /* _DMC_LADDER_CUH */
