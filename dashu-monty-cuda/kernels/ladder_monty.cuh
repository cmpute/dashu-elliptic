/* ladder_monty.cuh: one step of the Montgomery ladder.

Copyright 2021 Seth Troishi, 2026 Greg Childers
Copyright 2026 dashu-monty-cuda contributors

This file is part of dashu-monty-cuda, a free program; you can redistribute
it and/or modify it under the terms of the GNU General Public License as
published by the Free Software Foundation; either version 3 of the License,
or (at your option) any later version.  See COPYING.
*/

/* The step and its bounds are GMP-ECM's: ladder_step in
   gpu_stage1_kernel.cuh and the header of gpu_stage1.cu (branch
   gpu-stage1-dynamic, commit 15188ce), ported onto dmc_monty without a
   change to the order of the operations.  The proof, as it stands there:

   ---------------------------------------------------------------------
   Bounds (R = 2^(32n), 16N <= R).  Montgomery products whose inputs
   multiply to less than 16N^2 come out below 2N.  One ladder step, with
   inputs aX, aZ, bX < 2N and bZ < 4N:

     t1 = bZ + bX           < 6N
     v  = bZ - bX (+2N)     < 4N     (sub adds 2N iff the difference < 0)
     w  = aZ + aX           < 4N
     u  = aZ - aX (+2N)     < 2N
     CB = t1 * u            12N^2 -> < 2N
     DA = v * w             16N^2 -> < 2N
     AA = w^2, BB = u^2             < 2N
     K  = AA - BB (+2N)     < 2N
     aX' = AA * BB                  < 2N
     dK = K * d / 2^32      < K + N < 3N
     aZ' = K * (BB + dK)    10N^2 -> < 2N
     bX' = (DA + CB)^2      16N^2 -> < 2N
     bZ' = 2 (DA - CB)^2            < 4N

   That is the unswapped order.  When the bit changes the two points swap,
   and the doubled bZ < 4N comes in as aZ: then w < 6N, AA < 3.25N and
   aZ' < 2.3N, above the 2N of the table.  Iterating the worst cases (a
   product of x and y is below x y / R + N) over any pattern of swaps, the
   inputs settle below aX < 1.2N, aZ < 1.6N, bX < 1.6N, bZ < 2.5N: every
   subtrahend stays below 2N, as gm_sub needs, and every sum below 4.5N,
   far from R.  Nothing else is needed for the results mod N to be right.
   ---------------------------------------------------------------------

   (d there is a24 = sigma / 2^32, the sigma itself going into gm_mul_ui.)

   DMC_LADDER_MONTY replaces two operations by looser ones, so the bounds
   hold for it as well:

     dK = K * a24 / R       < 2N     (a24 < 2N): where the table has < 3N
     bZ' = (DA - CB)^2 * x(P)       < 2N     (x(P) < 2N): where the table
                                   has < 4N

   The entry state is aX, bZ, aZ < N.  With b_count = 0 nothing runs and
   the entry state comes out. */

#ifndef _DMC_LADDER_MONTY_CUH
#define _DMC_LADDER_MONTY_CUH 1

#include "ladder.cuh"

template<int L, bool SOLO, class G>
struct dmc_monty_step
{
  static const uint32_t CONSTS = 2;    /* a24, x(P) */
  static const bool REDUCE = false;

  /* d: the Suyama sigma; consts: a24 and x(P) in Montgomery form (used
     in DMC_LADDER_MONTY only). */
  GM_DEV void operator () (const dmc_monty<L, SOLO, G> &m, dmc_lstate<L> &s,
                           uint32_t mode, uint32_t d, const uint32_t *consts) const
  {
    uint32_t t1[L], t2[L];

    m.add (t1, s.bz, s.bx);
    m.sub (s.bz, s.bz, s.bx);
    m.add (s.bx, s.az, s.ax);
    m.sub (s.az, s.az, s.ax);
    m.mul (s.ax, t1, s.az);                  /* aX = CB */
    m.mul (t1, s.bz, s.bx);                  /* t1 = DA */
    m.sqr (s.bz, s.bx);                      /* bZ = AA */
    m.sqr (s.bx, s.az);                      /* bX = BB */
    m.sub (s.az, s.bz, s.bx);                /* aZ = K */
    m.mul (s.bz, s.bz, s.bx);                /* bZ = AA * BB = new aX */
    if (mode == DMC_LADDER_SUYAMA)
      m.mul_small (t2, s.az, d);             /* t2 = dK */
    else
      {
        uint32_t a24[L];
        m.load_at (a24, consts, 0);
        m.mul (t2, s.az, a24);               /* t2 = dK */
      }
    m.add (s.bx, s.bx, t2);                  /* bX = BB + dK */
    m.mul (s.az, s.az, s.bx);                /* aZ = new aZ */
    m.add (s.bx, t1, s.ax);                  /* bX = DA + CB */
    m.sub (t1, t1, s.ax);                    /* t1 = DA - CB */
    m.sqr (s.bx, s.bx);                      /* bX = new bX */
    m.sqr (t1, t1);
    if (mode == DMC_LADDER_SUYAMA)
      m.dbl (t1, t1);                        /* t1 = new bZ: x(P) = 2 */
    else
      {
        /* x(P) (< 2N) is read here rather than held in registers through
           the whole ladder */
        uint32_t x0[L];
        m.load_at (x0, consts, m.limbs);
        m.mul (t1, t1, x0);                  /* t1 = new bZ < 2N */
      }

#pragma unroll
    for (int k = 0; k < L; k++)
      {
        s.ax[k] = s.bz[k];
        s.bz[k] = t1[k];
      }
  }
};

template<int L, bool SOLO, class G>
GM_DEV void dmc_mladder_body (const G &g, const dmc_frame &f, const dmc_ladder &p)
{
  dmc_ladder_body<L, SOLO, G> (g, f, p, dmc_monty_step<L, SOLO, G> ());
}

#endif /* _DMC_LADDER_MONTY_CUH */
