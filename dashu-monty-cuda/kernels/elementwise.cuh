/* elementwise.cuh: the batch kernels that apply one operation to every
   instance.

Copyright 2026 dashu-monty-cuda contributors.

This file is part of dashu-monty-cuda, a free program; you can redistribute
it and/or modify it under the terms of the GNU General Public License as
published by the Free Software Foundation; either version 3 of the License,
or (at your option) any later version.  See COPYING.
*/

/* Four kernels per (family, L), all taking the dmc_frame of frame.h:

     mul        r = a * b / R mod N            (below 2N)
     lin        add, sub, dbl, neg or select, by the opcode in d
     mul_small  r = a * d / 2^32 mod N         (below 3N)
     reduce     r = a mod N, optionally leaving Montgomery form first and
                optionally writing whether r is zero into flags

   Squaring is mul with a and b the same buffer; into and out of Montgomery
   form is mul with R^2, respectively 1, as the shared second operand.

   Every thread of the grid runs to the end of the kernel: the shuffles,
   ballots and barriers need whole groups.  The instances are padded by the
   host to a multiple of DMC_TPB / TPI.  No branch depends on data: `d` is a
   kernel parameter, the same for the whole grid. */

#ifndef _DMC_ELEMENTWISE_CUH
#define _DMC_ELEMENTWISE_CUH 1

#include "monty_ctx.cuh"

template<int L, bool SOLO, class G>
GM_DEV void dmc_mul_body (const G &g, const dmc_frame &f)
{
  dmc_monty<L, SOLO, G> m;
  m.init (g, f);
  uint32_t a[L], b[L], r[L];
  m.load (a, f.a, m.inst);
  m.load (b, f.b, f.bcast ? 0 : m.inst);
  m.mul (r, a, b);
  m.store (f.r, m.inst, r);
}

template<int L, bool SOLO, class G>
GM_DEV void dmc_lin_body (const G &g, const dmc_frame &f)
{
  dmc_monty<L, SOLO, G> m;
  m.init (g, f);
  uint32_t a[L], b[L], r[L];
  m.load (a, f.a, m.inst);
  switch (f.d)
    {
    case DMC_LIN_ADD:
      m.load (b, f.b, f.bcast ? 0 : m.inst);
      m.add (r, a, b);
      break;
    case DMC_LIN_SUB:
      m.load (b, f.b, f.bcast ? 0 : m.inst);
      m.sub (r, a, b);
      break;
    case DMC_LIN_DBL:
      m.dbl (r, a);
      break;
    case DMC_LIN_NEG:
      m.neg (r, a);
      break;
    default:      /* DMC_LIN_SELECT */
      m.load (b, f.b, m.inst);
      m.select (r, a, b, f.flags[m.inst < f.count ? m.inst : 0]);
      break;
    }
  m.store (f.r, m.inst, r);
}

template<int L, bool SOLO, class G>
GM_DEV void dmc_mul_small_body (const G &g, const dmc_frame &f)
{
  dmc_monty<L, SOLO, G> m;
  m.init (g, f);
  uint32_t a[L], r[L];
  m.load (a, f.a, m.inst);
  m.mul_small (r, a, f.d);
  m.store (f.r, m.inst, r);
}

template<int L, bool SOLO, class G>
GM_DEV void dmc_reduce_body (const G &g, const dmc_frame &f)
{
  dmc_monty<L, SOLO, G> m;
  m.init (g, f);
  uint32_t a[L], r[L];
  m.load (a, f.a, m.inst);
  if (f.d == DMC_REDUCE_FROM_MONTY)
    {
      /* the number 1: limb 0 in lane 0 */
      uint32_t one[L];
      dmc_monty<L, SOLO, G>::zero (one);
      one[0] = m.g.lane == 0;
      m.mul (a, one, a);
    }
  m.reduce<3> (r, a);
  m.store (f.r, m.inst, r);
  if (f.flags != NULL)
    {
      /* every lane takes part: the test is a ballot over the group */
      const bool z = m.is_zero_reduced (r);
      if (m.g.lane == 0)
        f.flags[m.inst] = z;
    }
}

#endif /* _DMC_ELEMENTWISE_CUH */
