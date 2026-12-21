/* monty_ctx.cuh: single-element operations on top of the vendored
   gpu_mont.cuh.

Copyright 2026 dashu-monty-cuda contributors.

This file is part of dashu-monty-cuda, a free program; you can redistribute
it and/or modify it under the terms of the GNU General Public License as
published by the Free Software Foundation; either version 3 of the License,
or (at your option) any later version.  See COPYING.
*/

/* gpu_mont.cuh multiplies, squares and adds without ever comparing with the
   modulus: its results come out below a small multiple of N ("lazy").  It
   has no way to bring a value back below N, to test it against zero, or to
   move it between memory and registers.  dmc_monty adds those, so that the
   reduction levels of the whole library are defined in one place.

   Reduction levels (R = 2^(32n), 16N <= R):

     level   value            comes from
     LAZY2   x < 2N           mul, sqr, sub; to_mont; values as uploaded
     LAZY3   x < 3N           mul_small
     WIDE4   x < 4N           add, dbl

   mul and sqr take all three levels: the product of two values below 4N is
   below 16N^2, the bound under which a Montgomery product comes out below 2N.
   add, sub, dbl and mul_small take LAZY2 only.  An add of two wider values
   could pass 4N, gm_sub owes a result below 2N only when both operands are
   below 2N (it adds 2N iff the difference is negative), and gm_mul_ui gives
   r < a + N.  reduce() brings anything below 4N back below N; use it first.

   Every value the group computes about is the same in all of its lanes
   after each operation, so the lanes of a group can branch on it together.
   No method of this class branches on data at all: the choices are made with
   masks.  The synchronising methods (reduce, is_zero with TPI > 32) must be
   called by every lane of the group, as must the gm_* products.

   Bounds that hold whatever the levels: a value below 4N may enter any
   product (the product of two such values is below 16N^2), be the
   minuend of a subtraction or be doubled; the sum of two values below 2N
   is below 4N.  The ladders keep to these. */

#ifndef _DMC_MONTY_CTX_CUH
#define _DMC_MONTY_CTX_CUH 1

#include "frame.h"
#include "gm/gpu_mont.cuh"

template<int L> struct dmc_lstate;

template<int L, bool SOLO, class G>
struct dmc_monty
{
  G g;
  uint32_t n[L], n2[L];
  uint32_t np0;
  uint32_t limbs;    /* limbs per number = g.tpi * L */
  uint32_t inst;     /* this group's instance */
  /* what a ladder holds its four numbers in (ladder.cuh) */
  typedef dmc_lstate<L> state;

  /* The modulus of the group's instance, and 2N. */
  GM_DEV void init (const G &gg, const dmc_frame &f)
  {
    g = gg;
    inst = (blockIdx.x * blockDim.x + threadIdx.x) / g.tpi;
    limbs = f.limbs;
    load (n, f.n, f.n_shared ? 0 : inst);
    np0 = f.np0[f.n_shared ? 0 : inst];
    gm_dbl<L, SOLO> (g, n2, n);
  }

  /* ---- memory ------------------------------------------------------- */

  /* Base of instance I in a per-instance array. */
  GM_DEV const uint32_t *address (const uint32_t *base, uint32_t i) const
  {
    return base + (size_t) i * limbs + g.lane * L;
  }

  /* The lane's slice of the number that starts at word `at` of `base`. */
  GM_DEV const uint32_t *slice (const uint32_t *base, size_t at) const
  {
    return base + at + g.lane * L;
  }

  GM_DEV void load (uint32_t (&r)[L], const uint32_t *base, uint32_t i) const
  {
    load_at (r, base, (size_t) i * limbs);
  }

  /* The number at word `at` of `base` (a per-instance array: `at` is a
     multiple of `limbs`).  Every lane reads its own slice of it. */
  GM_DEV void load_at (uint32_t (&r)[L], const uint32_t *base, size_t at) const
  {
    const uint32_t *p = slice (base, at);
#pragma unroll
    for (int k = 0; k < L; k++)
      r[k] = p[k];
  }

  GM_DEV void store (uint32_t *base, uint32_t i, const uint32_t (&r)[L]) const
  {
    uint32_t *p = base + (size_t) i * limbs + g.lane * L;
#pragma unroll
    for (int k = 0; k < L; k++)
      p[k] = r[k];
  }

  GM_DEV static void zero (uint32_t (&r)[L])
  {
#pragma unroll
    for (int k = 0; k < L; k++)
      r[k] = 0;
  }

  /* ---- what the ladder loop (ladder.cuh) needs of a context --------------
     A state S holds the four numbers ax, az, bx, bz of an instance, here
     in registers. */

  /* The entry state of instance I from the per-instance array. */
  template<class S>
  GM_DEV void enter (S &s, const uint32_t *state, uint32_t i) const
  {
    const size_t at = (size_t) i * 4 * limbs;
    load_at (s.ax, state, at);
    load_at (s.az, state, at + limbs);
    load_at (s.bx, state, at + 2 * limbs);
    load_at (s.bz, state, at + 3 * limbs);
  }

  /* An instance whose scalar is shorter takes its entry state back. */
  template<class S>
  GM_DEV void restore (S &s, const uint32_t *state, uint32_t i) const
  {
    enter (s, state, i);
  }

  /* The way out: a reduced below N when `red`, both stored. */
  template<class S>
  GM_DEV void exit (uint32_t *rx, uint32_t *rz, uint32_t i, S &s, bool red) const
  {
    if (red)
      {
        reduce<3> (s.ax, s.ax);
        reduce<3> (s.az, s.az);
      }
    store (rx, i, s.ax);
    store (rz, i, s.az);
  }

  /* ---- the operations of gpu_mont.cuh -------------------------------- */

  /* r = a * b / R mod N, below 2N for a, b < 4N.  r may alias a and b. */
  GM_DEV void mul (uint32_t (&r)[L], const uint32_t (&a)[L],
                   const uint32_t (&b)[L]) const
  {
    gm_mul<L, SOLO> (g, r, a, b, n, np0);
  }

  /* r = a^2 / R mod N, below 2N for a < 4N */
  GM_DEV void sqr (uint32_t (&r)[L], const uint32_t (&a)[L]) const
  {
    gm_sqr<L, SOLO> (g, r, a, n, np0);
  }

  /* r = a * d / 2^32 mod N, below a + N: a < 2N gives r < 3N */
  GM_DEV void mul_small (uint32_t (&r)[L], const uint32_t (&a)[L],
                         uint32_t d) const
  {
    gm_mul_ui<L, SOLO> (g, r, a, d, n, np0);
  }

  /* r = a + b < 4N for a, b < 2N */
  GM_DEV void add (uint32_t (&r)[L], const uint32_t (&a)[L],
                   const uint32_t (&b)[L]) const
  {
    gm_add<L, SOLO> (g, r, a, b);
  }

  /* r = a - b + 2N if a < b, else a - b: below 2N for a, b < 2N */
  GM_DEV void sub (uint32_t (&r)[L], const uint32_t (&a)[L],
                   const uint32_t (&b)[L]) const
  {
    gm_sub<L, SOLO> (g, r, a, b, n2);
  }

  /* r = 2a < 4N for a < 2N */
  GM_DEV void dbl (uint32_t (&r)[L], const uint32_t (&a)[L]) const
  {
    gm_dbl<L, SOLO> (g, r, a);
  }

  /* r = -a mod N, as 2N - a (0 for a = 0): below 2N for a < 2N */
  GM_DEV void neg (uint32_t (&r)[L], const uint32_t (&a)[L]) const
  {
    uint32_t z[L];
    zero (z);
    sub (r, z, a);
  }

  /* ---- new: reduction and comparison --------------------------------- */

  /* r = a mod N, for a < (K + 1) N: K conditional subtractions of N, made
     with masks.  Each lane subtracts its slice of N; the borrow of a lane
     that goes negative is passed to the lane above, and whether the whole
     difference is negative is resolved over the group, both by the ballot
     identity of gm_sub (gen: the slice went negative; prop: the slice is
     zero).  So `neg` is the same in every lane.  K = 3 covers every level. */
  template<int K>
  GM_DEV void reduce (uint32_t (&r)[L], const uint32_t (&a)[L]) const
  {
    uint32_t t[L], d[L];
#pragma unroll
    for (int k = 0; k < L; k++)
      t[k] = a[k];
#pragma unroll
    for (int i = 0; i < K; i++)
      {
        d[0] = sub_cc (t[0], n[0]);
#pragma unroll
        for (int k = 1; k < L; k++)
          d[k] = subc_cc (t[k], n[k]);
        uint32_t neg = subc (0, 0) & 1;
        if (!SOLO)
          {
            uint32_t any = d[0];
#pragma unroll
            for (int k = 1; k < L; k++)
              any |= d[k];
            uint32_t top;
            uint32_t bin = gm_resolve (g, neg, any == 0, &top);
            /* the borrow out of the lane below */
            if (L == 1)
              d[0] -= bin;
            else
              {
                d[0] = sub_cc (d[0], bin);
#pragma unroll
                for (int k = 1; k < L - 1; k++)
                  d[k] = subc_cc (d[k], 0);
                d[L-1] = subc (d[L-1], 0);
              }
            neg = top;
          }
        /* neg = 1 iff t < N: keep t, else take t - N */
        const uint32_t msk = 0 - (neg ^ 1u);
#pragma unroll
        for (int k = 0; k < L; k++)
          t[k] = (t[k] & ~msk) | (d[k] & msk);
      }
#pragma unroll
    for (int k = 0; k < L; k++)
      r[k] = t[k];
  }

  /* a mod N == 0, for a < 4N.  Synchronising. */
  GM_DEV bool is_zero (const uint32_t (&a)[L]) const
  {
    uint32_t t[L];
    reduce<3> (t, a);
    return is_zero_reduced (t);
  }

  /* Whether a, already below N, is zero: the same in every lane.  With
     TPI > 32 this synchronises the group (it goes through shared memory).
     The borrow out of the group is g | (p & b) over the lanes, which is an
     OR when gen and prop never hold together: here gen is "the slice is
     not zero" and prop "the slice is zero". */
  GM_DEV bool is_zero_reduced (const uint32_t (&a)[L]) const
  {
    uint32_t nz = a[0];
#pragma unroll
    for (int k = 1; k < L; k++)
      nz |= a[k];
    nz = nz != 0;
    if (SOLO)
      return nz == 0;
    uint32_t top;
    gm_resolve (g, nz, nz ^ 1u, &top);
    return top == 0;
  }

  /* r = bit ? a : b.  `bit` must be 0 or 1 and the same in every lane. */
  GM_DEV void select (uint32_t (&r)[L], const uint32_t (&a)[L],
                      const uint32_t (&b)[L], uint32_t bit) const
  {
    const uint32_t msk = 0 - (bit & 1u);
#pragma unroll
    for (int k = 0; k < L; k++)
      r[k] = (a[k] & msk) | (b[k] & ~msk);
  }
};

#endif /* _DMC_MONTY_CTX_CUH */
