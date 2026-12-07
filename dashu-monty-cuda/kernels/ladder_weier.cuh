/* ladder_weier.cuh: one step of the ladder on a short Weierstrass curve.

Copyright 2026 dashu-monty-cuda contributors.

This file is part of dashu-monty-cuda, a free program; you can redistribute
it and/or modify it under the terms of the GNU General Public License as
published by the Free Software Foundation; either version 3 of the License,
or (at your option) any later version.  See COPYING.
*/

/* This step is new code (GMP-ECM has none of it): the x-coordinate ladder
   on y^2 = x^3 + a x + b.  `consts` holds, per instance, a, b and x(P) in
   Montgomery form, x(P) being the affine x-coordinate of the point by which
   the two ladder points differ.

   Formulas, in affine x-coordinates (x1 of Q, x2 of R):

     x(2Q) = [(x1^2 - a)^2 - 8 b x1] / [4 (x1^3 + a x1 + b)]

     x(Q + R) + x(Q - R) = [2 (x1 + x2) (x1 x2 + a) + 4 b] / (x1 - x2)^2

   One step doubles a = (X : Z) and adds a to b = (X1 : Z1) with b - a = P.
   Putting x = X / Z and x1 = X1 / Z1 in makes both homogeneous of degree 4;
   the outputs below are those of the formulas, scaled by 1/4 and 1/2 (a
   point is defined by its coordinates up to a factor).  All products are
   Montgomery products, so every variable named is the form (value * R) of
   the expression written next to it.

     2a = (XX - a ZZ)^2 / 4 - 2 (b ZZ) ZZ XZ :  XZ (XX + a ZZ) + (b ZZ) ZZ
          XX = X^2, ZZ = Z^2, XZ = X * Z

     a + b = (U V + 2 b W - x(P) Z' : Z')
          p = X Z1,  q = X1 Z,  U = p + q,  D = p - q
          V = X X1 + a Z Z1,  W = (Z Z1)^2,  Z' = D^2 / 2

   A halving is one row product: gm_mul_ui (v, 2^31) = v / 2, below v + N.

   ---------------------------------------------------------------------
   Bounds (R = 2^(32n), 16N <= R).  A Montgomery product of inputs whose
   product is below 16N^2 comes out below 2N.  Claim: with every state
   value below 4N, every value of the step is below 4N again, and the
   operations get what they need:

     product    both operands below 4N        (product below 16N^2)
     sum        both operands below 2N        (sum below 4N)
     gm_sub     subtrahend below 2N           (result: the difference when
                                               it is >= 0, else that + 2N)
     dbl        operand below 2N              (below 4N)
     row        operand below 2N              (below 3N)

   Doubling, X, Z < 4N; a, b < 2N:

     XX, ZZ, XZ, a ZZ, b ZZ           < 2N      (products)
     A  = XX - a ZZ                   < 2N      (sub)
     A / 2                            < 3N      (row)
     A^2 / 4                          < 2N      (3N * 3N)
     S  = XX + a ZZ                   < 4N      (sum)
     E  = XZ * S                      < 2N      (2N * 4N)
     (b ZZ) ZZ                        < 2N
     Z' = E + (b ZZ) ZZ               < 4N      (sum)
     2 b ZZ                           < 4N      (dbl)
     XZ * 2 b ZZ                      < 2N      (2N * 4N)
     X' = A^2 / 4 - 2 b x z^3         < 2N      (sub)

   Addition, X, Z, X1, Z1 < 4N; a, b, x(P) < 2N:

     p, q, X X1, Z Z1                 < 2N      (products)
     D  = p - q                       < 2N      (sub)
     Z' = D^2 / 2                     < 3N      (row)
     x(P) Z'                          < 2N      (2N * 3N)
     U  = p + q                       < 4N      (sum)
     V  = X X1 + a (Z Z1)             < 4N      (sum)
     W  = (Z Z1)^2                    < 2N
     2 b                              < 4N      (dbl)
     2 b W                            < 2N      (2N * 4N)
     U V                              < 2N      (4N * 4N, strictly below 16N^2)
     X' = U V + 2 b W - x(P) Z'       < 4N      (sum, then sub of a value < 2N)

   The entry state is below N, so the claim holds for every step, whatever
   the swaps, and the sums stay far from R.  The skeleton reduces a below N
   before writing it.
   ---------------------------------------------------------------------

   Like every x-only ladder, the formulas are not complete.  The addition
   is wrong when x(a) = x(b), or when a or b is the point at infinity; the
   doubling when 2a is.  In a ladder from (P, 2P) that means [j] P = O for
   some j below 2 m' + 2: the order of P (or a factor of N) divides a small
   number.  A caller who may meet that has to check the result some other
   way, as ECPP does by verifying its certificates. */

#ifndef _DMC_LADDER_WEIER_CUH
#define _DMC_LADDER_WEIER_CUH 1

#include "ladder.cuh"

template<int L, bool SOLO, class G>
struct dmc_weier_step
{
  static const uint32_t CONSTS = 3;    /* a, b, x(P) */
  static const bool REDUCE = true;

  GM_DEV void operator () (const dmc_monty<L, SOLO, G> &m, dmc_lstate<L> &s,
                           uint32_t mode, uint32_t d, const uint32_t *consts) const
  {
    (void) mode;
    (void) d;
    const uint32_t n = m.limbs;
    const uint32_t half = 0x80000000u;     /* 2^31: v * 2^31 / 2^32 = v / 2 */
    uint32_t t1[L], t2[L], t3[L], cb[L];

    /* ---- b = a + b ---- */
    m.mul (t1, s.ax, s.bz);                  /* t1 = p = X * Z1 */
    m.mul (t2, s.bx, s.az);                  /* t2 = q = X1 * Z */
    m.mul (t3, s.ax, s.bx);                  /* t3 = X * X1 */
    m.mul (s.bx, s.az, s.bz);                /* bX = Z * Z1 */
    m.sqr (s.bz, s.bx);                      /* bZ = W = (Z Z1)^2 */
    m.load_at (cb, consts, 0);                  /* a */
    m.mul (s.bx, cb, s.bx);                  /* bX = a Z Z1 */
    m.add (t3, t3, s.bx);                    /* t3 = V, < 4N */
    m.sub (cb, t1, t2);                      /* cb = D = p - q */
    m.add (t1, t1, t2);                      /* t1 = U = p + q, < 4N */
    m.sqr (cb, cb);                          /* cb = D^2 */
    m.mul_small (t2, cb, half);              /* t2 = Z' = D^2 / 2, < 3N */
    m.load_at (cb, consts, 2 * n);          /* x(P) */
    m.mul (cb, cb, t2);                      /* cb = x(P) Z' */
    m.load_at (s.bx, consts, n);            /* b */
    m.dbl (s.bx, s.bx);                      /* bX = 2b, < 4N */
    m.mul (s.bz, s.bz, s.bx);                /* bZ = 2bW */
    m.mul (t1, t1, t3);                      /* t1 = U V */
    m.add (s.bx, t1, s.bz);                  /* bX = U V + 2bW, < 4N */
    m.sub (s.bx, s.bx, cb);                  /* bX = X', < 4N */

    /* ---- a = 2a ---- */
    m.sqr (t1, s.ax);                        /* t1 = XX */
    m.sqr (t3, s.az);                        /* t3 = ZZ */
    m.mul (cb, s.ax, s.az);                  /* cb = XZ */
    m.load_at (s.az, consts, 0);                /* a */
    m.mul (s.az, s.az, t3);                  /* aZ = a ZZ */
    m.sub (s.ax, t1, s.az);                  /* aX = A = XX - a ZZ, < 2N */
    m.add (t1, t1, s.az);                    /* t1 = S = XX + a ZZ, < 4N */
    m.load_at (s.az, consts, n);            /* b */
    m.mul (s.az, s.az, t3);                  /* aZ = b ZZ */
    m.mul (t3, s.az, t3);                    /* t3 = (b ZZ) ZZ */
    m.mul (s.bz, cb, t1);                    /* bZ = E = XZ * S */
    m.add (t3, t3, s.bz);                    /* t3 = Z' of 2a, < 4N */
    m.mul_small (s.ax, s.ax, half);          /* aX = A / 2, < 3N */
    m.sqr (s.ax, s.ax);                      /* aX = A^2 / 4 */
    m.dbl (s.az, s.az);                      /* aZ = 2 b ZZ, < 4N */
    m.mul (cb, cb, s.az);                    /* cb = 2 b x z^3 */
    m.sub (s.ax, s.ax, cb);                  /* aX = X', < 2N */

#pragma unroll
    for (int k = 0; k < L; k++)
      s.az[k] = t3[k];
#pragma unroll
    for (int k = 0; k < L; k++)
      s.bz[k] = t2[k];
  }
};

template<int L, bool SOLO, class G>
GM_DEV void dmc_wladder_body (const G &g, const dmc_frame &f, const dmc_ladder &p)
{
  dmc_ladder_body<L, SOLO, G> (g, f, p, dmc_weier_step<L, SOLO, G> ());
}

#endif /* _DMC_LADDER_WEIER_CUH */
