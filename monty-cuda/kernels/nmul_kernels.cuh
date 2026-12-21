/* nmul_kernels.cuh: the kernels of the transform family, on gpu_nmul.cuh.

Copyright 2026 dashu-monty-cuda contributors.

This file is part of dashu-monty-cuda, a free program; you can redistribute
it and/or modify it under the terms of the GNU General Public License as
published by the Free Software Foundation; either version 3 of the License,
or (at your option) any later version.  See COPYING.
*/

/* One instance is one block of D / 8 threads, D = 2^LG the transform length
   of gpu_nmul.cuh (LG = 10, 11, 12: 128, 256, 512 threads).  A number of the
   instance is D signed digits of b bits in the scratch of the batch, in the
   column layout of gpu_nmul.cuh: thread t owns the digits t + i D / 8.  The
   digit bits are a run-time argument of the variant, LG + 4 to (53 - LG) / 2.

   Two domains meet here.  The buffers of the crate hold x R mod N with
   R = 2^(32 W), W = Frame.limbs and 16 N <= R; the products of
   gpu_nmul.cuh are products mod N that divide by R' = B^D - 1, so a
   number of their domain is x R' mod N.  A number goes from the buffers
   into the digit domain by one product, with the hat of K2 = R'^2 / R
   mod N, and back by one with the hat of S = R mod N:

     (x R) K2 / R' = x R',            (x R') S / R' = x R,

   and out of and into Montgomery form by one each, with the hats of
   K = R' / R and of SR = R' R (mod N):

     (x R) K / R' = x,                x SR / R' = x R.

   The hats are the ring's, one set per modulus (struct dmc_nmul); the host
   makes them with the nmhat kernel when it builds the ring.

   ---------------------------------------------------------------------
   Bounds.  A product of gpu_nmul.cuh of numbers below 8 N in magnitude is
   in (-0.6 N, 2.6 N); it needs B^D >= 2^10 N, and the shapes keep
   B^D >= 2^14 N.  Everything that leaves the digit domain goes through
   nm_to_limbs, which takes a number in (-4 N, 12 N) down to [0, N + small),
   below 2 N.  So, for the values a, b of the buffers (below 4 N):

     into the digit domain    |a K2 / R'| < 2.6 N
     the product a b / R      |(a R / R') (b R / R') / R'| < 2.6 N
     back into the buffers    a b mod N, at LAZY2

   The limb operations (add, sub, double, negate, mul_small, reduce) work
   on the buffers directly, a run of limbs to a thread and the carries
   between the runs resolved over ballots; their bounds are those of the
   schoolbook kernels (monty_ctx.cuh).
   ---------------------------------------------------------------------

   Every thread of the grid runs to the end of the kernel: the barriers of
   the transforms and of the carry resolution need whole blocks.  No branch
   depends on data: the opcodes are kernel parameters, and the digit of the
   power is the same in every thread of a block. */

#ifndef _DMC_NMUL_KERNELS_CUH
#define _DMC_NMUL_KERNELS_CUH 1

#include "frame.h"
#include "gm/gpu_nmul.cuh"
#include "ladder.cuh"

/* The parameter block of the kernels.  The tables of the transforms are
   the same for every ring of the build's transform length; the rest is
   the ring's, per modulus: instance i takes i % moduli.  Pointers address
   device memory. */
struct dmc_nmul
{
  uint32_t p[2];            /* the primes */
  uint32_t pinv[2];         /* -1/p mod 2^32 */
  uint32_t sc[2];           /* 2^32 / D mod p */
  uint32_t sc_sh[2];        /* its Shoup constant */
  const uint2 *w[2];        /* w^k with its Shoup constant, k < D/2 */
  const uint2 *wi[2];       /* w^-k likewise */
  const uint2 *psi[2];      /* psi^i, i < D (the negacyclic weights) */
  const uint2 *ipsi[2];     /* psi^-i 2^32 / D */
  uint32_t g;               /* 1/p0 mod p1 */
  uint32_t g_sh;
  uint64_t p01;
  uint32_t b;               /* digit bits */
  uint32_t moduli;          /* moduli of the ring */
  const int32_t *dig;       /* per modulus: N, then R' mod N; D digits each */
  const uint32_t *hats;     /* per modulus: the hats of N', N, K2, S, K, SR
                               (DMC_NM_* below), 4 D words each */
  const int32_t *ntops;     /* per modulus: index of N's top nonzero digit */
  const double *nhis;       /* per modulus: N / B^(ntop - 3) */
  const uint32_t *n2;       /* per modulus: 2 N, Frame.limbs words */
  uint32_t *scratch;        /* `stride` words per instance */
  uint32_t stride;
};

/* the hats of a modulus, in order */
enum { DMC_NM_NP, DMC_NM_N, DMC_NM_K2, DMC_NM_S, DMC_NM_K, DMC_NM_SR, DMC_NM_HATS };

/* The work of the kernel that makes a ring's hats (nmhat): one block per
   item, the numbers at a + i sa (D digits each), their hats at h + i sh
   (4 D words each). */
struct dmc_nmjob
{
  const int32_t *a;         /* the numbers: D digits each */
  uint32_t *h;              /* their hats: 4 D words each */
  uint32_t count;           /* items */
  uint32_t sa, sh;          /* strides in words */
};

/* ---- the context of an instance ------------------------------------------ */

/* one of the hats of a modulus: 4 D words */
template<int LG>
NM_DEV const uint32_t *
dmc_nm_hat (const dmc_nmul &q, uint32_t mod, int which)
{
  return q.hats + ((size_t) mod * DMC_NM_HATS + which) * 4 * (1 << LG);
}

template<int LG>
NM_DEV void
dmc_nmul_tables (const dmc_nmul &q, nm_ctx &c)
{
#pragma unroll
  for (int j = 0; j < 2; j++)
    {
      c.pr[j].p = q.p[j];
      c.pr[j].pinv = q.pinv[j];
      c.pr[j].sc = q.sc[j];
      c.pr[j].sc_sh = q.sc_sh[j];
      c.pr[j].w = q.w[j];
      c.pr[j].wi = q.wi[j];
      c.pr[j].psi = q.psi[j];
      c.pr[j].ipsi = q.ipsi[j];
    }
  c.g = q.g;
  c.g_sh = q.g_sh;
  c.p01 = q.p01;
  c.lg = LG;
  c.b = q.b;
  c.D = 1 << LG;
}

/* the constants of the instance's modulus; MOD gets its index */
template<int LG>
NM_DEV void
dmc_nmul_modulus (const dmc_nmul &q, nm_ctx &c, uint32_t &mod)
{
  constexpr int D = 1 << LG;
  mod = blockIdx.x % q.moduli;
  c.Nph = dmc_nm_hat<LG> (q, mod, DMC_NM_NP);
  c.Nh = dmc_nm_hat<LG> (q, mod, DMC_NM_N);
  c.hone = NULL;
  c.hR2 = NULL;
  c.N = q.dig + (size_t) mod * 2 * D;
  c.one = c.N + D;
  c.ntop = q.ntops[mod];
  c.nhi = q.nhis[mod];
}

/* the scratch of this block's instance */
NM_DEV int32_t *
dmc_nm_scratch (const dmc_nmul &q)
{
  return (int32_t *) (q.scratch + (size_t) blockIdx.x * q.stride);
}

/* ---- carries between the runs of a block --------------------------------- */

#define DMC_NMUL_MAX_WARPS 16
#define DMC_NMUL_MAX_THREADS (32 * DMC_NMUL_MAX_WARPS)
/* words of shared memory for the carry resolution */
#define DMC_NMUL_SCAN (3 * DMC_NMUL_MAX_WARPS + 1)

/* Each thread owns a run of limbs.  GEN is its carry out (0 or 1), PROP
   whether a carry coming in would pass through the run.  Returns the carry
   into this thread's run; *TOP, if not NULL, the carry out of the block,
   which every thread sees alike.  Borrows go the same way (PROP: the run is
   all zeros).  Over the ballots G and P, bit l of word w being the thread
   32 w + l, the carries into the runs are the bits of ((G << 1) + P) ^ P,
   and the carry out of the block the bit above them.  SCAN has
   DMC_NMUL_SCAN words. */
NM_DEV uint32_t
dmc_nm_resolve (uint32_t *scan, uint32_t gen, uint32_t prop, uint32_t *top)
{
  const uint32_t lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const uint32_t nw = blockDim.x >> 5;
  const uint32_t G = __ballot_sync (0xffffffffu, gen != 0);
  const uint32_t P = __ballot_sync (0xffffffffu, prop != 0);
  if (lane == 0)
    {
      scan[warp] = G;
      scan[DMC_NMUL_MAX_WARPS + warp] = P;
    }
  __syncthreads ();
  if (threadIdx.x == 0)
    {
      uint32_t cy = 0;
      for (uint32_t w = 0; w < nw; w++)
        {
          const uint32_t gs = (scan[w] << 1) | (w > 0 ? scan[w - 1] >> 31 : 0);
          const uint64_t sum = (uint64_t) gs + scan[DMC_NMUL_MAX_WARPS + w] + cy;
          scan[2 * DMC_NMUL_MAX_WARPS + w] =
              (uint32_t) sum ^ scan[DMC_NMUL_MAX_WARPS + w];
          cy = (uint32_t) (sum >> 32);
        }
      /* the last thread's carry fell out of the shift: OR it back */
      scan[3 * DMC_NMUL_MAX_WARPS] = cy | (scan[nw - 1] >> 31);
    }
  __syncthreads ();
  const uint32_t cin = (scan[2 * DMC_NMUL_MAX_WARPS + warp] >> lane) & 1;
  if (top != NULL)
    *top = scan[3 * DMC_NMUL_MAX_WARPS];
  __syncthreads ();
  return cin;
}

/* the run of limbs this thread takes: RUN limbs from J0 */
NM_DEV void
dmc_nm_run (uint32_t limbs, uint32_t &run, uint32_t &j0)
{
  run = (limbs + blockDim.x - 1) / blockDim.x;
  j0 = threadIdx.x * run;
}

/* add the carry CIN to r[0..n); returns the carry out */
NM_DEV uint32_t
dmc_nm_run_inc (uint32_t *r, uint32_t n, uint32_t cin)
{
  for (uint32_t i = 0; i < n && cin; i++)
    {
      r[i] += 1;
      cin = r[i] == 0;
    }
  return cin;
}

/* subtract the borrow BIN from r[0..n); returns the borrow out */
NM_DEV uint32_t
dmc_nm_run_dec (uint32_t *r, uint32_t n, uint32_t bin)
{
  for (uint32_t i = 0; i < n && bin; i++)
    {
      bin = r[i] == 0;
      r[i] -= 1;
    }
  return bin;
}

NM_DEV uint32_t
dmc_nm_all_ones (const uint32_t *r, uint32_t n)
{
  uint32_t a = 0xffffffffu;
  for (uint32_t i = 0; i < n; i++)
    a &= r[i];
  return a == 0xffffffffu;
}

NM_DEV uint32_t
dmc_nm_all_zeros (const uint32_t *r, uint32_t n)
{
  uint32_t a = 0;
  for (uint32_t i = 0; i < n; i++)
    a |= r[i];
  return a == 0;
}

/* ---- the limb operations --------------------------------------------------
   The numbers are the buffers' (Frame.limbs limbs, instance i at
   i * limbs); the work array is the first D words of the shared memory,
   which holds a number and a run more: the shapes keep limbs + run + 1
   below D (limbs <= (D b - 10) / 32 with b at most 21, run at most 6).
   Each thread loads its run before the first barrier, so r may be a or
   b. */

/* r = a + b, the sum below 2^(32 limbs) */
NM_DEV void
dmc_nm_add (uint32_t *r, const uint32_t *a, const uint32_t *b, uint32_t limbs,
            uint32_t *scan)
{
  uint32_t run, j0;
  dmc_nm_run (limbs, run, j0);
  uint32_t *t = nm_sm;
  uint64_t cy = 0;
  for (uint32_t i = j0; i < j0 + run; i++)
    {
      cy += (uint64_t) (i < limbs ? a[i] : 0) + (i < limbs ? b[i] : 0);
      t[i] = (uint32_t) cy;
      cy >>= 32;
    }
  const uint32_t cin = dmc_nm_resolve (scan, (uint32_t) cy,
                                       dmc_nm_all_ones (t + j0, run), NULL);
  dmc_nm_run_inc (t + j0, run, cin);
  for (uint32_t i = j0; i < j0 + run && i < limbs; i++)
    r[i] = t[i];
  __syncthreads ();
}

/* r = a - b, plus 2 N when that is negative: r < 2 N for a, b < 2 N.  With
   NEG, a is 0: r = -b mod N, as 2 N - b (0 for b = 0). */
template<bool NEG>
NM_DEV void
dmc_nm_sub (uint32_t *r, const uint32_t *a, const uint32_t *b, const uint32_t *n2,
            uint32_t limbs, uint32_t *scan)
{
  uint32_t run, j0;
  dmc_nm_run (limbs, run, j0);
  uint32_t *t = nm_sm;
  uint32_t bw = 0;
  for (uint32_t i = j0; i < j0 + run; i++)
    {
      const uint64_t d = (uint64_t) (!NEG && i < limbs ? a[i] : 0)
                         - (i < limbs ? b[i] : 0) - bw;
      t[i] = (uint32_t) d;
      bw = (uint32_t) (d >> 63);
    }
  uint32_t neg;
  const uint32_t bin = dmc_nm_resolve (scan, bw, dmc_nm_all_zeros (t + j0, run), &neg);
  dmc_nm_run_dec (t + j0, run, bin);
  if (neg)       /* the same in every thread */
    {
      uint64_t cy = 0;
      for (uint32_t i = j0; i < j0 + run; i++)
        {
          cy += (uint64_t) t[i] + (i < limbs ? n2[i] : 0);
          t[i] = (uint32_t) cy;
          cy >>= 32;
        }
      const uint32_t cin = dmc_nm_resolve (scan, (uint32_t) cy,
                                           dmc_nm_all_ones (t + j0, run), NULL);
      dmc_nm_run_inc (t + j0, run, cin);
    }
  for (uint32_t i = j0; i < j0 + run && i < limbs; i++)
    r[i] = t[i];
  __syncthreads ();
}

/* r = 2 a, below 2^(32 limbs) */
NM_DEV void
dmc_nm_dbl (uint32_t *r, const uint32_t *a, uint32_t limbs)
{
  uint32_t run, j0;
  dmc_nm_run (limbs, run, j0);
  uint32_t *t = nm_sm;
  for (uint32_t i = j0; i < j0 + run; i++)
    t[i] = i < limbs ? a[i] : 0;
  __syncthreads ();
  for (uint32_t i = j0; i < j0 + run && i < limbs; i++)
    r[i] = (t[i] << 1) | (i ? t[i - 1] >> 31 : 0);
  __syncthreads ();
}

/* r = sel ? a : b */
NM_DEV void
dmc_nm_select (uint32_t *r, const uint32_t *a, const uint32_t *b, uint32_t sel,
               uint32_t limbs)
{
  uint32_t run, j0;
  dmc_nm_run (limbs, run, j0);
  for (uint32_t i = j0; i < j0 + run && i < limbs; i++)
    r[i] = sel ? a[i] : b[i];
}

/* r = a mod N for a < 4 N: three subtractions at most.  FLAGS, if not NULL,
   gets whether r is 0.  The second D words of the shared memory are the
   second work array. */
template<int LG>
NM_DEV void
dmc_nm_reduce (uint32_t *r, const uint32_t *a, const uint32_t *n, uint32_t limbs,
               uint32_t *scan, uint32_t *flags)
{
  uint32_t run, j0;
  dmc_nm_run (limbs, run, j0);
  uint32_t *t = nm_sm, *u = nm_sm + (1 << LG);
  for (uint32_t i = j0; i < j0 + run; i++)
    t[i] = i < limbs ? a[i] : 0;
  for (int k = 0; k < 3; k++)
    {
      /* u = t - N; t takes it when t was not below N */
      uint32_t bw = 0;
      for (uint32_t i = j0; i < j0 + run; i++)
        {
          const uint64_t d = (uint64_t) t[i] - (i < limbs ? n[i] : 0) - bw;
          u[i] = (uint32_t) d;
          bw = (uint32_t) (d >> 63);
        }
      uint32_t neg;
      const uint32_t bin = dmc_nm_resolve (scan, bw, dmc_nm_all_zeros (u + j0, run),
                                           &neg);
      dmc_nm_run_dec (u + j0, run, bin);
      if (!neg)
        for (uint32_t i = j0; i < j0 + run; i++)
          t[i] = u[i];
    }
  uint32_t nz = 0;
  for (uint32_t i = j0; i < j0 + run && i < limbs; i++)
    {
      r[i] = t[i];
      nz |= t[i];
    }
  if (flags != NULL)
    {
      const bool zero = !__syncthreads_or (nz != 0);
      if (threadIdx.x == 0)
        flags[blockIdx.x] = zero;
    }
  __syncthreads ();
}

/* r = a d / 2^32 mod N, as (a d + m N) / 2^32 with m = a_0 d (-1/N) mod
   2^32: lazy, r < a + N, so r < 3 N for a < 2 N.  The work array t holds
   the limbs of a d + m N and the two above them: the carry of a run is up
   to 2^33 and goes to the next run in two words. */
NM_DEV void
dmc_nm_mul_small (uint32_t *r, const uint32_t *a, uint32_t d, const uint32_t *n,
                  uint32_t np0, uint32_t limbs, uint32_t *scan)
{
  __shared__ uint64_t xchg[DMC_NMUL_MAX_THREADS];
  __shared__ uint32_t word;
  const uint32_t tid = threadIdx.x, T = blockDim.x;
  uint32_t run, j0;
  dmc_nm_run (limbs, run, j0);
  uint32_t *t = nm_sm;
  if (tid == 0)
    word = a[0] * d * np0;
  __syncthreads ();
  const uint32_t m = word;
  uint64_t cy = 0;
  for (uint32_t i = j0; i < j0 + run; i++)
    {
      const uint64_t x = (uint64_t) (i < limbs ? a[i] : 0) * d;
      const uint64_t y = (uint64_t) m * (i < limbs ? n[i] : 0);
      const uint64_t s = x + y;
      uint64_t hi = (s < x) ? (1ull << 32) : 0;
      const uint64_t s2 = s + cy;
      hi += (s2 < s) ? (1ull << 32) : 0;
      t[i] = (uint32_t) s2;
      cy = (s2 >> 32) + hi;
    }
  if (tid == T - 1)
    t[j0 + run] = 0;
  xchg[tid] = cy;
  __syncthreads ();
  /* the carry of the run below: its low word into this run's first limb,
     the rest into the second */
  const uint64_t in = tid > 0 ? xchg[tid - 1] : 0;
  uint64_t s = (uint64_t) t[j0] + (uint32_t) in;
  t[j0] = (uint32_t) s;
  s = (s >> 32) + t[j0 + 1] + (in >> 32);
  t[j0 + 1] = (uint32_t) s;
  const uint32_t gen = dmc_nm_run_inc (t + j0 + 2, run - 2, (uint32_t) (s >> 32));
  uint32_t top;
  const uint32_t cin = dmc_nm_resolve (scan, gen, dmc_nm_all_ones (t + j0, run), &top);
  dmc_nm_run_inc (t + j0, run, cin);
  /* the top run's carry out is the limb above the number */
  if (tid == T - 1)
    t[j0 + run] = (uint32_t) (xchg[T - 1] + top);
  __syncthreads ();
  /* r = t / 2^32 */
  for (uint32_t i = j0; i < j0 + run && i < limbs; i++)
    r[i] = t[i + 1];
  __syncthreads ();
}

/* ---- the digit operations ------------------------------------------------- */

/* r = a / 2 mod N: a even, or made even by a multiple of N (N odd).  The
   digits of a / 2 are (a_i >> 1) + (a_(i+1) & 1) B / 2, the shifts
   arithmetic, so the result is the integer a / 2 (after the N) whether the
   digits of a are canonical or not; its digits stay below 2.1 B. */
template<int LG>
NM_DEV void
dmc_nm_half (const nm_ctx &c, int32_t *r, const int32_t *a)
{
  constexpr int D = 1 << LG, TPG = D / 8;
  const uint32_t tid = threadIdx.x;
  const int b = c.b;
  const int32_t *N = c.N;         /* canonical digits, natural order */
  int32_t v[8], nx[8];
  int32_t *s = (int32_t *) nm_sm;
  nm_load<LG> (v, a);
#pragma unroll
  for (int t = 0; t < 8; t++)
    s[tid + t * TPG] = v[t];
  __syncthreads ();
  const bool odd = s[0] & 1;
  if (odd)
#pragma unroll
    for (int t = 0; t < 8; t++)
      v[t] += N[tid + t * TPG];
#pragma unroll
  for (int t = 0; t < 8; t++)
    {
      const uint32_t i = tid + t * TPG;
      /* the digit above, with the N that may have been added to it */
      nx[t] = i + 1 < D ? s[i + 1] + (odd ? N[i + 1] : 0) : 0;
      v[t] = (v[t] >> 1) + ((nx[t] & 1) << (b - 1));
    }
  __syncthreads ();
  nm_store<LG> (r, v);
}

/* r = sign * a mod (B^D - 1), canonical digits in [0, B): the number is
   normalised, and what carries out of the top goes back into the bottom
   until nothing does.  The digits of a are below 3 B in magnitude. */
template<int LG>
NM_DEV void
dmc_nm_canon (const nm_ctx &c, int32_t *r, const int32_t *a, int32_t sign)
{
  constexpr int TPG = (1 << LG) / 8;
  const uint32_t tid = threadIdx.x;
  int32_t v[8];
  int32_t *d = (int32_t *) nm_sm;
  nm_load<LG> (v, a);
#pragma unroll
  for (int t = 0; t < 8; t++)
    d[tid + t * TPG] = sign * v[t];
  __syncthreads ();
  int32_t top = nm_normalise<LG> (c);
  while (top != 0)      /* the same in every thread */
    {
      if (tid == 0)
        d[0] += top;
      __syncthreads ();
      top = nm_normalise<LG> (c);
    }
#pragma unroll
  for (int t = 0; t < 8; t++)
    v[t] = d[tid + t * TPG];
  __syncthreads ();
  nm_store<LG> (r, v);
}

/* ---- the ladders in the digit domain ---------------------------------------
   Bounds.  A number of the scratch is a digit vector that stands for x R'
   mod N plus a multiple of N.  Its products come out right whatever that
   multiple (a product is taken modulo R', and N is prime to R'), so two
   things matter: the digits that enter a convolution, and the size of what
   goes out at the end.  A product of two non-negative numbers below 24 N
   whose digits are below 4.4 B is below P = 2.6 N (R' is above 512 N, and
   the product is (a b + q N) / R' with q < R'); a sum of two such products
   is below 2P, a halving (a + N) / 2 below 1.8 N, and a difference taken
   with dmc_nm_sub, which adds 3 N to its minuend, below the minuend plus
   3 N.  So nothing that enters a product is above 2P + 3 N = 8.2 N, and the
   digits that enter one are below 4.4 B (a product's below 2.2 B, a sum of
   two, a halving's below 2.1 B, a difference's canonical): a convolution
   coefficient is below D (4.4 B)^2 <= 2^57.3 at LG 11 with b = 21 (2^58.6
   is the limit), and less elsewhere.

   The Weierstrass step is that of ladder_weier.cuh, the Montgomery step
   that of ladder_monty.cuh, each with 2 N replaced by P and each difference
   carrying its 3 N.  What every operation gives, for what the steps feed it:

       product                    < P
       sum of two                < 2P
       halving                   < 1.8 N
       difference                < minuend + 3 N

     Doubling, a, b < P:
       XX, ZZ, XZ, a ZZ, b ZZ, G = (b ZZ) ZZ, E = XZ (XX + a ZZ), A^2 / 4,
       XZ 2 b ZZ                        < P
       A  = XX - a ZZ + 3 N            < P + 3 N     (sub)
       A / 2                            < (P + 4 N) / 2 < 3.3 N  (half)
       X' = A^2 / 4 - XZ 2 b ZZ + 3 N  < P + 3 N     (sub)
       Z' = E + G                       < 2P          (sum)

     Addition, a, b, x(P) < P:
       p, q, X X1, Z Z1, W = (Z Z1)^2, a Z Z1, D^2, x(P) Z', 2 b W, U V  < P
       V  = X X1 + a Z Z1              < 2P
       D  = p - q + 3 N                 < P + 3 N
       Z' = D^2 / 2                      < 1.8 N
       U  = p + q                        < 2P
       X' = U V + 2 b W - x(P) Z' + 3 N < 2P + 3 N

   So after a step aX < P + 3 N, aZ < 2P, bX < 2P + 3 N, bZ < 1.8 N, and
   after any swap every number of the state is below 2P + 3 N: the claim
   holds for every step.  The entry state and the constants come in by
   products with K2, below P.

     The Montgomery step, with aX, aZ, bX, bZ < P (so every sum is below
     2P and every difference below P + 3 N):
       t1 = bZ + bX < 2P,  v = bZ - bX + 3 N,  w = aZ + aX < 2P,
       u  = aZ - aX + 3 N
       CB = t1 u, DA = v w, AA = w^2, BB = u^2          < P   (at most 4 P^2)
       K  = AA - BB + 3 N                                < P + 3 N
       aX' = AA BB                                        < P
       dK = K a24                                         < P   (a24 < P)
       aZ' = K (BB + dK)                                  < P   (BB + dK < 2P)
       bX' = (DA + CB)^2, bZ' = (DA - CB + 3 N)^2 x(P)    < P
     So every number of the state is below P again.

   The way out is a product with S, then nm_to_limbs (below 2 N: the results
   are at LAZY2; aX < P + 3 N and aZ < 2P are within its (−4 N, 12 N)) and,
   where the step says so, dmc_nm_reduce below N. */

/* r = a + b, r = 2 a: on this thread's digits only, no barrier (the column
   layout of gpu_nmul.cuh). */
template<int LG>
NM_DEV void
dmc_nm_add (int32_t *r, const int32_t *a, const int32_t *b)
{
  int32_t x[8], y[8];
  nm_load<LG> (x, a);
  nm_load<LG> (y, b);
#pragma unroll
  for (int t = 0; t < 8; t++)
    x[t] += y[t];
  nm_store<LG> (r, x);
}

template<int LG>
NM_DEV void
dmc_nm_dbl (int32_t *r, const int32_t *a)
{
  int32_t x[8];
  nm_load<LG> (x, a);
#pragma unroll
  for (int t = 0; t < 8; t++)
    x[t] += x[t];
  nm_store<LG> (r, x);
}

/* r = a - b + 3 N, its digits canonical: non-negative whenever b is below
   3 N (every difference of the steps subtracts a product, below P), and
   below the minuend plus 3 N.  The N is added to the digits before the
   difference is taken: a negative difference could not be put right
   afterwards, since what carries out of the top digit is B^D, which is no
   multiple of N.  The digits of a and b are anything below 5 B. */
template<int LG>
NM_DEV void
dmc_nm_sub (const nm_ctx &c, int32_t *r, const int32_t *a, const int32_t *b)
{
  constexpr int TPG = (1 << LG) / 8;
  const uint32_t tid = threadIdx.x;
  int32_t x[8], y[8];
  int32_t *d = (int32_t *) nm_sm;
  nm_load<LG> (x, a);
  nm_load<LG> (y, b);
#pragma unroll
  for (int t = 0; t < 8; t++)
    x[t] += 3 * c.N[tid + t * TPG] - y[t];
#pragma unroll
  for (int t = 0; t < 8; t++)
    d[tid + t * TPG] = x[t];
  __syncthreads ();
  nm_normalise<LG> (c);       /* nothing carries out: below 12 N */
#pragma unroll
  for (int t = 0; t < 8; t++)
    x[t] = d[tid + t * TPG];
  __syncthreads ();
  nm_store<LG> (r, x);
}

/* The state of an instance: its four numbers in the scratch of the
   instance, digit vectors in the Montgomery form of R' = B^D - 1 (the
   digits stand for value R' mod N), held by address so that the swaps of
   the loop move no digit. */
struct dmc_nlstate
{
  int32_t *ax, *az, *bx, *bz;
};

/* What the ladder loop needs in the digit domain, and the products of a
   step.  The scratch of the instance, D words each unless said otherwise:
   the state (4), the entry state (4), the constants (4: a, b, x(P) and
   2 b, or a24 and x(P)), eight temporaries, then the hats (4 D words
   each): of X, Z, X1, Z1, of W, of u, of work, of 2 b or a24, of x(P).
   WORDS is the total. */
template<int LG>
struct dmc_nm_lctx
{
  static const uint32_t WORDS = 56u << LG;
  typedef dmc_nlstate state;
  nm_ctx c;
  const uint32_t *hk2;       /* the hats of K2 and of S */
  const uint32_t *hs;
  const uint32_t *n;         /* the modulus, limbs */
  uint32_t *scan;            /* shared: the carry resolution of the reduction */
  uint32_t inst, limbs;
  int32_t *entry, *ca, *cb, *cx, *c2b, *t[8];
  uint32_t *hx, *hz, *hx1, *hz1, *hw, *hu, *htmp, *hb, *hxa;

  GM_DEV void init (const dmc_nmul &q, const dmc_frame &f, uint32_t *scan_)
  {
    constexpr int D = 1 << LG;
    uint32_t mod;
    dmc_nmul_tables<LG> (q, c);
    dmc_nmul_modulus<LG> (q, c, mod);
    hk2 = dmc_nm_hat<LG> (q, mod, DMC_NM_K2);
    hs = dmc_nm_hat<LG> (q, mod, DMC_NM_S);
    inst = blockIdx.x;
    limbs = f.limbs;
    n = f.n + (f.n_shared ? 0 : (size_t) inst * limbs);
    scan = scan_;
    uint32_t *s = q.scratch + (size_t) inst * q.stride;
    entry = (int32_t *) (s + 4 * D);
    ca = entry + 4 * D;
    cb = ca + D;
    cx = cb + D;
    c2b = cx + D;
#pragma unroll
    for (int k = 0; k < 8; k++)
      t[k] = c2b + (k + 1) * D;
    hx = s + 20 * D;
    hz = hx + 4 * D;
    hx1 = hz + 4 * D;
    hz1 = hx1 + 4 * D;
    hw = hz1 + 4 * D;
    hu = hw + 4 * D;
    htmp = hu + 4 * D;
    hb = htmp + 4 * D;
    hxa = hb + 4 * D;
  }

  /* A number of the buffers (x R mod N) into the digit domain, where it
     stands for x R': one product with the hat of K2. */
  GM_DEV void from_limbs (int32_t *r, const uint32_t *at) const
  {
    nm_from_limbs<LG> (c, r, at, limbs);
    nm_mul<LG> (c, r, r, hk2);
  }

  /* ---- what the loop needs (ladder.cuh) ---- */

  GM_DEV void enter (dmc_nlstate &s, const uint32_t *state, uint32_t i)
  {
    constexpr int D = 1 << LG;
    const size_t at = (size_t) i * 4 * limbs;
    s.ax = (int32_t *) (entry - 4 * D);
    s.az = s.ax + D;
    s.bx = s.az + D;
    s.bz = s.bx + D;
    from_limbs (s.ax, state + at);
    from_limbs (s.az, state + at + limbs);
    from_limbs (s.bx, state + at + 2 * limbs);
    from_limbs (s.bz, state + at + 3 * limbs);
    /* kept: an instance that has not started takes it back */
    nm_copy<LG> (entry, s.ax);
    nm_copy<LG> (entry + D, s.az);
    nm_copy<LG> (entry + 2 * D, s.bx);
    nm_copy<LG> (entry + 3 * D, s.bz);
  }

  GM_DEV void restore (dmc_nlstate &s, const uint32_t *, uint32_t)
  {
    constexpr int D = 1 << LG;
    nm_copy<LG> (s.ax, entry);
    nm_copy<LG> (s.az, entry + D);
    nm_copy<LG> (s.bx, entry + 2 * D);
    nm_copy<LG> (s.bz, entry + 3 * D);
  }

  GM_DEV static void zero (int32_t *x)
  {
    int32_t v[8];
#pragma unroll
    for (int t = 0; t < 8; t++)
      v[t] = 0;
    nm_store<LG> (x, v);
  }

  /* a and aZ out as limbs, below 2 N; below N when `red`: each one
     product with the hat of S, back from R' to R, then to limbs */
  GM_DEV void exit (uint32_t *rx, uint32_t *rz, uint32_t i, dmc_nlstate &s,
                    bool red)
  {
    const size_t base = (size_t) i * limbs;
    nm_mul<LG> (c, t[0], s.ax, hs);
    int32_t v[8];
    nm_load<LG> (v, t[0]);
    nm_to_limbs<LG> (c, rx + base, limbs, v);
    nm_mul<LG> (c, t[0], s.az, hs);
    nm_load<LG> (v, t[0]);
    nm_to_limbs<LG> (c, rz + base, limbs, v);
    if (red)
      {
        dmc_nm_reduce<LG> (rx + base, rx + base, n, limbs, scan, NULL);
        dmc_nm_reduce<LG> (rz + base, rz + base, n, limbs, scan, NULL);
      }
  }

  /* ---- the operations of a step ---- */

  GM_DEV void hat (uint32_t *h, const int32_t *a) const { nm_hat<LG> (c, h, a); }

  /* r = a b / R', b or both by their hats; r = a^2 / R'; r = a / 2 */
  GM_DEV void mul (int32_t *r, const int32_t *a, const uint32_t *hb) const
  {
    nm_mul<LG> (c, r, a, hb);
  }

  GM_DEV void mulh (int32_t *r, const int32_t *a, const int32_t *b) const
  {
    hat (htmp, b);
    nm_mul<LG> (c, r, a, htmp);
  }

  GM_DEV void mulhh (int32_t *r, const uint32_t *ha, const uint32_t *hb) const
  {
    nm_mulhh<LG> (c, r, ha, hb);
  }

  GM_DEV void sqr (int32_t *r, const int32_t *a) const
  {
    hat (htmp, a);
    nm_mulhh<LG> (c, r, htmp, htmp);
  }

  GM_DEV void half (int32_t *r, const int32_t *a) const { dmc_nm_half<LG> (c, r, a); }

  GM_DEV void add (int32_t *r, const int32_t *a, const int32_t *b) const
  {
    dmc_nm_add<LG> (r, a, b);
  }

  GM_DEV void dbl (int32_t *r, const int32_t *a) const { dmc_nm_dbl<LG> (r, a); }

  GM_DEV void copy (int32_t *r, const int32_t *a) const { nm_copy<LG> (r, a); }

  GM_DEV void sub (int32_t *r, const int32_t *a, const int32_t *b) const
  {
    dmc_nm_sub<LG> (c, r, a, b);
  }
};

/* The step of ladder_weier.cuh in the digit domain: b = a + b, then a = 2a
   (see the bounds above).  The constants are the context's (ca = a, cb = b,
   cx = x(P), c2b = 2 b). */
template<int LG>
GM_DEV void
dmc_nm_weier (dmc_nm_lctx<LG> &m, dmc_nlstate &s)
{
    int32_t *const t1 = m.t[0], *const t2 = m.t[1], *const t3 = m.t[2];
    int32_t *const t4 = m.t[3], *const t5 = m.t[4], *const t6 = m.t[5];
    int32_t *const t7 = m.t[6], *const t8 = m.t[7];

    /* the hats of the state */
    m.hat (m.hx, s.ax);
    m.hat (m.hz, s.az);
    m.hat (m.hx1, s.bx);
    m.hat (m.hz1, s.bz);

    /* ---- b = a + b ---- */
    m.mulhh (t1, m.hx, m.hz1);                /* p = X * Z1 */
    m.mulhh (t2, m.hx1, m.hz);                /* t2 = q = X1 * Z */
    m.mulhh (t3, m.hx, m.hx1);                /* t3 = X * X1 */
    m.mulhh (t4, m.hz, m.hz1);                /* t4 = Z * Z1 */
    m.hat (m.htmp, t4);
    m.mul (t6, m.ca, m.htmp);                 /* t6 = a * Z * Z1 */
    m.add (t3, t3, t6);                       /* t3 = V, < 2P */
    m.mulhh (t4, m.htmp, m.htmp);             /* t4 = W = (Z Z1)^2 */
    m.hat (m.hw, t4);
    m.sub (t5, t1, t2);                       /* t5 = D = p - q, < P + 3N */
    m.add (t1, t1, t2);                       /* t1 = U = p + q, < 2P */
    m.sqr (t7, t5);                           /* t7 = D^2 */
    m.half (t7, t7);                          /* t7 = Z' = D^2 / 2, < 1.8 N */
    m.mulh (t5, m.cx, t7);                    /* t5 = x(P) * Z' */
    m.mul (t6, m.c2b, m.hw);                  /* t6 = 2 b W */
    m.mulh (t1, t1, t3);                      /* t1 = U * V */
    m.add (t1, t1, t6);                       /* t1 = U V + 2 b W, < 2P */
    m.sub (s.bx, t1, t5);                     /* bX = X', < 2P + 3N */
    m.copy (s.bz, t7);                        /* bZ = Z' */

    /* ---- a = 2a ---- */
    m.mulhh (t1, m.hx, m.hx);                 /* t1 = XX */
    m.mulhh (t2, m.hz, m.hz);                 /* t2 = ZZ */
    m.mulhh (t3, m.hx, m.hz);                 /* t3 = XZ */
    m.hat (m.htmp, t2);
    m.mul (t4, m.ca, m.htmp);                 /* t4 = a ZZ */
    m.mul (t5, m.cb, m.htmp);                 /* t5 = b ZZ */
    m.copy (t8, t5);
    m.dbl (t8, t8);                           /* t8 = 2 b ZZ, < 2P */
    m.sub (s.ax, t1, t4);                     /* aX = A = XX - a ZZ, < P + 3N */
    m.add (t1, t1, t4);                       /* t1 = S = XX + a ZZ, < 2P */
    m.mul (t5, t5, m.htmp);                   /* t5 = G = (b ZZ) ZZ */
    m.mulh (t6, t3, t1);                      /* t6 = E = XZ * S */
    m.add (s.az, t6, t5);                     /* aZ = Z' of 2a = E + G, < 2P */
    m.half (s.ax, s.ax);                      /* aX = A / 2, < 3.3 N */
    m.sqr (s.ax, s.ax);                       /* aX = A^2 / 4 */
    m.mulh (t3, t3, t8);                      /* t3 = 2 b x z^3 */
    m.sub (s.ax, s.ax, t3);                   /* aX = X', < P + 3N */
}

/* What the ladder loop calls: the step above. */
template<int LG>
struct dmc_nm_weier_step
{
  static const uint32_t CONSTS = 3;
  static const bool REDUCE = true;

  GM_DEV void operator () (dmc_nm_lctx<LG> &m, dmc_nlstate &s, uint32_t mode,
                           uint32_t d, const uint32_t *consts) const
  {
    (void) mode;
    (void) d;
    (void) consts;
    dmc_nm_weier (m, s);
  }
};

/* One step of the Montgomery ladder: the step of ladder_monty.cuh in its
   general form (consts = a24, x(P)), which the Suyama form goes through
   as well.  The constants are the context's (ca = a24, cx = x(P)). */
template<int LG>
struct dmc_nm_monty_step
{
  static const uint32_t CONSTS = 2;
  static const bool REDUCE = false;

  GM_DEV void operator () (dmc_nm_lctx<LG> &m, dmc_nlstate &s, uint32_t mode,
                           uint32_t d, const uint32_t *consts) const
  {
    (void) mode;
    (void) d;
    (void) consts;
    int32_t *const t1 = m.t[0], *const t2 = m.t[1], *const t3 = m.t[2];

    m.add (t1, s.bz, s.bx);                   /* t1 = bZ + bX, < 2P */
    m.sub (s.bz, s.bz, s.bx);                 /* bZ = v, < 2P */
    m.add (s.bx, s.az, s.ax);                 /* bX = w, < 2P */
    m.sub (s.az, s.az, s.ax);                 /* aZ = u, < 2P */
    m.hat (m.hu, s.az);
    m.hat (m.hw, s.bx);
    m.mul (s.ax, t1, m.hu);                   /* aX = CB = t1 * u */
    m.mul (t1, s.bz, m.hw);                   /* t1 = DA = v * w */
    m.mulhh (s.bz, m.hw, m.hw);               /* bZ = AA = w^2 */
    m.mulhh (s.bx, m.hu, m.hu);               /* bX = BB = u^2 */
    m.sub (s.az, s.bz, s.bx);                 /* aZ = K = AA - BB, < P */
    m.mulh (t3, s.bz, s.bx);                  /* t3 = AA * BB: the new aX */
    m.mul (t2, s.az, m.hb);                   /* t2 = dK = K * a24 */
    m.add (s.bx, s.bx, t2);                   /* bX = BB + dK, < 2P */
    m.mulh (s.az, s.az, s.bx);                /* aZ = K (BB + dK) */
    m.add (s.bx, t1, s.ax);                   /* bX = DA + CB, < 2P */
    m.sub (t1, t1, s.ax);                     /* t1 = DA - CB, < 2P */
    m.copy (s.ax, t3);
    m.sqr (s.bx, s.bx);                       /* bX = (DA + CB)^2 */
    m.sqr (t1, t1);                           /* t1 = (DA - CB)^2 */
    m.mul (s.bz, t1, m.hxa);                  /* bZ = (DA - CB)^2 x(P) */
  }
};


/* The constants of the instance into the digit domain, then the loop. */
template<int LG>
NM_DEV void
dmc_nmul_wladder_body (const dmc_frame &f, const dmc_ladder &p, const dmc_nmul &q)
{
  __shared__ uint32_t scan[DMC_NMUL_SCAN];
  dmc_nm_lctx<LG> m;
  m.init (q, f, scan);
  const size_t at = (size_t) m.inst * 3 * m.limbs;
  m.from_limbs (m.ca, p.consts + at);
  m.from_limbs (m.cb, p.consts + at + m.limbs);
  m.from_limbs (m.cx, p.consts + at + 2 * m.limbs);
  m.dbl (m.c2b, m.cb);
  m.hat (m.hb, m.c2b);
  m.hat (m.hxa, m.cx);
  dmc_ladder_loop (m, f, p, dmc_nm_weier_step<LG> ());
}

template<int LG>
NM_DEV void
dmc_nmul_mladder_body (const dmc_frame &f, const dmc_ladder &p, const dmc_nmul &q)
{
  __shared__ uint32_t scan[DMC_NMUL_SCAN];
  dmc_nm_lctx<LG> m;
  m.init (q, f, scan);
  const size_t at = (size_t) m.inst * 2 * m.limbs;
  m.from_limbs (m.ca, p.consts + at);         /* a24 */
  m.from_limbs (m.cx, p.consts + at + m.limbs);   /* x(P) */
  m.hat (m.hb, m.ca);
  m.hat (m.hxa, m.cx);
  dmc_ladder_loop (m, f, p, dmc_nm_monty_step<LG> ());
}

/* ---- the kernels ----------------------------------------------------------
   Scratch, words per instance:  mul 8 D, the conversions 2 D, the power
   (4 2^W + 3) D with its table of hats (r, u, t, the hat hr, the 2^W - 1
   hats), 22 D with its table of digits (dmc_nm_pow_table). */

/* r = a b / R: into the digit domain, the product, and back */
template<int LG>
NM_DEV void
dmc_nmul_mul_body (const dmc_frame &f, const dmc_nmul &q)
{
  constexpr int D = 1 << LG;
  nm_ctx c;
  uint32_t mod;
  dmc_nmul_tables<LG> (q, c);
  dmc_nmul_modulus<LG> (q, c, mod);
  const uint32_t inst = blockIdx.x, limbs = f.limbs;
  const size_t base = (size_t) inst * limbs;
  uint32_t *s = q.scratch + (size_t) inst * q.stride;
  int32_t *da = (int32_t *) s, *db = (int32_t *) (s + D), *ab = (int32_t *) (s + 2 * D);
  int32_t *t = (int32_t *) (s + 3 * D);
  uint32_t *hb = s + 4 * D;
  const uint32_t *hk2 = dmc_nm_hat<LG> (q, mod, DMC_NM_K2);
  nm_from_limbs<LG> (c, da, f.a + base, limbs);
  nm_mul<LG> (c, ab, da, hk2);
  nm_from_limbs<LG> (c, db, f.b + (f.bcast ? 0 : base), limbs);
  nm_mul<LG> (c, db, db, hk2);
  nm_hat<LG> (c, hb, db);
  nm_mul<LG> (c, t, ab, hb);
  nm_mul<LG> (c, da, t, dmc_nm_hat<LG> (q, mod, DMC_NM_S));
  int32_t v[8];
  nm_load<LG> (v, da);
  nm_to_limbs<LG> (c, f.r + base, limbs, v);
}

template<int LG>
NM_DEV void
dmc_nmul_lin_body (const dmc_frame &f, const dmc_nmul &q)
{
  __shared__ uint32_t scan[DMC_NMUL_SCAN];
  const uint32_t inst = blockIdx.x, limbs = f.limbs;
  const size_t base = (size_t) inst * limbs;
  const uint32_t *n2 = q.n2 + (size_t) (inst % q.moduli) * limbs;
  const uint32_t *a = f.a + base, *b = f.b + (f.bcast ? 0 : base);
  uint32_t *r = f.r + base;
  switch (f.d)
    {
    case DMC_LIN_ADD:
      dmc_nm_add (r, a, b, limbs, scan);
      break;
    case DMC_LIN_SUB:
      dmc_nm_sub<false> (r, a, b, n2, limbs, scan);
      break;
    case DMC_LIN_DBL:
      dmc_nm_dbl (r, a, limbs);
      break;
    case DMC_LIN_NEG:
      dmc_nm_sub<true> (r, NULL, a, n2, limbs, scan);
      break;
    default:      /* DMC_LIN_SELECT */
      dmc_nm_select (r, a, b, f.flags[inst < f.count ? inst : 0], limbs);
      break;
    }
}

template<int LG>
NM_DEV void
dmc_nmul_mul_small_body (const dmc_frame &f, const dmc_nmul &q)
{
  __shared__ uint32_t scan[DMC_NMUL_SCAN];
  const uint32_t inst = blockIdx.x, limbs = f.limbs;
  const size_t base = (size_t) inst * limbs;
  dmc_nm_mul_small (f.r + base, f.a + base, f.d,
                    f.n + (f.n_shared ? 0 : base), f.np0[f.n_shared ? 0 : inst],
                    limbs, scan);
}

/* r = a / R (DMC_REDUCE_FROM_MONTY), or r = a mod N with the zero flag.
   Both below N. */
template<int LG>
NM_DEV void
dmc_nmul_reduce_body (const dmc_frame &f, const dmc_nmul &q)
{
  __shared__ uint32_t scan[DMC_NMUL_SCAN];
  const uint32_t inst = blockIdx.x, limbs = f.limbs;
  const size_t base = (size_t) inst * limbs;
  uint32_t *r = f.r + base;
  const uint32_t *n = f.n + (f.n_shared ? 0 : base);
  if (f.d != DMC_REDUCE_FROM_MONTY)
    {
      dmc_nm_reduce<LG> (r, f.a + base, n, limbs, scan, f.flags);
      return;
    }
  nm_ctx c;
  uint32_t mod;
  dmc_nmul_tables<LG> (q, c);
  dmc_nmul_modulus<LG> (q, c, mod);
  uint32_t *s = q.scratch + (size_t) inst * q.stride;
  int32_t *da = (int32_t *) s, *x = (int32_t *) (s + (1 << LG));
  nm_from_limbs<LG> (c, da, f.a + base, limbs);
  nm_mul<LG> (c, x, da, dmc_nm_hat<LG> (q, mod, DMC_NM_K));
  int32_t v[8];
  nm_load<LG> (v, x);
  nm_to_limbs<LG> (c, r, limbs, v);
  /* nm_to_limbs estimates its quotient and stops below 2 N; out of
     Montgomery form the value is below N */
  dmc_nm_reduce<LG> (r, r, n, limbs, scan, f.flags);
}

/* r = a R: into Montgomery form */
template<int LG>
NM_DEV void
dmc_nmul_tomonty_body (const dmc_frame &f, const dmc_nmul &q)
{
  nm_ctx c;
  uint32_t mod;
  dmc_nmul_tables<LG> (q, c);
  dmc_nmul_modulus<LG> (q, c, mod);
  const uint32_t inst = blockIdx.x, limbs = f.limbs;
  const size_t base = (size_t) inst * limbs;
  uint32_t *s = q.scratch + (size_t) inst * q.stride;
  int32_t *da = (int32_t *) s, *x = (int32_t *) (s + (1 << LG));
  nm_from_limbs<LG> (c, da, f.a + base, limbs);
  nm_mul<LG> (c, x, da, dmc_nm_hat<LG> (q, mod, DMC_NM_SR));
  int32_t v[8];
  nm_load<LG> (v, x);
  nm_to_limbs<LG> (c, f.r + base, limbs, v);
}


/* ---- the power ------------------------------------------------------------ */

/* Whether the power's table keeps the hats of its entries or their digits.
   Both are right; which is faster was measured on an L20 (PLAN.md, 13.9).
   The hats spare the forward transforms of the multiplies, but a multiply
   then reads 4 D words instead of D, and a block of 128 threads (LG 10)
   does not hide the latency of that: with the hats LG 10 is 10 to 14 %
   slower, LG 11 is 2 to 3 % faster and LG 12 5 % faster.  The host sizes
   the scratch by the same rule (shape::pow_table_hats). */
template<int LG>
struct dmc_nm_pow_table
{
  static const bool hats = LG >= 11;
};

/* The same rounds as kernels/pow.cuh, in the digit domain.  The table of
   the powers a^1 ... a^(2^W - 1) is a chain of products from a R / R'.
   Kept as hats (4 D words each; HATS), a round is W squarings, each the
   hat of r and a product of the two hats, and, when the digit is not 0,
   one product with the table's hat.  Kept as digits (D words each), that
   product takes the hat of the table's entry first.  The entry value is
   R' mod N (the Montgomery form of 1 there), the way out one product with
   the hat of S.

   Bounds: every number that enters a product is below 2.6 N in magnitude
   (the entry value below N), so every product is in (-0.6 N, 2.6 N), and
   the result comes out below 2 N: LAZY2.  With b_count = 0 nothing runs
   and R' mod N comes back as S mod N, the Montgomery form of 1.

   Scratch, D words: r, u and t (digits), hr (a hat), then the 2^W - 1
   entries of the table: hats, or digits. */
template<int LG, int W, bool HATS = dmc_nm_pow_table<LG>::hats>
NM_DEV void
dmc_nmul_pow_body (const dmc_frame &f, const dmc_nmul &q, const dmc_pow &p)
{
  constexpr int D = 1 << LG;
  nm_ctx c;
  uint32_t mod;
  dmc_nmul_tables<LG> (q, c);
  dmc_nmul_modulus<LG> (q, c, mod);
  const uint32_t inst = blockIdx.x, limbs = f.limbs;
  const size_t base = (size_t) inst * limbs;
  uint32_t *s = q.scratch + (size_t) inst * q.stride;
  int32_t *r = (int32_t *) s, *u = r + D, *t = u + D;
  uint32_t *hr = s + 3 * D;
  /* the table: r = a, then the powers a^2 ... a^(2^W - 1) */
  nm_from_limbs<LG> (c, t, f.a + base, limbs);
  nm_mul<LG> (c, r, t, dmc_nm_hat<LG> (q, mod, DMC_NM_K2));
  nm_hat<LG> (c, hr, r);
  if (HATS)
    {
      uint32_t *htab = hr + 4 * D;
      nm_hat<LG> (c, htab, r);
#pragma unroll
      for (int k = 1; k < (1 << W) - 1; k++)
        {
          nm_mulhh<LG> (c, t, htab + (k - 1) * 4 * D, hr);
          nm_hat<LG> (c, htab + k * 4 * D, t);
        }
    }
  else
    {
      int32_t *tab = (int32_t *) (hr + 4 * D);
      nm_copy<LG> (tab, r);
#pragma unroll
      for (int k = 1; k < (1 << W) - 1; k++)
        nm_mul<LG> (c, tab + k * D, tab + (k - 1) * D, hr);
    }
  /* one: R' mod N */
  nm_copy<LG> (r, c.one);
  const uint32_t *e = p.e_bits + (size_t) inst * p.e_words;
  const uint32_t rounds = (p.b_count + W - 1) / W;
  for (uint32_t j = 0; j < rounds; j++)
    {
      /* the W bits this round handles, as in kernels/pow.cuh */
      const uint32_t nth = (rounds - j) * W - 1;
      const uint32_t wi = nth >> 5, sh = nth & 31;
      const uint32_t hi = wi < p.e_words ? e[wi] : 0;
      const uint32_t lo = wi > 0 ? e[wi - 1] : 0;
      const uint32_t digit = (((uint64_t) hi << 32 | lo) >> (33 + sh - W))
                             & ((1u << W) - 1u);
#pragma unroll
      for (int i = 0; i < W; i++)
        {
          nm_hat<LG> (c, hr, r);
          nm_mulhh<LG> (c, r, hr, hr);
        }
      if (digit != 0)      /* the same in every thread */
        {
          uint32_t *s_ = q.scratch + (size_t) inst * q.stride;
          if (HATS)
            nm_mul<LG> (c, r, r, s_ + 7 * D + (digit - 1) * 4 * D);
          else
            {
              nm_hat<LG> (c, hr, (int32_t *) (s_ + 7 * D) + (digit - 1) * D);
              nm_mul<LG> (c, r, r, hr);
            }
        }
    }
  nm_mul<LG> (c, u, r, dmc_nm_hat<LG> (q, mod, DMC_NM_S));
  int32_t v[8];
  nm_load<LG> (v, u);
  nm_to_limbs<LG> (c, f.r + base, limbs, v);
}

/* ---- building a ring's constants ------------------------------------------ */

/* h = the hat of a.  The parameter block carries the tables only. */
template<int LG>
NM_DEV void
dmc_nmul_nmhat_body (const dmc_nmjob &j, const dmc_nmul &q)
{
  nm_ctx c;
  dmc_nmul_tables<LG> (q, c);
  const size_t i = blockIdx.x;
  nm_hat<LG> (c, j.h + i * j.sh, j.a + i * j.sa);
}

#endif /* _DMC_NMUL_KERNELS_CUH */
