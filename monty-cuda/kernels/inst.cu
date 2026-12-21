/* inst.cu: the kernels of one (family, L) variant.

Copyright 2026 dashu-monty-cuda contributors.

This file is part of dashu-monty-cuda, a free program; you can redistribute
it and/or modify it under the terms of the GNU General Public License as
published by the Free Software Foundation; either version 3 of the License,
or (at your option) any later version.  See COPYING.
*/

/* build.rs compiles this file once per variant:

     nvcc -fatbin -gencode ... -DDMC_FAMILY=<0..3> -DDMC_L=<L> inst.cu

   DMC_FAMILY is 0 for solo (TPI = 1), 1 for warp (TPI = 2..32, a run-time
   argument) and 2 for wide (TPI = 64 or 128).  The kernels are extern "C"
   and named dmc_<op>_<letter><L> with the letter s, w or W: dmc_mul_s8,
   dmc_mul_w12, dmc_reduce_W16.  Every kernel takes the frame and the TPI,
   which the solo kernels ignore; the power and the ladders take their
   parameter block in between (struct dmc_pow, struct dmc_ladder).

   DMC_FAMILY is 3 for the transform family on kernels/gpu_nmul.cuh, where
   DMC_L is the log2 of the transform length and everything else is in
   kernels/nmul_inst.cuh: the letter is n, and the kernels take the
   parameter block of the transforms in place of the TPI.

   DMC_LADDERS = 0 leaves the two ladder kernels out: they hold some thirty
   products each and take most of the time of a build, so build.rs compiles
   them only up to DASHU_MONTY_CUDA_LADDER_MAX_L limbs per thread.

   DMC_POW_W is the window of the power kernel: the bits of the exponent a
   round handles (kernels/pow.cuh).  build.rs picks it for the L. */

#include "frame.h"
#include "elementwise.cuh"
#include "pow.cuh"

#ifndef DMC_LADDERS
#define DMC_LADDERS 1
#endif

#if DMC_LADDERS
#include "ladder_monty.cuh"
#include "ladder_weier.cuh"
#endif

#ifndef DMC_POW_W
#define DMC_POW_W 4
#endif

#define DMC_CAT_(a, b) a##b
#define DMC_CAT(a, b) DMC_CAT_(a, b)
#define DMC_KNAME(op) \
  DMC_CAT (dmc_, DMC_CAT (op, DMC_CAT (_, DMC_CAT (DMC_LETTER, DMC_L))))
#define DMC_KERNEL(op) \
  extern "C" __global__ void __launch_bounds__ (DMC_TPB) \
  DMC_KNAME (op) (dmc_frame f, uint32_t tpi)
/* A kernel that takes a parameter block `p` after the frame. */
#define DMC_BKERNEL(op, block) \
  extern "C" __global__ void __launch_bounds__ (DMC_TPB) \
  DMC_KNAME (op) (dmc_frame f, block p, uint32_t tpi)

#if DMC_FAMILY == 3

#  define DMC_LETTER n
#  include "nmul_inst.cuh"

#else

#if DMC_FAMILY == 0

#  define DMC_LETTER s
#  define DMC_SOLO true
#  define DMC_GROUP \
    gm_group g; \
    g.init (1); \
    (void) tpi

#elif DMC_FAMILY == 1

#  define DMC_LETTER w
#  define DMC_SOLO false
#  define DMC_GROUP \
    gm_group g; \
    g.init (tpi)

#else

#  define DMC_LETTER W
#  define DMC_SOLO false
#  define DMC_GROUP \
    __shared__ uint32_t smem[GM_WSHARED_WORDS (DMC_TPB, DMC_L)]; \
    gm_wgroup g; \
    g.init (tpi, smem, DMC_L)

#endif

#define DMC_BODY(op, fn) \
  DMC_KERNEL (op) \
  { \
    DMC_GROUP; \
    fn<DMC_L, DMC_SOLO> (g, f); \
  }

#define DMC_BBODY(op, fn, block) \
  DMC_BKERNEL (op, block) \
  { \
    DMC_GROUP; \
    fn<DMC_L, DMC_SOLO> (g, f, p); \
  }

DMC_BODY (mul, dmc_mul_body)
DMC_BODY (lin, dmc_lin_body)
DMC_BODY (mul_small, dmc_mul_small_body)
DMC_BODY (reduce, dmc_reduce_body)
/* The power kernel, a round of DMC_POW_W bits */
DMC_BKERNEL (pow, dmc_pow)
{
  DMC_GROUP;
  dmc_pow_body<DMC_L, DMC_SOLO, DMC_POW_W> (g, f, p);
}

#if DMC_LADDERS
DMC_BBODY (mladder, dmc_mladder_body, dmc_ladder)
DMC_BBODY (wladder, dmc_wladder_body, dmc_ladder)
#endif

#endif /* DMC_FAMILY != 3 */
