/* frame.h: the parameter block shared by all dashu-monty-cuda kernels.

Copyright 2026 dashu-monty-cuda contributors.

This file is part of dashu-monty-cuda, a free program; you can redistribute
it and/or modify it under the terms of the GNU General Public License as
published by the Free Software Foundation; either version 3 of the License,
or (at your option) any later version.  See COPYING.
*/

#ifndef DMC_FRAME_H
#define DMC_FRAME_H

#include <stdint.h>

/* Block size of every kernel.  The host pads the instance count to a
   multiple of DMC_TPB / TPI, so that blocks are full. */
#define DMC_TPB 128

/* Opcodes of the `lin` kernel (Frame.d). */
#define DMC_LIN_ADD    0
#define DMC_LIN_SUB    1
#define DMC_LIN_DBL    2
#define DMC_LIN_NEG    3
#define DMC_LIN_SELECT 4

/* Modes of the `reduce` kernel (Frame.d). */
#define DMC_REDUCE_PLAIN        0   /* r = a mod N, for a < 4N */
#define DMC_REDUCE_FROM_MONTY   1   /* r = a / R mod N: leaves Montgomery form */

/* Parameter block, passed by value.  Pointers address 32-bit limbs in the
   layout of monty_ctx.cuh: instance i occupies limbs [i * limbs, (i + 1) *
   limbs), limb j of a number being at index i * limbs + j.

   The padding instances past `count` are computed like the real ones.  The
   host zero-fills their inputs and repeats the per-instance moduli, so their
   values stay within the bounds; only `flags` has no padding, and the kernel
   reads index 0 for them. */
struct dmc_frame
{
  const uint32_t *n;      /* modulus, `limbs` words; one number if n_shared */
  const uint32_t *np0;    /* -N^-1 mod 2^32; one word per instance, or one */
  uint32_t limbs;         /* limbs per number, = TPI * L */
  uint32_t count;         /* valid instances */
  const uint32_t *a;      /* first operand, per instance */
  const uint32_t *b;      /* second operand: NULL for unary ops, one number
                             shared by all instances if bcast */
  uint32_t *flags;       /* select: one 0/1 word per instance (read);
                             reduce: zero flags out, one word per instance
                             (written), or NULL */
  uint32_t *r;            /* result, per instance */
  uint32_t d;             /* mul_small: the scalar; lin: the opcode;
                             reduce: the mode */
  uint32_t n_shared;      /* 1: all instances share n and np0 */
  uint32_t bcast;         /* 1: b is a single number for all instances */
};

#endif /* DMC_FRAME_H */
