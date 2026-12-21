/* nmul_inst.cuh: the kernels of one transform variant (DMC_FAMILY 3).

Copyright 2026 dashu-monty-cuda contributors.

This file is part of dashu-monty-cuda, a free program; you can redistribute
it and/or modify it under the terms of the GNU General Public License as
published by the Free Software Foundation; either version 3 of the License,
or (at your option) any later version.  See COPYING.
*/

/* build.rs compiles inst.cu with DMC_L = LG, the log2 of the transform
   length (kernels/gpu_nmul.cuh).  The kernels are named dmc_<op>_n<LG> and
   take the frame and the parameter block of the transforms (struct
   dmc_nmul); the power takes its own block in between.  A block is
   2^LG / 8 threads, and every kernel is launched with the shared memory of
   the transforms, nm_smem_bytes (LG), as dynamic shared memory: the limb
   operations use it as their work array.  With DMC_LADDERS the two ladder
   kernels are here too: the loop of ladder.cuh on digit vectors. */

#include "nmul_kernels.cuh"
#include "pow.cuh"

#define DMC_NMUL_THREADS (1 << (DMC_L - 3))
#define DMC_NMUL_KERNEL(op) \
  extern "C" __global__ void __launch_bounds__ (DMC_NMUL_THREADS) \
  DMC_KNAME (op) (dmc_frame f, dmc_nmul q)
#define DMC_NMUL_JKERNEL(op) \
  extern "C" __global__ void __launch_bounds__ (DMC_NMUL_THREADS) \
  DMC_KNAME (op) (dmc_nmjob j, dmc_nmul q)

DMC_NMUL_KERNEL (mul) { dmc_nmul_mul_body<DMC_L> (f, q); }
DMC_NMUL_KERNEL (lin) { dmc_nmul_lin_body<DMC_L> (f, q); }
DMC_NMUL_KERNEL (mul_small) { dmc_nmul_mul_small_body<DMC_L> (f, q); }
DMC_NMUL_KERNEL (reduce) { dmc_nmul_reduce_body<DMC_L> (f, q); }
/* into Montgomery form: the schoolbook kernels do it with mul and R^2 */
DMC_NMUL_KERNEL (tomonty) { dmc_nmul_tomonty_body<DMC_L> (f, q); }

extern "C" __global__ void __launch_bounds__ (DMC_NMUL_THREADS)
DMC_KNAME (pow) (dmc_frame f, dmc_pow p, dmc_nmul q)
{
  dmc_nmul_pow_body<DMC_L, DMC_POW_W> (f, q, p);
}

/* the ladders: the loop of ladder.cuh in the digit domain */
#define DMC_NMUL_BKERNEL(op) \
  extern "C" __global__ void __launch_bounds__ (DMC_NMUL_THREADS) \
  DMC_KNAME (op) (dmc_frame f, dmc_ladder p, dmc_nmul q)

DMC_NMUL_BKERNEL (wladder) { dmc_nmul_wladder_body<DMC_L> (f, p, q); }
DMC_NMUL_BKERNEL (mladder) { dmc_nmul_mladder_body<DMC_L> (f, p, q); }

/* the kernel that makes a ring's hats */
DMC_NMUL_JKERNEL (nmhat) { dmc_nmul_nmhat_body<DMC_L> (j, q); }
