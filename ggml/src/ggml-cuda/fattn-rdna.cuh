// RDNA/ROCm flash-attention predicates: the native-KV staging policy and selectors, and
// the RDNA4 decode/verify band (WMMA) helpers.  Split out of fattn-common.cuh (an upstream
// hub) so an upstream re-base collides with the predicate call points, not their bodies.
//
// This file is the KERNEL-SHAPE half: only what an INSTANCE translation unit needs at compile
// time -- the staged-chunk width, the native-type codes the device loaders compare against, and
// the constexpr per-instantiation mapping.  The RUNTIME POLICY half (the staging policy and its
// per-type predicates, the tile K/V pair selection, the band gates) is declared in
// fattn-rdna-policy.cuh and defined in fattn-rdna-policy.cu, deliberately OUTSIDE this header's
// include cone: every one of the 171 flash-attention instance TUs includes this file, so a body
// living here would be recompiled by every policy edit (see wip/fa-tu-decoupling/).
#pragma once

#include "common.cuh"
#include "fattn-rdna-policy.cuh"
