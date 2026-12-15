//===- VPlanEVLTailFolding.cpp - EVL tail folding transforms --------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// This file implements the VPlan-to-VPlan transforms related to explicit
/// vector length (EVL) tail folding support.
///
//===----------------------------------------------------------------------===//

#include "LoopVectorizationPlanner.h"
#include "VPlan.h"
#include "VPlanCFG.h"
#include "VPlanHelpers.h"
#include "VPlanPatternMatch.h"
#include "VPlanTransforms.h"
#include "VPlanUtils.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/Analysis/ScalarEvolution.h"
#include "llvm/IR/Intrinsics.h"

using namespace llvm;
using namespace VPlanPatternMatch;

/// From the definition of llvm.experimental.get.vector.length,
/// VPInstruction::ExplicitVectorLength(%AVL) = %AVL when %AVL <= VF.
bool VPlanTransforms::simplifyKnownEVL(VPlan &Plan, ElementCount VF,
                                       PredicatedScalarEvolution &PSE) {
  for (VPBasicBlock *VPBB : VPBlockUtils::blocksOnly<VPBasicBlock>(
           vp_depth_first_deep(Plan.getEntry()))) {
    for (VPRecipeBase &R : *VPBB) {
      VPValue *AVL;
      if (!match(&R, m_EVL(m_VPValue(AVL))))
        continue;

      const SCEV *AVLSCEV = vputils::getSCEVExprForVPValue(AVL, PSE);
      if (isa<SCEVCouldNotCompute>(AVLSCEV))
        continue;
      ScalarEvolution &SE = *PSE.getSE();
      const SCEV *VFSCEV = SE.getElementCount(AVLSCEV->getType(), VF);
      if (!SE.isKnownPredicate(CmpInst::ICMP_ULE, AVLSCEV, VFSCEV))
        continue;

      VPValue *Trunc = VPBuilder(&R).createScalarZExtOrTrunc(
          AVL, Type::getInt32Ty(Plan.getContext()), R.getDebugLoc());
      if (Trunc != AVL) {
        auto *TruncR = cast<VPSingleDefRecipe>(Trunc);
        const DataLayout &DL = Plan.getDataLayout();
        if (VPValue *Folded =
                vputils::tryToFoldLiveIns(*TruncR, TruncR->operands(), DL))
          Trunc = Folded;
      }
      R.getVPSingleValue()->replaceAllUsesWith(Trunc);
      return true;
    }
  }
  return false;
}

static std::optional<Intrinsic::ID> getVPDivRemIntrinsic(Intrinsic::ID IntrID) {
  switch (IntrID) {
  case Intrinsic::masked_udiv:
    return Intrinsic::vp_udiv;
  case Intrinsic::masked_sdiv:
    return Intrinsic::vp_sdiv;
  case Intrinsic::masked_urem:
    return Intrinsic::vp_urem;
  case Intrinsic::masked_srem:
    return Intrinsic::vp_srem;
  default:
    return std::nullopt;
  }
}

/// Try to optimize a \p CurRecipe masked by \p HeaderMask to a corresponding
/// EVL-based recipe without the header mask. Returns nullptr if no EVL-based
/// recipe could be created.
/// \p HeaderMask  Header Mask.
/// \p CurRecipe   Recipe to be transform.
/// \p EVL         The explicit vector length parameter of vector-predication
/// intrinsics.
static VPRecipeBase *optimizeMaskToEVL(VPValue *HeaderMask,
                                       VPRecipeBase &CurRecipe, VPValue &EVL) {
  VPlan *Plan = CurRecipe.getParent()->getPlan();
  DebugLoc DL = CurRecipe.getDebugLoc();
  VPValue *Addr, *Mask, *EndPtr;

  /// Adjust any end pointers so that they point to the end of EVL lanes not VF.
  auto AdjustEndPtr = [&CurRecipe, &EVL](VPValue *EndPtr) {
    auto *EVLEndPtr = cast<VPVectorEndPointerRecipe>(EndPtr)->clone();
    EVLEndPtr->insertBefore(&CurRecipe);
    // Cast EVL (i32) to match the VF operand's type.
    VPValue *EVLAsVF = VPBuilder(EVLEndPtr).createScalarZExtOrTrunc(
        &EVL, EVLEndPtr->getOperand(1)->getScalarType(),
        DebugLoc::getUnknown());
    EVLEndPtr->setOperand(1, EVLAsVF);
    return EVLEndPtr;
  };

  auto GetVPReverse = [&CurRecipe, &EVL, Plan,
                       DL](VPValue *V) -> VPWidenIntrinsicRecipe * {
    if (!V)
      return nullptr;
    auto *Reverse = new VPWidenIntrinsicRecipe(
        Intrinsic::experimental_vp_reverse, {V, Plan->getTrue(), &EVL},
        V->getScalarType(), {}, {}, DL);
    Reverse->insertBefore(&CurRecipe);
    return Reverse;
  };

  if (match(&CurRecipe,
            m_MaskedLoad(m_VPValue(Addr), m_RemoveMask(HeaderMask, Mask))))
    return new VPWidenLoadEVLRecipe(cast<VPWidenLoadRecipe>(CurRecipe), Addr,
                                    EVL, Mask);

  // A fault-only-first load reads at most EVL lanes, so use the EVL instead of
  // masking with the first EVL lanes.
  if (auto *FFLoad = dyn_cast<VPWidenFirstFaultingLoadRecipe>(&CurRecipe))
    if (FFLoad->getMask() &&
        match(FFLoad->getMask(), m_RemoveMask(HeaderMask, Mask)))
      return new VPWidenFirstFaultingLoadRecipe(
          cast<LoadInst>(FFLoad->getIngredient()), FFLoad->getAddr(),
          FFLoad->getOracleOperands(), Mask, FFLoad->isConsecutive(), *FFLoad,
          DL, &EVL);

  if (match(&CurRecipe,
            m_MaskedLoad(m_VPValue(EndPtr),
                         m_Reverse(m_RemoveMask(HeaderMask, Mask)))) &&
      match(EndPtr, m_VecEndPtr(m_VPValue(), m_Specific(&Plan->getVF())))) {
    Mask = GetVPReverse(Mask);
    Addr = AdjustEndPtr(EndPtr);
    auto *LoadR = new VPWidenLoadEVLRecipe(cast<VPWidenLoadRecipe>(CurRecipe),
                                           Addr, EVL, Mask);
    LoadR->insertBefore(&CurRecipe);
    VPValue *Poison = Plan->getPoison(LoadR->getScalarType());
    return new VPWidenIntrinsicRecipe(Intrinsic::vector_splice_left,
                                      {Poison, LoadR, &EVL},
                                      LoadR->getScalarType(), {}, {}, DL);
  }

  if (match(&CurRecipe,
            m_Intrinsic<Intrinsic::experimental_vp_strided_load>(
                m_VPValue(), m_VPValue(), m_RemoveMask(HeaderMask, Mask),
                m_TruncOrSelf(m_Specific(&Plan->getVF()))))) {
    auto *NewLoad = cast<VPWidenMemIntrinsicRecipe>(&CurRecipe)->clone();
    NewLoad->setOperand(2, Mask ? Mask : Plan->getTrue());
    NewLoad->setOperand(3, &EVL);
    return NewLoad;
  }

  VPValue *StoredVal;
  if (match(&CurRecipe, m_MaskedStore(m_VPValue(Addr), m_VPValue(StoredVal),
                                      m_RemoveMask(HeaderMask, Mask))))
    return new VPWidenStoreEVLRecipe(cast<VPWidenStoreRecipe>(CurRecipe), Addr,
                                     StoredVal, EVL, Mask);

  if (match(&CurRecipe,
            m_MaskedStore(m_VPValue(EndPtr), m_VPValue(StoredVal),
                          m_Reverse(m_RemoveMask(HeaderMask, Mask)))) &&
      match(EndPtr, m_VecEndPtr(m_VPValue(), m_Specific(&Plan->getVF())))) {
    Mask = GetVPReverse(Mask);
    Addr = AdjustEndPtr(EndPtr);
    VPValue *Poison = Plan->getPoison(StoredVal->getScalarType());
    auto *SpliceR = new VPWidenIntrinsicRecipe(
        Intrinsic::vector_splice_right, {StoredVal, Poison, &EVL},
        StoredVal->getScalarType(), {}, {}, DL);
    SpliceR->insertBefore(&CurRecipe);
    return new VPWidenStoreEVLRecipe(cast<VPWidenStoreRecipe>(CurRecipe), Addr,
                                     SpliceR, EVL, Mask);
  }

  if (match(&CurRecipe, m_Intrinsic<Intrinsic::experimental_vp_strided_store>(
                            m_VPValue(), m_VPValue(), m_VPValue(),
                            m_RemoveMask(HeaderMask, Mask),
                            m_TruncOrSelf(m_Specific(&Plan->getVF()))))) {
    auto *NewStore = cast<VPWidenMemIntrinsicRecipe>(&CurRecipe)->clone();
    NewStore->setOperand(3, Mask ? Mask : Plan->getTrue());
    NewStore->setOperand(4, &EVL);
    return NewStore;
  }

  if (auto *Rdx = dyn_cast<VPReductionRecipe>(&CurRecipe))
    if (Rdx->isConditional() &&
        match(Rdx->getCondOp(), m_RemoveMask(HeaderMask, Mask)))
      return new VPReductionEVLRecipe(*Rdx, EVL, Mask);

  if (match(&CurRecipe, m_AnyOf(m_RemoveMask(HeaderMask, Mask))))
    return new VPReductionEVLRecipe(
        RecurKind::Or, {}, Plan->getFalse(), Mask ? Mask : Plan->getTrue(),
        nullptr, &EVL, getReductionStyle(true, false, 1), DL);

  if (auto *Interleave = dyn_cast<VPInterleaveRecipe>(&CurRecipe))
    if (Interleave->getMask() &&
        match(Interleave->getMask(), m_RemoveMask(HeaderMask, Mask)))
      return new VPInterleaveEVLRecipe(*Interleave, EVL, Mask);

  VPValue *LHS, *RHS;
  if (match(&CurRecipe, m_SelectLike(m_RemoveMask(HeaderMask, Mask),
                                     m_VPValue(LHS), m_VPValue(RHS))))
    return new VPWidenIntrinsicRecipe(
        Intrinsic::vp_merge, {Mask ? Mask : Plan->getTrue(), LHS, RHS, &EVL},
        LHS->getScalarType(), {}, {}, DL);

  if (match(&CurRecipe, m_LastActiveLane(m_Specific(HeaderMask)))) {
    Type *Ty = CurRecipe.getVPSingleValue()->getScalarType();
    VPValue *ZExt = VPBuilder(&CurRecipe).createScalarZExtOrTrunc(&EVL, Ty, DL);
    return new VPInstruction(
        Instruction::Sub, {ZExt, Plan->getConstantInt(Ty, 1)},
        VPIRFlags::getDefaultFlags(Instruction::Sub), {}, DL);
  }

  // lhs | (headermask && rhs) -> vp.merge rhs, true, lhs, evl
  if (match(&CurRecipe,
            m_c_BinaryOr(m_VPValue(LHS),
                         m_LogicalAnd(m_Specific(HeaderMask), m_VPValue(RHS)))))
    return new VPWidenIntrinsicRecipe(Intrinsic::vp_merge,
                                      {RHS, Plan->getTrue(), LHS, &EVL},
                                      LHS->getScalarType(), {}, {}, DL);

  if (auto *IntrR = dyn_cast<VPWidenIntrinsicRecipe>(&CurRecipe))
    if (auto VPID = getVPDivRemIntrinsic(IntrR->getVectorIntrinsicID()))
      if (match(IntrR->getOperand(2), m_RemoveMask(HeaderMask, Mask)))
        return new VPWidenIntrinsicRecipe(*VPID,
                                          {IntrR->getOperand(0),
                                           IntrR->getOperand(1),
                                           Mask ? Mask : Plan->getTrue(), &EVL},
                                          IntrR->getScalarType(), {}, {}, DL);

  return nullptr;
}

// Decompose the expression recipe and transform each contained recipe into
// an EVL recipe.
static bool
optimizeExpressionRecipeToEVL(VPValue *HeaderMask, VPRecipeBase &CurRecipe,
                              VPValue &EVL,
                              SmallVector<VPRecipeBase *> &OldRecipes) {

  auto *Expr = dyn_cast<VPExpressionRecipe>(&CurRecipe);
  if (!Expr)
    return false;

  // Decompose first and construct with EVL recipes later.
  SmallVector<VPSingleDefRecipe *> ExpressionRecipes(Expr->decompose());
  SmallSetVector<VPSingleDefRecipe *, 4> UniqueExpressionRecipes(
      from_range, ExpressionRecipes);

  // Convert recipes to EVL recipes.
  for (auto *R : UniqueExpressionRecipes)
    if (auto *EVLR = cast_if_present<VPSingleDefRecipe>(
            optimizeMaskToEVL(HeaderMask, *R, EVL))) {
      EVLR->insertBefore(R);
      R->replaceAllUsesWith(EVLR);
      OldRecipes.push_back(R);
      replace(ExpressionRecipes, R, EVLR);
    }

  auto *NewExpr =
      new VPExpressionRecipe(Expr->getExpressionType(), ExpressionRecipes);
  ExpressionRecipes.back()->replaceAllUsesWith(NewExpr);
  NewExpr->insertBefore(Expr);
  OldRecipes.push_back(Expr);
  return true;
}

/// Returns true if \p V is at most \p EVL: the number of lanes loaded by a
/// fault-only-first load using \p EVL or a value at most \p EVL as EVL,
/// possibly extended or truncated, or the minimum of values one of which is.
static bool isFirstFaultingCountAtMostEVL(VPValue *V, VPValue &EVL) {
  VPValue *Op;
  if (match(V, m_ZExtOrTruncOrSelf(m_VPValue(Op))))
    V = Op;
  if (auto *FFLoad = dyn_cast_if_present<VPWidenFirstFaultingLoadRecipe>(
          V->getDefiningRecipe()))
    return V == FFLoad->getCount() && FFLoad->getEVL() &&
           (FFLoad->getEVL() == &EVL ||
            isFirstFaultingCountAtMostEVL(FFLoad->getEVL(), EVL));
  VPValue *A, *B;
  return match(V, m_Select(m_SpecificICmp(CmpInst::ICMP_ULT, m_VPValue(A),
                                          m_VPValue(B)),
                           m_Deferred(A), m_Deferred(B))) &&
         (isFirstFaultingCountAtMostEVL(A, EVL) ||
          isFirstFaultingCountAtMostEVL(B, EVL));
}

/// Replace the minimum of \p EVL and the lanes loaded by fault-only-first
/// loads using \p EVL by the latter, which is at most \p EVL.
static void foldFirstFaultingStepToEVL(VPlan &Plan, VPValue &EVL) {
  for (VPUser *U : to_vector(EVL.users())) {
    auto *EVLAsIdx = dyn_cast<VPSingleDefRecipe>(U);
    if (!EVLAsIdx || !match(static_cast<VPValue *>(EVLAsIdx),
                            m_ZExtOrTruncOrSelf(m_Specific(&EVL))))
      continue;
    for (VPUser *CmpU : to_vector(EVLAsIdx->users())) {
      VPValue *Count;
      auto *Cmp = dyn_cast<VPSingleDefRecipe>(CmpU);
      if (!Cmp ||
          !match(static_cast<VPValue *>(Cmp),
                 m_SpecificICmp(CmpInst::ICMP_ULT, m_Specific(EVLAsIdx),
                                m_VPValue(Count))) ||
          !isFirstFaultingCountAtMostEVL(Count, EVL))
        continue;
      for (VPUser *SelU : to_vector(Cmp->users())) {
        auto *Sel = dyn_cast<VPSingleDefRecipe>(SelU);
        if (Sel && match(static_cast<VPValue *>(Sel),
                         m_Select(m_Specific(Cmp), m_Specific(EVLAsIdx),
                                  m_Specific(Count))))
          Sel->replaceAllUsesWith(Count);
      }
    }
  }
  VPlanTransforms::removeDeadRecipes(Plan);
}

/// Returns true if \p V is the number of lanes loaded by fault-only-first
/// loads: the count of a fault-only-first load, possibly extended or
/// truncated, or the minimum of such counts.
static bool isFirstFaultingCount(VPValue *V) {
  VPValue *Op;
  if (match(V, m_ZExtOrTruncOrSelf(m_VPValue(Op))))
    V = Op;
  if (auto *FFLoad = dyn_cast_if_present<VPWidenFirstFaultingLoadRecipe>(
          V->getDefiningRecipe()))
    return V == FFLoad->getCount();
  VPValue *A, *B;
  return match(V, m_Select(m_SpecificICmp(CmpInst::ICMP_ULT, m_VPValue(A),
                                          m_VPValue(B)),
                           m_Deferred(A), m_Deferred(B))) &&
         isFirstFaultingCount(A) && isFirstFaultingCount(B);
}

/// Replace the uses of \p HeaderMask, a mask whose active lanes are exactly the
/// first \p EVL lanes, with VP intrinsic based recipes using \p EVL. The
/// transforms here need to preserve the original semantics.
static void replaceHeaderMaskWithEVL(VPlan &Plan, VPValue *HeaderMask,
                                     VPValue *EVL) {
  assert((match(EVL, m_EVL(m_VPValue())) || isFirstFaultingCount(EVL)) &&
         "EVL must be the EVL of the loop or the lanes loaded by "
         "fault-only-first loads");
  SmallVector<VPRecipeBase *> OldRecipes;
  for (VPUser *U : vputils::collectUsersRecursively(HeaderMask)) {
    VPRecipeBase *R = cast<VPRecipeBase>(U);
    // Transform recipes contained by an expression recipe into EVL recipes.
    if (optimizeExpressionRecipeToEVL(HeaderMask, *R, *EVL, OldRecipes))
      continue;
    if (auto *NewR = optimizeMaskToEVL(HeaderMask, *R, *EVL)) {
      NewR->insertBefore(R);
      for (auto [Old, New] :
           zip_equal(R->definedValues(), NewR->definedValues()))
        Old->replaceAllUsesWith(New);
      OldRecipes.push_back(R);
    }
  }

  // Replace remaining (HeaderMask && Mask) with vp.merge (True, Mask,
  // False, EVL)
  for (VPUser *U : vputils::collectUsersRecursively(HeaderMask)) {
    VPValue *Mask;
    if (match(U, m_LogicalAnd(m_Specific(HeaderMask), m_VPValue(Mask)))) {
      auto *LogicalAnd = cast<VPInstruction>(U);
      auto *Merge = new VPWidenIntrinsicRecipe(
          Intrinsic::vp_merge, {Plan.getTrue(), Mask, Plan.getFalse(), EVL},
          Mask->getScalarType(), {}, {}, LogicalAnd->getDebugLoc());
      Merge->insertBefore(LogicalAnd);
      LogicalAnd->replaceAllUsesWith(Merge);
      OldRecipes.push_back(LogicalAnd);
    }
  }

  // Pull out left splices from any elementwise op.
  // binop(splice.left(poison, x, evl), live-in)
  // -> splice.left(poison, binop(x,live-in), evl)
  vputils::pullOutPermutations(
      Plan,
      [&EVL](VPValue *&X) {
        return m_Intrinsic<Intrinsic::vector_splice_left>(
            m_Poison(), m_VPValue(X), m_Specific(EVL));
      },
      [&Plan, &EVL](auto *X) {
        return new VPWidenIntrinsicRecipe(
            Intrinsic::vector_splice_left,
            {Plan.getPoison(X->getScalarType()), X, EVL}, X->getScalarType(),
            {}, {}, X->getDebugLoc());
      });

  // Fold the following splice patterns:
  //   splice.right(splice.left(poison, x, evl), poison, evl) -> x
  //   vector.reverse(splice.left(poison, x, evl))  -> vp.reverse(x, true, evl)
  //   splice.right(vector.reverse(x), poison, evl) -> vp.reverse(x, true, evl)
  for (VPUser *U : vputils::collectUsersRecursively(EVL)) {
    auto *R = cast<VPRecipeBase>(U);
    // Remove potentially dead left splices from the transform above.
    if (match(U, m_Intrinsic<Intrinsic::vector_splice_left>()) &&
        R->getVPSingleValue()->getNumUsers() == 0) {
      OldRecipes.push_back(R);
      continue;
    }

    VPValue *X;
    if (match(U, m_Intrinsic<Intrinsic::vector_splice_right>(
                     m_Intrinsic<Intrinsic::vector_splice_left>(
                         m_Poison(), m_VPValue(X), m_Specific(EVL)),
                     m_Poison(), m_Specific(EVL)))) {
      R->getVPSingleValue()->replaceAllUsesWith(X);
      OldRecipes.push_back(R);
      continue;
    }

    if (!match(U,
               m_CombineOr(
                   m_Reverse(m_Intrinsic<Intrinsic::vector_splice_left>(
                       m_Poison(), m_VPValue(X), m_Specific(EVL))),
                   m_Intrinsic<Intrinsic::vector_splice_right>(
                       m_Reverse(m_VPValue(X)), m_Poison(), m_Specific(EVL)))))
      continue;

    auto *VPReverse = new VPWidenIntrinsicRecipe(
        Intrinsic::experimental_vp_reverse, {X, Plan.getTrue(), EVL},
        X->getScalarType(), {}, {}, R->getDebugLoc());
    VPReverse->insertBefore(R);
    R->getVPSingleValue()->replaceAllUsesWith(VPReverse);
    OldRecipes.push_back(R);
  }

  for (VPRecipeBase *R : reverse(OldRecipes)) {
    SmallVector<VPValue *> PossiblyDead(R->operands());
    R->eraseFromParent();
    for (VPValue *Op : PossiblyDead)
      vputils::recursivelyDeleteDeadRecipes(Op);
  }
}

/// Optimize away any EVL-based header masks to VP intrinsic based recipes.
void VPlanTransforms::optimizeEVLMasks(VPlan &Plan) {
  // Find the EVL-based header mask if it exists: icmp ult step-vector, EVL
  VPValue *HeaderMask = nullptr, *EVL = nullptr;
  for (VPRecipeBase &R : *Plan.getVectorLoopRegion()->getEntryBasicBlock()) {
    if (match(&R, m_SpecificICmp(CmpInst::ICMP_ULT, m_StepVector(),
                                 m_VPValue(EVL))) &&
        match(EVL, m_EVL(m_VPValue()))) {
      HeaderMask = R.getVPSingleValue();
      break;
    }
  }
  if (!HeaderMask)
    return;

  replaceHeaderMaskWithEVL(Plan, HeaderMask, EVL);

  // Fault-only-first loads using the EVL load at most EVL lanes, so the loop
  // steps by the lanes they loaded instead of the minimum of them and the EVL.
  foldFirstFaultingStepToEVL(Plan, *EVL);
}

/// Fold the minimum of the counts of two fault-only-first loads A and B if A
/// uses the count of B as its EVL: then A never loads more lanes than B.
static void foldFirstFaultingCountMinimums(VPlan &Plan) {
  VPRegionBlock *LoopRegion = Plan.getVectorLoopRegion();
  for (VPBasicBlock *VPBB : VPBlockUtils::blocksOnly<VPBasicBlock>(
           vp_depth_first_deep(LoopRegion->getEntry()))) {
    for (VPRecipeBase &R : make_early_inc_range(*VPBB)) {
      VPValue *A, *B, *CountA, *CountB;
      if (!match(&R, m_Select(m_SpecificICmp(CmpInst::ICMP_ULT, m_VPValue(A),
                                             m_VPValue(B)),
                              m_Deferred(A), m_Deferred(B))) ||
          !match(A, m_ZExtOrTruncOrSelf(m_VPValue(CountA))) ||
          !match(B, m_ZExtOrTruncOrSelf(m_VPValue(CountB))))
        continue;
      auto *FFLoad = dyn_cast_if_present<VPWidenFirstFaultingLoadRecipe>(
          CountA->getDefiningRecipe());
      if (!FFLoad || CountA != FFLoad->getCount() ||
          FFLoad->getEVL() != CountB)
        continue;
      VPValue *Cmp = R.getOperand(0);
      R.getVPSingleValue()->replaceAllUsesWith(A);
      R.eraseFromParent();
      vputils::recursivelyDeleteDeadRecipes(Cmp);
    }
  }
}

/// Fold vp.merge(true, ALM(0, Count), false, EVL) to ALM(0, Count) if \p Count
/// is at most \p EVL: the lanes from EVL on are already inactive. It is left
/// over by replacing the mask of an earlier fault-only-first load in
/// (logical-and earlier-mask, later-mask).
static void foldFirstFaultingMaskMerges(VPlan &Plan) {
  VPRegionBlock *LoopRegion = Plan.getVectorLoopRegion();
  for (VPBasicBlock *VPBB : VPBlockUtils::blocksOnly<VPBasicBlock>(
           vp_depth_first_deep(LoopRegion->getEntry()))) {
    for (VPRecipeBase &R : make_early_inc_range(*VPBB)) {
      auto *Merge = dyn_cast<VPWidenIntrinsicRecipe>(&R);
      VPValue *Count;
      if (!Merge || Merge->getVectorIntrinsicID() != Intrinsic::vp_merge ||
          !match(Merge->getOperand(0), m_True()) ||
          !match(Merge->getOperand(1),
                 m_VPInstruction<VPInstruction::ActiveLaneMask>(
                     m_ZeroInt(), m_VPValue(Count))) ||
          !match(Merge->getOperand(2), m_False()) ||
          !isFirstFaultingCountAtMostEVL(Count, *Merge->getOperand(3)))
        continue;
      Merge->replaceAllUsesWith(Merge->getOperand(1));
      Merge->eraseFromParent();
    }
  }
}

void VPlanTransforms::optimizeFFMasksToEVL(VPlan &Plan) {
  VPRegionBlock *LoopRegion = Plan.getVectorLoopRegion();
  if (!LoopRegion)
    return;
  // Find the EVL-based header mask, if the tail is folded with EVL.
  VPValue *HeaderMask = nullptr, *HeaderEVL = nullptr;
  for (VPRecipeBase &R : *LoopRegion->getEntryBasicBlock()) {
    if (match(&R, m_SpecificICmp(CmpInst::ICMP_ULT, m_StepVector(),
                                 m_VPValue(HeaderEVL))) &&
        match(HeaderEVL, m_EVL(m_VPValue()))) {
      HeaderMask = R.getVPSingleValue();
      break;
    }
  }

  // Make fault-only-first loads masked by the header mask use its EVL first,
  // so they load at most EVL lanes, and the header mask is implied by their
  // masks.
  if (HeaderMask) {
    for (VPBasicBlock *VPBB : VPBlockUtils::blocksOnly<VPBasicBlock>(
             vp_depth_first_deep(LoopRegion->getEntry()))) {
      for (VPRecipeBase &R : make_early_inc_range(*VPBB)) {
        auto *FFLoad = dyn_cast<VPWidenFirstFaultingLoadRecipe>(&R);
        if (!FFLoad)
          continue;
        VPRecipeBase *NewR = optimizeMaskToEVL(HeaderMask, R, *HeaderEVL);
        if (!NewR)
          continue;
        VPValue *OldMask = FFLoad->getMask();
        NewR->insertBefore(&R);
        for (auto [Old, New] :
             zip_equal(R.definedValues(), NewR->definedValues()))
          Old->replaceAllUsesWith(New);
        R.eraseFromParent();
        // Keep the header mask: optimizeEVLMasks still looks for it.
        if (OldMask != HeaderMask)
          vputils::recursivelyDeleteDeadRecipes(OldMask);
      }
    }
  }
  Type *I32Ty = IntegerType::get(Plan.getContext(), 32);

  // The masks of fault-only-first loads, ALM(0, count), are active on exactly
  // the first count lanes, like an EVL-based header mask. Replace them one at
  // a time, in program order, so a fault-only-first load masked by an earlier
  // one uses its count as EVL.
  SmallPtrSet<VPRecipeBase *, 8> Done;
  while (true) {
    foldFirstFaultingCountMinimums(Plan);
    foldFirstFaultingMaskMerges(Plan);
    VPInstruction *MaskR = nullptr;
    VPValue *Count = nullptr;
    for (VPBasicBlock *VPBB : VPBlockUtils::blocksOnly<VPBasicBlock>(
             vp_depth_first_deep(LoopRegion->getEntry()))) {
      for (VPRecipeBase &R : *VPBB) {
        if (Done.contains(&R) ||
            !match(&R, m_VPInstruction<VPInstruction::ActiveLaneMask>(
                           m_ZeroInt(), m_VPValue(Count))) ||
            !isFirstFaultingCount(Count) ||
            R.getVPSingleValue()->getNumUsers() == 0)
          continue;
        MaskR = cast<VPInstruction>(&R);
        break;
      }
      if (MaskR)
        break;
    }
    if (!MaskR)
      break;
    Done.insert(MaskR);

    VPValue *EVL;
    if (!match(Count, m_ZExtOrTruncOrSelf(m_VPValue(EVL))) ||
        EVL->getScalarType() != I32Ty)
      EVL = VPBuilder(MaskR).createScalarZExtOrTrunc(Count, I32Ty,
                                                     MaskR->getDebugLoc());

    // VPlanPredicator combines the mask with the in-mask of the block of the
    // fault-only-first load: (logical-and in-mask, ff.mask). Put it first, so
    // the mask can be removed from its users. If the fault-only-first loads
    // load at most EVL lanes, the EVL-based header mask is implied by it.
    bool ImpliesHeaderMask =
        HeaderMask && isFirstFaultingCountAtMostEVL(Count, *HeaderEVL);
    for (VPUser *U : to_vector(MaskR->users())) {
      VPValue *InMask, *Rest;
      auto *LogicalAnd = dyn_cast<VPSingleDefRecipe>(U);
      if (!LogicalAnd ||
          !match(static_cast<VPValue *>(LogicalAnd),
                 m_LogicalAnd(m_VPValue(InMask), m_Specific(MaskR))) ||
          InMask == MaskR)
        continue;
      VPBuilder Builder(LogicalAnd);
      VPValue *New;
      if (ImpliesHeaderMask && match(InMask, m_RemoveMask(HeaderMask, Rest)))
        New = Rest ? Builder.createLogicalAnd(MaskR, Rest,
                                              LogicalAnd->getDebugLoc())
                   : MaskR;
      else
        New =
            Builder.createLogicalAnd(MaskR, InMask, LogicalAnd->getDebugLoc());
      LogicalAnd->replaceAllUsesWith(New);
      LogicalAnd->eraseFromParent();
    }
    // (logical-and header-mask, (logical-and ff.mask, X)) is (logical-and
    // ff.mask, X).
    if (ImpliesHeaderMask)
      for (VPUser *U : to_vector(MaskR->users())) {
        auto *Inner = dyn_cast<VPSingleDefRecipe>(U);
        if (!Inner)
          continue;
        for (VPUser *UU : to_vector(Inner->users())) {
          auto *Outer = dyn_cast<VPSingleDefRecipe>(UU);
          if (Outer &&
              match(static_cast<VPValue *>(Outer),
                    m_LogicalAnd(m_Specific(HeaderMask), m_Specific(Inner))))
            Outer->replaceAllUsesWith(Inner);
        }
      }

    replaceHeaderMaskWithEVL(Plan, MaskR, EVL);
  }
}

/// After replacing the canonical IV with a EVL-based IV, fixup recipes that use
/// VF to use the EVL instead to avoid incorrect updates on the penultimate
/// iteration.
static void fixupVFUsersForEVL(VPlan &Plan, VPValue &EVL) {
  VPRegionBlock *LoopRegion = Plan.getVectorLoopRegion();
  VPBasicBlock *Header = LoopRegion->getEntryBasicBlock();

  // Create a scalar phi to track the previous EVL if fixed-order recurrence is
  // contained.
  bool ContainsFORs =
      any_of(Header->phis(), IsaPred<VPFirstOrderRecurrencePHIRecipe>);
  if (ContainsFORs) {
    // TODO: Use VPInstruction::ExplicitVectorLength to get maximum EVL.
    VPValue *MaxEVL = &Plan.getVF();
    // Emit VPScalarCastRecipe in preheader if VF is not a 32 bits integer.
    VPBuilder Builder(LoopRegion->getPreheaderVPBB());
    MaxEVL = Builder.createScalarZExtOrTrunc(
        MaxEVL, Type::getInt32Ty(Plan.getContext()), DebugLoc::getUnknown());

    Builder.setInsertPoint(Header->getFirstNonPhi());
    VPValue *PrevEVL = Builder.createScalarPhi(
        {MaxEVL, &EVL}, DebugLoc::getUnknown(), "prev.evl");

    for (VPBasicBlock *VPBB : VPBlockUtils::blocksOnly<VPBasicBlock>(
             vp_depth_first_deep(Plan.getVectorLoopRegion()->getEntry()))) {
      for (VPRecipeBase &R : *VPBB) {
        VPValue *V1, *V2;
        if (!match(&R,
                   m_VPInstruction<VPInstruction::FirstOrderRecurrenceSplice>(
                       m_VPValue(V1), m_VPValue(V2))))
          continue;
        VPValue *Imm = Plan.getOrAddLiveIn(
            ConstantInt::getSigned(Type::getInt32Ty(Plan.getContext()), -1));
        VPWidenIntrinsicRecipe *VPSplice = new VPWidenIntrinsicRecipe(
            Intrinsic::experimental_vp_splice,
            {V1, V2, Imm, Plan.getTrue(), PrevEVL, &EVL},
            R.getVPSingleValue()->getScalarType(), {}, {}, R.getDebugLoc());
        VPSplice->insertBefore(&R);
        R.getVPSingleValue()->replaceAllUsesWith(VPSplice);
      }
    }
  }

  VPValue *HeaderMask = LoopRegion->getHeaderMask();
  if (!HeaderMask)
    return;

  // Ensure that any reduction that uses a select to mask off tail lanes does so
  // in the vector loop, not the middle block, since EVL tail folding can have
  // tail elements in the penultimate iteration.
  assert(all_of(*Plan.getMiddleBlock(), [&Plan, HeaderMask](VPRecipeBase &R) {
    if (match(&R, m_ComputeReductionResult(m_Select(m_Specific(HeaderMask),
                                                    m_VPValue(), m_VPValue()))))
      return R.getOperand(0)->getDefiningRecipe()->getRegion() ==
             Plan.getVectorLoopRegion();
    return true;
  }));

  // Replace the abstract header mask with a mask equivalent to predicating by
  // EVL: icmp ult step-vector, EVL
  auto Builder = VPBuilder::getToInsertAfter(EVL.getDefiningRecipe());
  Type *EVLType = EVL.getScalarType();
  VPValue *EVLMask = Builder.createICmp(
      CmpInst::ICMP_ULT,
      Builder.createNaryOp(VPInstruction::StepVector, {}, EVLType), &EVL);
  HeaderMask->replaceAllUsesWith(EVLMask);
}

/// Converts a tail folded vector loop region to step by
/// VPInstruction::ExplicitVectorLength elements instead of VF elements each
/// iteration.
///
/// - Add a VPCurrentIterationPHIRecipe and related recipes to \p Plan and
///   replaces all uses of the canonical IV except for the canonical IV
///   increment with a VPCurrentIterationPHIRecipe. The canonical IV is used
///   only for loop iterations counting after this transformation.
///
/// - The header mask is replaced with a header mask based on the EVL.
///
/// - Plans with FORs have a new phi added to keep track of the EVL of the
///   previous iteration, and VPFirstOrderRecurrencePHIRecipes are replaced with
///   @llvm.vp.splice.
///
/// The function uses the following definitions:
///  %StartV is the canonical induction start value.
///
/// The function adds the following recipes:
///
/// vector.ph:
/// ...
///
/// vector.body:
/// ...
/// %CurrentIter = CURRENT-ITERATION-PHI [ %StartV, %vector.ph ],
///                                      [ %NextIter, %vector.body ]
/// %AVL = phi [ trip-count, %vector.ph ], [ %NextAVL, %vector.body ]
/// %VPEVL = EXPLICIT-VECTOR-LENGTH %AVL
/// ...
/// %OpEVL = cast i32 %VPEVL to IVSize
/// %NextIter = add IVSize %OpEVL, %CurrentIter
/// %NextAVL = sub IVSize nuw %AVL, %OpEVL
/// ...
///
/// If MaxSafeElements is provided, the function adds the following recipes:
/// vector.ph:
/// ...
///
/// vector.body:
/// ...
/// %CurrentIter = CURRENT-ITERATION-PHI [ %StartV, %vector.ph ],
///                                      [ %NextIter, %vector.body ]
/// %AVL = phi [ trip-count, %vector.ph ], [ %NextAVL, %vector.body ]
/// %cmp = cmp ult %AVL, MaxSafeElements
/// %SAFE_AVL = select %cmp, %AVL, MaxSafeElements
/// %VPEVL = EXPLICIT-VECTOR-LENGTH %SAFE_AVL
/// ...
/// %OpEVL = cast i32 %VPEVL to IVSize
/// %NextIter = add IVSize %OpEVL, %CurrentIter
/// %NextAVL = sub IVSize nuw %AVL, %OpEVL
/// ...
///
void VPlanTransforms::addExplicitVectorLength(
    VPlan &Plan, const std::optional<unsigned> &MaxSafeElements) {
  if (Plan.hasScalarVFOnly())
    return;
  VPRegionBlock *LoopRegion = Plan.getVectorLoopRegion();
  VPBasicBlock *Header = LoopRegion->getEntryBasicBlock();

  auto *CanIVTy = LoopRegion->getCanonicalIVType();
  auto *CanonicalIVIncrement = LoopRegion->getOrCreateCanonicalIVIncrement();

  VPBuilder Builder(Header->getFirstNonPhi());
  // Create the AVL (application vector length), starting from TC -> 0 in steps
  // of EVL.
  VPPhi *AVLPhi = Builder.createScalarPhi(
      {Plan.getTripCount()}, DebugLoc::getCompilerGenerated(), "avl");
  VPValue *AVL = AVLPhi;

  if (MaxSafeElements) {
    // Support for MaxSafeDist for correct loop emission.
    VPValue *AVLSafe = Plan.getConstantInt(CanIVTy, *MaxSafeElements);
    VPValue *Cmp = Builder.createICmp(ICmpInst::ICMP_ULT, AVL, AVLSafe);
    AVL = Builder.createSelect(Cmp, AVL, AVLSafe, DebugLoc::getUnknown(),
                               "safe_avl");
  }
  auto *VPEVL = Builder.createNaryOp(VPInstruction::ExplicitVectorLength, AVL,
                                     DebugLoc::getUnknown(), "evl");

  // The vector loop steps by EVL.
  VPValue *Step = addVariableStep(Plan, VPEVL);

  Builder.setInsertPoint(CanonicalIVIncrement);
  VPValue *NextAVL =
      Builder.createSub(AVLPhi, Step, DebugLoc::getCompilerGenerated(),
                        "avl.next", {/*NUW=*/true, /*NSW=*/false});
  AVLPhi->addIncoming(NextAVL);

  fixupVFUsersForEVL(Plan, *VPEVL);
  removeDeadRecipes(Plan);
  // TODO: support unroll factor > 1.
  Plan.setUF(1);
}

void VPlanTransforms::convertToVariableLengthStep(VPlan &Plan) {
  // Find the vector loop entry by locating VPCurrentIterationPHIRecipe.
  // There should be only one VPCurrentIteration in the entire plan.
  VPCurrentIterationPHIRecipe *CurrentIteration = nullptr;

  for (VPBasicBlock *VPBB : VPBlockUtils::blocksAs<VPBasicBlock>(
           vp_depth_first_shallow(Plan.getEntry())))
    for (VPCurrentIterationPHIRecipe &PhiR :
         make_isa_range<VPCurrentIterationPHIRecipe>(VPBB->phis())) {
      assert(!CurrentIteration &&
             "Found multiple CurrentIteration. Only one expected");
      CurrentIteration = &PhiR;
    }

  // Early return if it is not variable-length stepping.
  if (!CurrentIteration)
    return;

  VPBasicBlock *HeaderVPBB = CurrentIteration->getParent();
  VPValue *CurrentIterationIncr = CurrentIteration->getBackedgeValue();

  // Convert CurrentIteration to concrete recipe.
  auto *ScalarR =
      VPBuilder(CurrentIteration)
          .createScalarPhi(
              {CurrentIteration->getStartValue(), CurrentIterationIncr},
              CurrentIteration->getDebugLoc(), "current.iteration.iv");
  CurrentIteration->replaceAllUsesWith(ScalarR);
  CurrentIteration->eraseFromParent();

  // Replace CanonicalIVInc with CurrentIteration increment if it exists.
  auto *CanonicalIV = cast<VPPhi>(&*HeaderVPBB->begin());
  if (auto *CanIVInc = findSingleUser<VPInstruction>(
          CanonicalIV, m_c_Add(m_VPValue(), m_Specific(&Plan.getVFxUF())))) {
    CanIVInc->replaceAllUsesWith(CurrentIterationIncr);
    CanIVInc->eraseFromParent();
  }
}

void VPlanTransforms::convertEVLExitCond(VPlan &Plan) {
  VPRegionBlock *LoopRegion = Plan.getVectorLoopRegion();
  if (!LoopRegion)
    return;
  VPBasicBlock *Header = LoopRegion->getEntryBasicBlock();
  if (Header->empty())
    return;
  // The EVL IV is always at the beginning.
  auto *EVLPhi = dyn_cast<VPCurrentIterationPHIRecipe>(&Header->front());
  if (!EVLPhi)
    return;

  // Bail if not an EVL tail folded loop.
  VPValue *AVL;
  if (!match(EVLPhi->getBackedgeValue(),
             m_c_Add(m_ZExtOrSelf(m_EVL(m_VPValue(AVL))), m_Specific(EVLPhi))))
    return;

  // The AVL may be capped to a safe distance.
  VPValue *SafeAVL, *UnsafeAVL;
  if (match(AVL,
            m_Select(m_SpecificICmp(CmpInst::ICMP_ULT, m_VPValue(UnsafeAVL),
                                    m_VPValue(SafeAVL)),
                     m_Deferred(UnsafeAVL), m_Deferred(SafeAVL))))
    AVL = UnsafeAVL;

  VPValue *AVLNext;
  [[maybe_unused]] bool FoundAVLNext =
      match(AVL, m_VPInstruction<Instruction::PHI>(
                     m_Specific(Plan.getTripCount()), m_VPValue(AVLNext)));
  assert(FoundAVLNext && "Didn't find AVL backedge?");

  VPBasicBlock *Latch = LoopRegion->getExitingBasicBlock();
  auto *LatchBr = cast<VPInstruction>(Latch->getTerminator());
  if (match(LatchBr, m_BranchOnCond(m_True())))
    return;

  VPValue *CanIVInc = vputils::findCanonicalIVIncrement(Plan);
  auto *ExitCond = findSingleUser<VPInstruction>(
      CanIVInc, m_SpecificICmp(CmpInst::ICMP_EQ, m_Specific(CanIVInc),
                               m_Specific(&Plan.getVectorTripCount())));

  Type *AVLTy = AVLNext->getScalarType();
  VPBuilder Builder(ExitCond);
  ExitCond->replaceAllUsesWith(
      Builder.createICmp(CmpInst::ICMP_EQ, AVLNext, Plan.getZero(AVLTy)));
}

void VPlanTransforms::foldPredicateMerge(VPlan &Plan, VPCostContext &CostCtx) {
  if (Plan.hasScalarVFOnly())
    return;

  for (VPBasicBlock *VPBB : VPBlockUtils::blocksOnly<VPBasicBlock>(
           vp_depth_first_deep(Plan.getVectorLoopRegion()))) {
    for (VPRecipeBase &R : make_early_inc_range(*VPBB)) {
      // Wrap in-loop operations and the vp.merge (cleanup tail poison) to
      // expression recipes since the vp.merge will be optmized out in the
      // backend.
      VPValue *True;
      if (!match(&R,
                 m_Intrinsic<Intrinsic::vp_merge>(m_VPValue(), m_VPValue(True),
                                                  m_VPValue(), m_VPValue())))
        continue;

      auto *VPMerge = cast<VPWidenIntrinsicRecipe>(&R);
      VPSingleDefRecipe *InLoopOp =
          dyn_cast<VPSingleDefRecipe>(VPMerge->getOperand(1));
      // TODO: Support cmp-select reductions.
      if (!InLoopOp || !isa<VPWidenRecipe, VPWidenIntrinsicRecipe>(InLoopOp) ||
          match(InLoopOp, m_Select(m_VPValue(), m_VPValue(), m_VPValue())))
        continue;

      // Backend can only fold vp.merge to true operand when 1) vp.merge is the
      // only user 2) vp.merge and the true operand are in the same block.
      if (!True->hasOneUse() || VPMerge->getParent() != InLoopOp->getParent())
        continue;

      // Query TTI to check if vp.merge can be folded.
      if (any_of(Plan.vectorFactors(), [&](ElementCount VF) {
            return VPMerge->computeCost(VF, CostCtx) != 0;
          }))
        continue;

      // Only convert the in-loop operations with tail-folding predication to
      // expression recipe.
      if (!all_of(VPMerge->users(), [](VPUser *U) {
            return isa<VPReductionPHIRecipe>(U) ||
                   match(U, m_ComputeReductionResult(m_VPValue()));
          }))
        continue;

      auto IP = std::next(VPMerge->getIterator());
      auto *Expr = new VPExpressionRecipe(InLoopOp, VPMerge);
      Expr->insertBefore(IP);
      VPMerge->replaceAllUsesWith(Expr);
    }
  }
}
