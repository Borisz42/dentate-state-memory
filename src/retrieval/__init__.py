"""Dentate v7.0 Retrieval Module (Section 4).

Provides:
- ForwardBackwardWavefrontPPR & WavefrontPPRResult:
    Sparse 1D CSR forward-backward Steiner wavefront Personalized PageRank engine
    and connected multi-hop HyperPath chain extraction.
- CandidateHyperPathBranch, EntropyRoutingDecision, EntropyBranchRouter & compute_normalized_entropy:
    Training-free, hardware-scaled Shannon entropy branch scoring, context budgeting,
    and Stage 5 Modulo critic activation.
"""

from src.retrieval.wavefront_ppr import (
    ForwardBackwardWavefrontPPR,
    WavefrontPPRResult,
)
from src.retrieval.entropy_router import (
    CHOICE_LABELS,
    CandidateHyperPathBranch,
    EntropyBranchRouter,
    EntropyRoutingDecision,
    compute_normalized_entropy,
)
from src.retrieval.hipporag2_faithful import (
    FaithfulHippoRAG2Retriever,
    HippoRAGOpenIECache,
)
from src.retrieval.decision_rag import (
    CandidateBranch,
    DecisionRAGLogitEvaluator,
    fuse_branch_scores,
    navigate_hierarchical_tree,
)

__all__ = [
    "CHOICE_LABELS",
    "CandidateBranch",
    "CandidateHyperPathBranch",
    "DecisionRAGLogitEvaluator",
    "EntropyBranchRouter",
    "EntropyRoutingDecision",
    "FaithfulHippoRAG2Retriever",
    "ForwardBackwardWavefrontPPR",
    "HippoRAGOpenIECache",
    "WavefrontPPRResult",
    "compute_normalized_entropy",
    "fuse_branch_scores",
    "navigate_hierarchical_tree",
]
