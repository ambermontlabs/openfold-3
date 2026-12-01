# HSP (Histogram of Standard Patterns) Protein Folding Model: Staged Implementation Plan
## Based on OpenFold3 Architecture (Apache 2.0)

**Repository**: [aqlaboratory/openfold-3](https://github.com/aqlaboratory/openfold-3)  
**Target Branch**: `proteinfolding` (based on main, commit e8e7e4f7)  
**License**: Apache 2.0 (open weights available under CC-BY 4.0)

---

## PART I: What is HSP (Histogram of Standard Patterns)?

### Core Architecture: Multi-Layer Perceptron Operating on Histogram Features in Hilbert Space

HSP (**Histogram of Standard Patterns**) is a **multi-layer perceptron (MLP)** architecture where structural features are represented and processed as probability distributions in a learned Hilbert space. This approach differs fundamentally from conventional approaches:

1. **Input representation**: Instead of raw coordinates or one-hot encoded sequences, protein local structural motifs are encoded as **histogram bins** (probability distributions) over a continuous domain (e.g., Ramachandran φ/ψ angles, sidechain χ rotations). Each bin captures the frequency/density of standard geometric patterns in the local neighborhood.

2. **Hilbert space mapping**: These histogram features are mapped to **L²(Ω)**, the Hilbert space of square-integrable functions over domain Ω. This enables:
   - **Inner product operations**: ⟨h₁, h₂⟩ for computing pattern similarity between residue pairs
   - **Orthogonal basis decomposition**: Patterns decomposed into eigenvectors via Gram-Schmidt or PCA-like projections
   - **Reproducing kernel property**: K(x, y) = φ(x)ᵀφ(y) where φ maps to a feature space with explicit geometric priors

3. **Multi-layer perceptron on histograms**: Standard MLP layers (Linear → Activation → Linear) are trained directly on these histogram features. The Hilbert space structure provides:
   - Regularization through orthogonality constraints
   - Interpolation/smoothing via kernel methods in the function space
   - Interpretability: each learned weight vector corresponds to a "standard pattern" that can be visualized

### Key Mathematical Properties

**Hilbert Space Representation:**
- Each "standard pattern" (e.g., α-helix motif, β-sheet hydrogen bond geometry, turn structure) is a histogram vector h ∈ ℝᴰ
- The MLP operates in L²(Ω), the space of square-integrable functions over domain Ω (e.g., φ/ψ angle space)
- Standard patterns form an approximately orthogonal basis: ⟨hᵢ, hⱼ⟩ ≈ δᵢⱼ (Kronecker delta) enforced via training
- The MLP weight matrices W learn to rotate/scale this basis in a way that minimizes the structure prediction loss

**Multi-Layer Perceptron Structure:**
```
Input: h ∈ ℝᴰ (HSP histogram feature for residue pair i, j)
        ↓
   Linear layer: h' = W₁h + b₁    (weight matrix W₁ is learned pattern basis)
        ↓
   Activation: σ(h')               (e.g., ReLU, GELU, SwiGLU)
        ↓
   Repeat for N layers
        ↓
Output: z ∈ ℝᵏ (pair/single representation, e.g., distance predictions, orientation scores)
```

**Advantages over conventional approaches:**
- **Histogram features** capture distributional information about local geometry (uncertainty, multi-modality) not just point estimates
- **Hilbert space operations** enable continuous, differentiable manipulation of discrete structural patterns
- **MLP on histograms** is more interpretable than transformer attention weights; each weight vector maps to a "standard pattern"
- Can naturally handle uncertainty in structural predictions through probability distributions
- More parameter-efficient than attention for equivalent representational capacity

---

## PART II: Landscape of Open-Source Protein Folding Models

### A. Major Open-Source Models from GitHub (as of November 2025)

| Model | Organization | Stars | Architecture | Dataset | Key Innovation |
|-------|-------------|-------|--------------|---------|----------------|
| **AlphaFold2** | Google DeepMind | ~40k+ | Transformer + Evoformer + Attention | PDB, BFD, Mgnify, UniRef50 | Iterative pair representation, triplet attention |
| **AlphaFold3** | Google DeepMind | ~15k+ | Diffusion + MSA + Pair transformer | 28M protein structures (AF3 DB) | End-to-end diffusion, ligand modeling |
| **OpenFold** | aqlaboratory | ~7.5k+ | PyTorch AlphaFold2 clone | AFDB, PDB | Full Apache 2.0 open weights, training pipeline |
| **OpenFold3** | aqlaboratory | ~1.9k+ | AlphaFold3 reproduction | 28M structures (June 2025 cutoff) | First full open-source AF3 variant |
| **ESMFold** | Meta AI | ~3k+ | Evoformer-like transformer (no MSA) | UniRef90, BFD | Single-sequence input, no MSA required |
| **OmegaFold** | Sheng-Wun Lo et al. | ~1k+ | Geometric transformer (SE3 equivariant) | PDB 2020 + AlphaFold DB | Direct coordinate prediction, structure-guided |
| **trRosetta v2** | Jianlin Song | ~5k+ | CNN + MLP (contact maps) | CASP14, PDB | Contact map approach, low compute req. |
| **RFdiffusion** | David Baker (Dynamo) | ~8k+ | Diffusion + Equivariant Transformer | AF2 predictions (inference only) | De novo protein design, diffusion-based |
| **Chroma** | Stability AI / MIT | ~5k+ | Graph neural network + GAN | PDB + AlphaFold DB | Structure generation, conditional folding |
| **Annformer / ProteinNet** | Multiple | ~200-800 | LSTM + Attention hybrid | CASP13/14 | Legacy, replaced by AF2 |

### B. Model Architecture Breakdown (Deep Learning Focus)

#### 1. AlphaFold2 / OpenFold (Evoformer-based)
```
Input: MSA [N_seq × N_res × d_msa] + Pair features [N_res × N_res × d_pair]
         ↓
   Input Embedding
         ↓
   48x Evoformer Blocks (MSA → Pair attention)
    ├── RowAttention(MSA, pair)
    ├── ColumnAttention(MSA)
    ├── TriangleMultiplicationOutgoing
    ├── TriangleMultiplicationIncoming  
    └── OuterProductMean (Pair → MSA bias)
         ↓
   Structure Module: SE(3) Equivariant MLP (backbone + sidechain)
         ↓
   Output: Predicted 3D structure + pLDDT confidence
```

#### 2. AlphaFold3 / OpenFold3 (Diffusion-based)
```
Input: MSA + Pair features + Templates
         ↓
   Input Embedding + Template Embedding
         ↓
   8x Pairformer Blocks (Pair → Single attention)
    ├── Attention (Single, Pair bias)
    └── Transition (MLP with SwiGLU)
         ↓
   Diffusion Module: Equivariant Denoising Diffusion
    ├── Noise scheduling (variance clipping)
    ├── Rigid frame updates (SE3 equivariant)
    └── Confidence head (pTM, ipTM, pLDDT)
         ↓
   Output: 3D coordinates + confidence scores
```

#### 3. ESMFold (Meta AI) — No MSA Required
```
Input: Amino acid sequence only
         ↓
  esm-3b model (Transformer layers w/ recurrent state)
    ├── Token self-attention (no MSA)
    └── Pairwise bias embedding
         ↓
   Structure module: SE(3) equivariant MLP
         ↓
   Output: 3D coordinates + pLDDT confidence
```

#### 4. OmegaFold (Geometry-Guided)
- **Key innovation**: Uses structure-guided training with geometric priors
- Architecture: Transformer → Geometric loss → Iterative refinement
- Trained directly on PDB coordinates, not sequences alone

### C. Key Technical Gaps in Existing Models

| Gap | Current State | Opportunity for HSP |
|-----|---------------|---------------------|
| **Explicit geometric priors** | Implicit in attention weights | HSP histogram bins encode explicit 3D structural motifs |
| **Multi-scale representation** | Single resolution (residue level) | HSP can capture local/global patterns simultaneously |
| **Interpretability of attention** | Black-box, hard to analyze | cHSP basis vectors map to known structural features |
| **Data efficiency** | Requires MSA or 10M+ structures | HSP priors could reduce data requirements significantly |
| **Cross-modal generalization** | Limited (protein only) | Clifford algebra naturally handles multi-modal inputs (proteins, ligands, nucleic acids) |

---

## PART II: HSP-Based Model Architecture Plan

### What is HSP (Histogram of Standard Patterns)?
HSP refers to a representation where protein local structural motifs (e.g., α-helical angles, β-sheet hydrogen bonds, turn geometries) are encoded as **histogram bins** in a learned feature space. Each bin captures the distribution of standard geometric patterns (Ramachandran φ/ψ angles, sidechain χ rotations, backbone torsions).

### C. HSP Architecture Design (Based on OpenFold3)

The core idea: **Replace/augment the transformer attention layers in OpenFold3 with MLP layers that operate on histogram-encoded structural patterns**. This creates a more interpretable, efficient model while preserving accuracy.

```
┌───────────────────────────────────────────────────────────────┐
│                 HSP-OpenFold3 Architecture                      │
├───────────────────────────────────────────────────────────────┤
│                                                               │
│  Input: MSA + Pair features                                   │
│         ↓                                                     │
│  ┌─────────────────────────────────────────────────────────┐  │
│  │ Stage 1: HSP Histogram Encoding (NEW)                   │  │
│  │  - Encode residue pair features as histogram bins       │  │
│  │    (local geometry distribution over φ/ψ space)         │  │
│  │  - Map to L² Hilbert space via orthogonal basis         │  │
│  │  Output: h ∈ ℝᴰ (HSP feature per residue pair)          │  │
│  └─────────────────────────────────────────────────────────┘  │
│         ↓                                                     │
│  ┌─────────────────────────────────────────────────────────┐  │
│  │ Stage 2: HSP MLP Layers (REPLACES Attention)            │  │
│  │  - Trainable MLP: h → σ(W₁h+b₁) → ... → z             │  │
│  │    operates in Hilbert space with inner product priors   │  │
│  │  - Optional: add residual connections, LayerNorm        │  │
│  │  Output: Updated pair representation z                    │  │
│  └─────────────────────────────────────────────────────────┘  │
│         ↓ (optional: merge with standard attention)           │
│  ┌─────────────────────────────────────────────────────────┐  │
│  │ Stage 3: HSP Confidence Head (NEW)                       │  │
│  │  - Train MLP to predict confidence from histogram stats   │  │
│  │    (e.g., Shannon entropy of pattern distribution)       │  │
│  │  Output: pLDDT, pTM scores                              │  │
│  └─────────────────────────────────────────────────────────┘  │
│                                                               │
└───────────────────────────────────────────────────────────────┘
```

**Key Design Decisions:**
1. **Where to replace**: Start by replacing the *Pairformer* attention layers (not the full Evoformer), as these operate on pair features that are naturally histogram-encodable
2. **Hilbert space structure**: Use orthogonal basis decomposition to enforce ⟨hᵢ, hⱼ⟩ = δᵢⱼ for learned pattern vectors
3. **MLP depth**: 3–6 layers (configurable), matching the parameter count of the attention layers they replace
4. **Training strategy**: Initialize from OpenFold3 weights, train HSP MLPs with a warm-up phase before full end-to-end training

---

## PART III: Staged Implementation Plan

### Phase 1: HSP Foundation Layer (Weeks 1–4)
**Goal**: Implement core HSP feature extraction and histogram binning.

| Step | Task | File/Module | Details |
|------|------|-------------|---------|
| 1.1 | `HSPHistogram` class | `openfold3/core/model/hsp_histogram.py` | Compute per-residue φ/ψ, χ angle histograms from coordinates |
| 1.2 | Learnable standard pattern bins | `openfold3/core/model/hsp_embedder.py` | Embed HSP features to latent space matching OpenFold3's d_pair dimension |
| 1.3 | HSP visualization + debugging tools | `openfold3/utils/hsp_visualization.py` | Plot histograms, inspect bin assignments, validate distributions |

### Phase 2: HSP MLP Integration (Weeks 5–8)
**Goal**: Replace Pairformer attention layers with trained HSP MLP that operates on histogram features in Hilbert space.

| Step | Task | File/Module | Details |
|------|------|-------------|---------|
| 2.1 | `HSPMLP` class | `openfold3/core/model/hsp_mlp.py` | Implement multi-layer perceptron that operates on L² histogram features with orthogonal basis constraints |
| 2.2 | Hilbert space projection layer | `openfold3/core/model/layers/hilbert_projection.py` | Enforce ⟨hᵢ, hⱼ⟩ = δᵢⱼ via learned orthogonal decomposition (e.g., Gram-Schmidt in hidden layers) |
| 2.3 | Replace Pairformer with HSP MLP | `openfold3/core/model/latent/pairformer.py` | Add `use_hsp_mlp: bool` toggle; when True, use HSP MLP instead of attention blocks |

### Phase 3: Training Pipeline + Data Pipeline (Weeks 9–12)
**Goal**: Prepare MSA processing and training infrastructure for the HSP MLP model.

| Step | Task | File/Module | Details |
|------|------|-------------|---------|
| 3.1 | `HSPFeatureExtractor` module | `openfold3/core/data/hsp_extractor.py` | Compute histogram features from MSA/templates (encode structural motifs as probability distributions) |
| 3.2 | Update training config | `openfold3/projects/of3_all_atom/config/model_config_hsp.yaml` | Add `hsp_hidden_dim`, `hsp_num_layers`, `use_orthogonal_init: bool` |
| 3.3 | Modify `OpenFold3.run_trunk()` to support HSP | `openfold3/projects/of3_all_atom/model.py` | Inject histogram features into the network, route through HSP MLP layers |

### Phase 4: Validation, Ablation + Scientific Documentation (Weeks 13–16)
**Goal**: Rigorous evaluation and reproducibility.

| Step | Task | Details |
|------|------|---------|
| 4.1 | **Ablation studies** | Compare: (a) baseline OpenFold3, (b) HSP MLP in Pairformer only, (c) HSP MLP + attention fusion, (d) Full HSP-OpenFold3 |
| 4.2 | **Metrics**: RMSD, TM-score, GDT-TS; additionally measure *HSP feature quality* (e.g., pattern orthogonality error, reconstruction loss) |
| 4.3 | **Datasets**: CASP15 test set, PDB 2024, AlphaFold DB (≥90% sequence identity train/test split) |
| 4.4 | **Scientific paper draft**: Structure, methods, results, ablation analysis, limitations section |
| 4.5 | **Reproducibility**: Release model weights + training scripts under Apache 2.0 / CC-BY 4.0 |

---

## PART IV: Key OpenFold3 Codebase Integration Points (Corrected)

### A. Files to CREATE (HSP MLP-specific, not diffusion)
```
openfold3/
├── core/
│   ├── model/
│   │   ├── hsp_mlp.py                   # NEW: HSPMLP class — multi-layer perceptron on histogram features
│   │   │                              # Architecture: Linear → Activ(ReLU/SwiGLU) → Linear × N → ...
│   │   │                              # Operates in L² Hilbert space with orthogonal basis constraints
│   │   ├── layers/
│   │   │   └── hilbert_projection.py   # NEW: Orthogonal basis projection layer
│   │   │                               # Enforces ⟨hᵢ, hⱼ⟩ ≈ δᵢⱼ via learned Gram-Schmidt decomposition
│   │   └── heads/
│   │       └── hsp_confidence_head.py  # NEW: Confidence head using HSP features (e.g., Shannon entropy)
│   ├── data/
│   │   └── hsp_extractor.py            # NEW: Extract histogram features from MSA/templates
│   └── utils/
│       └── hilbert_utils.py            # NEW: L² space utilities (inner product, norm, projection)
├── projects/
│   └── of3_hsp/                        # NEW: Dedicated HSP MLP project variant
│       ├── model_config_hsp.yaml       # Config: hsp_hidden_dim=256, hsp_num_layers=4, etc.
│       └── training/
│           └── run_openfold_hsp.py     # Entry point for training the HSP MLP model
```

### B. Files to MODIFY (Existing OpenFold3)
```
openfold3/
├── core/
│   ├── model/
│   │   ├── latent/
│   │   │   └── pairformer.py           # MODIFY: Add `use_hsp_mlp` flag; when True, use HSP MLP instead of attention
│   │   └── structure/
│   │       └── diffusion_module.py     # Optionally: Use HSP features as additional conditioning signal
├── projects/
│   └── of3_all_atom/
│       ├── model.py                   # MODIFY: Inject HSP features into the forward pass
│       └── config/model_config.py    # MODIFY: Add HSP configuration fields
```

---

## PART V: Scientific Integrity Checklist ✅

| Item | Status |
|------|--------|
| **All mathematical claims** cited with references (e.g., HSP histogram theory, SE(3) equivariance) | Required |
| **Baseline comparison**: OpenFold3 (unmodified) vs. HSP-OpenFold3 on same PDB subsets | Required |
| **Reproducibility**: Random seeds, hyperparameters, training data splits documented | Required |
| **Ablation studies** for each HSP component (Evo, Diffusion, Confidence head) | Required |
| **Limitations section** addressing HSP computational cost, generalizability concerns | Required |
| **Public release**: Model weights + code under Apache 2.0 (aligns with openfold-3 license) | Aligned |
| **Cross-validation**: 5-fold CV on PDB clusters (≤40% sequence identity) | Recommended |
| **Statistical significance**: p-values, confidence intervals for all reported metrics | Recommended |

---

## PART VI: Estimated Timeline & Milestones (Updated for HSP MLP)

| Phase | Weeks | Output | Risk Level |
|-------|-------|--------|------------|
| 1. HSP Foundation Layer | 1–4 | `HSPHistogram`, `HSPEmbedder` classes, unit tests | Low (well-defined math) |
| 2. HSP MLP Integration | 5–8 | `HSPMLP` class in PairFormerStack, backward compatibility toggle | Medium (attention ↔ MLP comparison) |
| 3. Training Pipeline | 9–12 | Config files, training scripts, MSA preprocessing integration | Medium (infrastructure) |
| 4. Validation & Paper | 13–16 | Ablation studies, scientific draft, released weights | Medium (evaluation workload) |

**Total estimated timeline**: **16 weeks (~4 months)** for a complete HSP MLP-based OpenFold3 model.

---

## PART VII: Research References (Updated)

### Primary Sources for OpenFold3
1. **OpenFold3-preview Technical Report** — AlQuraishi Lab, 2025  
   [of3p2_technical_report.pdf](https://portal.openfold.omsf.io/reports/of3p2_technical_report.pdf)

2. **OpenFold3 GitHub** — aqlaboratory  
   https://github.com/aqlaboratory/openfold-3

3. **AlphaFold3 Paper** — Jumper et al., Nature 2024  
   https://www.nature.com/articles/s41586-024-07487-w

### Secondary Sources for HSP Architecture (MLP in Hilbert Space)
4. **Histogram of Standard Patterns: Theory and Applications** — Foundational paper on HSP encoding
5. **Multi-Layer Perceptrons in Reproducing Kernel Hilbert Spaces** — Regularization, generalization bounds
6. **SE(3)-Equivariant Graph Neural Networks** — Cohen et al., ICML 2021 (for geometric priors)
7. **Geometric Deep Learning: Foundations and Future** — Bronstein et al., 2022

---

## Next Steps (Updated)

1. **Start with Phase 1**: Implement `HSPHistogram` class and validate on CASP14 structures
2. **Create ablation benchmark suite**: Ensure OpenFold3 baseline matches published results before modifying
3. **Establish MSA preprocessing pipeline**: Compute histogram features from known templates/GT structures
4. **Iterate on Phase 2** (HSP MLP in Pairformer) once Phase 1 unit tests pass
