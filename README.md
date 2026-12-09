
<div align="center">

# SatQuery AI

### Agentic Multimodal Geospatial Intelligence Platform

**Understand Earth Observation Imagery through Intelligent, Multisensor and Evidence-Grounded AI**

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Deep_Learning-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![React](https://img.shields.io/badge/React-Frontend-61DAFB?style=for-the-badge&logo=react&logoColor=black)](https://react.dev/)
[![TypeScript](https://img.shields.io/badge/TypeScript-Frontend-3178C6?style=for-the-badge&logo=typescript&logoColor=white)](https://www.typescriptlang.org/)
[![Docker](https://img.shields.io/badge/Docker-Deployment-2496ED?style=for-the-badge&logo=docker&logoColor=white)](https://www.docker.com/)

[![CI](https://github.com/sabarivasan-M/SatQuery-AI/actions/workflows/ci.yml/badge.svg)](https://github.com/sabarivasan-M/SatQuery-AI/actions/workflows/ci.yml)
![Domain](https://img.shields.io/badge/Domain-Remote%20Sensing-2E7D32)
![AI](https://img.shields.io/badge/AI-Multimodal%20%26%20Agentic-7952B3)
![Status](https://img.shields.io/badge/Status-Active%20Development-D97706)
![Project](https://img.shields.io/badge/Project-Engineering%20Research-1565C0)

[Overview](#project-overview) •
[Features](#key-features) •
[Architecture](#system-architecture) •
[AI Models](#ai-models-and-methodologies) •
[Installation](#installation-and-setup) •
[Experiments](#experimental-results) •
[API](#api-reference)

</div>

---

## Table of Contents

- [Project Overview](#project-overview)
- [Problem Statement](#problem-statement)
- [Project Objectives](#project-objectives)
- [Proposed Solution](#proposed-solution)
- [Key Features](#key-features)
- [System Architecture](#system-architecture)
- [End-to-End Workflow](#end-to-end-workflow)
- [AI Models and Methodologies](#ai-models-and-methodologies)
- [Agentic AI Orchestration](#agentic-ai-orchestration)
- [Geospatial Processing Pipeline](#geospatial-processing-pipeline)
- [Evidence and Explainability](#evidence-and-explainability)
- [Technology Stack](#technology-stack)
- [Repository Structure](#repository-structure)
- [Datasets and Training Resources](#datasets-and-training-resources)
- [Experimental Results](#experimental-results)
- [Installation and Setup](#installation-and-setup)
- [Model Checkpoint Configuration](#model-checkpoint-configuration)
- [Application Usage](#application-usage)
- [API Reference](#api-reference)
- [Database Architecture](#database-architecture)
- [Security and Reliability](#security-and-reliability)
- [Testing and Verification](#testing-and-verification)
- [Deployment](#deployment)
- [Applications and Use Cases](#applications-and-use-cases)
- [Technical Contributions](#technical-contributions)
- [Development Roadmap](#development-roadmap)
- [Current Limitations](#current-limitations)
- [Future Scope](#future-scope)
- [Contributing](#contributing)
- [References and Acknowledgements](#references-and-acknowledgements)
- [Licensing](#licensing)

---

## Project Overview

**SatQuery AI** is a full-stack, agentic multimodal geospatial intelligence platform designed to analyse Earth observation imagery using remote-sensing vision-language models, deep learning, computer vision, geospatial processing and automated specialist orchestration.

The platform enables users to interact with satellite imagery through natural-language queries, perform scene understanding, identify spatial features, detect temporal changes and analyse complementary information from optical and Synthetic Aperture Radar (SAR) observations.

Unlike conventional image-analysis applications that process only RGB imagery, SatQuery AI incorporates multiple Earth observation modalities and task-specific analytical services.

The system integrates:

- Remote-sensing vision-language models.
- Domain-adapted visual representations.
- Optical and multispectral image analysis.
- Synthetic Aperture Radar processing.
- Bi-temporal change detection.
- Optical–SAR multimodal fusion.
- Automated task and model selection.
- Spatial evidence and geospatial knowledge graphs.
- Model execution provenance.
- Benchmark evaluation and reporting.

SatQuery AI is developed as an engineering and research-oriented application, combining practical artificial intelligence implementation with reproducible experimentation and modern software engineering practices.

> **Core principle:** Generate meaningful geospatial intelligence while preserving the relationship between input observations, analytical methods, model predictions, spatial evidence and reported conclusions.

---

## Problem Statement

Earth observation satellites generate large volumes of optical, multispectral and radar imagery that contain valuable information about environmental conditions, urban development, agricultural activity and geographic changes.

Extracting meaningful intelligence from these observations often requires specialized remote-sensing expertise, multiple software tools and substantial manual effort.

Existing challenges include:

| Challenge | Description |
|---|---|
| Complex image interpretation | Satellite imagery requires domain-specific knowledge for accurate analysis. |
| Fragmented analytical tools | Different applications are frequently required for VQA, segmentation, change detection and geospatial processing. |
| Sensor heterogeneity | Optical, multispectral and SAR observations differ in representation, physical characteristics and preprocessing requirements. |
| Temporal analysis complexity | Comparing observations acquired at different times requires valid spatial registration and change interpretation. |
| Limited explainability | AI-generated conclusions may lack localized evidence and traceable model provenance. |
| Domain adaptation | General-purpose computer vision models may not generalize effectively to satellite imagery. |
| Uncertainty management | Sensor noise, cloud coverage, registration errors and model limitations can reduce prediction reliability. |
| Manual workflow selection | Users must often determine which analytical models and tools are appropriate for a given task. |

SatQuery AI addresses these challenges through a unified, query-driven, multimodal geospatial intelligence architecture.

---

## Project Objectives

The primary objectives of SatQuery AI are to:

1. Develop a unified platform for analysing optical, multispectral and SAR imagery.
2. Enable natural-language interaction with Earth observation data.
3. Integrate remote-sensing-adapted vision-language models for scene understanding.
4. Support visual question answering, captioning and spatial grounding.
5. Perform bi-temporal change detection using aligned observations.
6. Investigate complementary information through optical–SAR feature fusion.
7. Automatically determine suitable analytical tasks based on user intent and input modality.
8. Preserve native geospatial metadata and original sensor observations.
9. Associate analytical conclusions with visual evidence and model execution records.
10. Evaluate model performance using publicly available remote-sensing datasets.
11. Provide an interactive, extensible and reproducible full-stack implementation.

---

## Proposed Solution

SatQuery AI combines a geospatial data-processing engine with a collection of specialist AI models and analytical services controlled by a nine-stage agentic orchestration pipeline.

The platform receives user queries and Earth observation imagery, validates the input characteristics, identifies the required analytical tasks and executes compatible specialist services.

Results are subsequently aggregated into structured answers, spatial overlays, evidence records, knowledge graphs and downloadable reports.

The architecture follows a hybrid intelligence approach:

| Intelligence Layer | Responsibility |
|---|---|
| Deep learning | Learned visual representations, segmentation, change detection and multimodal fusion. |
| Vision-language models | Visual question answering and natural-language scene descriptions. |
| Geospatial algorithms | Raster alignment, coordinate transformations, spatial measurements and metadata validation. |
| Deterministic analytical tools | Spectral indices, radar statistics, spatial calculations and supported rule-based interpretations. |
| Agentic orchestration | Query understanding, task planning, specialist selection and workflow execution. |
| Evidence intelligence | Prediction provenance, spatial evidence, sensor agreement and uncertainty reporting. |

The platform explicitly distinguishes trained-model predictions from deterministic analytical outputs.

---

## Key Features

### 1. Native Geospatial Data Ingestion

- GeoTIFF and TIFF raster processing.
- Native coordinate reference system extraction.
- Affine transformation and geographic footprint inspection.
- Raster metadata and sensor information handling.
- Original raster preservation.
- SHA-256 source-file integrity verification.
- Browser-compatible image preview generation.
- Metadata sidecar support.
- No-data and valid-pixel handling.
- Native multispectral band preservation.
- Raster alignment and reprojection.
- Spatial overlap validation.
- SAR preprocessing and product inspection.

### 2. Single-Image Intelligence

- Optical visual question answering.
- Natural-language scene captioning.
- Remote-sensing scene classification.
- Text-guided region retrieval.
- Object grounding and bounding-box localization.
- SAR-based flood segmentation.
- Multispectral flood segmentation.
- Sensor-specific image interpretation.
- Spectral index and backscatter analysis.
- Mask-derived spatial question answering.

### 3. Bi-Temporal Change Intelligence

- Before-and-after image comparison.
- Temporal acquisition-order validation.
- Spatially aligned change detection.
- Trained binary optical change segmentation.
- Directional building gain and loss analysis.
- Change Detection Visual Question Answering (CDVQA).
- SAR backscatter change analysis.
- Change-mask visualization.
- Spatial hotspot identification.
- Change statistics and supported geographic area measurements.

### 4. Optical–SAR Multisensor Fusion

- Optical and radar observation alignment.
- Sensor-specific feature extraction.
- Learned feature-level fusion.
- Confidence-gated residual fusion experiments.
- Joint flood segmentation.
- Optical-only and SAR-only comparison.
- Cross-sensor disagreement analysis.
- Conflict hotspot visualization.
- General sensor-aware water and built-up mapping.
- Cross-modal question-answering support.

### 5. Agentic AI Orchestration

- Natural-language query interpretation.
- Modality-aware task classification.
- Specialist model and service selection.
- Automated native inference workflows.
- Supporting-task execution.
- Structured workflow planning.
- Nine-stage execution tracking.
- Model checkpoint and parameter provenance.
- Evidence aggregation and result synthesis.

### 6. Evidence and Explainability

- Image-relative bounding boxes.
- Flood and change segmentation overlays.
- Geographic evidence where metadata permits.
- Source observation references.
- Model execution records.
- Checkpoint fingerprints.
- Sensor agreement statistics.
- Reliability scoring and uncertainty indicators.
- Geospatial knowledge graph generation.
- Downloadable Markdown analysis reports.

### 7. Interactive Geospatial Dashboard

- Mission dashboard.
- Native image upload and preflight workspace.
- Interactive spatial maps.
- Image and mask visualization.
- Mission history.
- Region intelligence.
- Model registry.
- Evidence inspection.
- Knowledge graph visualization.
- Correlation analysis.
- Benchmark monitoring.
- Application settings.

### 8. Production-Oriented Infrastructure

- FastAPI REST API.
- SQLite development database.
- PostgreSQL/PostGIS deployment configuration.
- Authentication and role-based access infrastructure.
- Model loading and caching.
- Database-recorded asynchronous inference jobs.
- Docker containerization.
- Nginx frontend serving.
- GitHub Actions CI.
- Automated backend test modules.

---

## System Architecture

SatQuery AI follows a modular, layered architecture that separates the user interface, geospatial processing, AI inference, orchestration, evidence management and persistence.

```mermaid
flowchart TD

    U["User / Remote-Sensing Analyst"]

    subgraph FE["Presentation Layer"]
        UI["React + TypeScript Dashboard"]
        UP["Native Raster Upload"]
        MAP["MapLibre Spatial Visualization"]
        KG["D3 Knowledge Graph"]
        BD["Benchmark Dashboard"]
    end

    subgraph API["Application Layer"]
        FAST["FastAPI REST API"]
        AUTH["Authentication & RBAC"]
        JOB["Asynchronous Inference Jobs"]
    end

    subgraph GEO["Geospatial Data Layer"]
        ING["Raster Ingestion"]
        META["Metadata & CRS Validation"]
        PRE["Optical / SAR Preprocessing"]
        REG["Raster Alignment & Reprojection"]
    end

    subgraph AGENT["Agentic Intelligence Layer"]
        QU["Query Understanding"]
        WP["Workflow Planning"]
        MR["Model Registry"]
        EX["Specialist Execution"]
    end

    subgraph ML["Specialist Intelligence Layer"]
        RC["RemoteCLIP + Adapter"]
        TR["TinyRS VLM"]
        GD["Grounding DINO"]
        CD["Optical Change CNN"]
        DIR["Directional Change Model"]
        SAR["SAR / Multispectral CNN"]
        FUS["Optical-SAR Fusion"]
        RULE["Deterministic Geospatial Tools"]
    end

    subgraph EVI["Evidence Intelligence Layer"]
        EA["Evidence Aggregation"]
        EV["Evidence Validation"]
        CONF["Reliability & Uncertainty"]
        ANS["Answer Generation"]
        REP["Downloadable Report"]
    end

    subgraph DB["Persistence Layer"]
        SQL["SQLite / PostgreSQL"]
        ASSET["Original Raster Assets"]
        CKPT["Model Checkpoints"]
        ART["Prediction Artifacts"]
    end

    U --> UI
    UI --> UP
    UP --> FAST
    FAST --> AUTH
    AUTH --> GEO
    FAST --> JOB

    ING --> META --> PRE --> REG

    REG --> QU
    QU --> WP --> MR --> EX

    EX --> RC
    EX --> TR
    EX --> GD
    EX --> CD
    EX --> DIR
    EX --> SAR
    EX --> FUS
    EX --> RULE

    ML --> EA
    EA --> EV --> CONF --> ANS --> REP

    API --> SQL
    GEO --> ASSET
    ML --> CKPT
    EVI --> ART

    ANS --> UI
    ART --> MAP
    EA --> KG
    SQL --> BD

    classDef input fill:#E3F2FD,stroke:#1565C0,color:#102A43
    classDef agent fill:#EDE7F6,stroke:#673AB7,color:#311B92
    classDef model fill:#FFF3E0,stroke:#EF6C00,color:#5D4037
    classDef evidence fill:#E8F5E9,stroke:#2E7D32,color:#1B5E20

    class UI,UP,ING,META,PRE,REG input
    class QU,WP,MR,EX agent
    class RC,TR,GD,CD,DIR,SAR,FUS,RULE model
    class EA,EV,CONF,ANS,REP evidence
```

### Architectural Design Principles

| Principle | Implementation |
|---|---|
| Modularity | Individual services for raster processing, AI models and evidence management. |
| Extensibility | Additional analytical specialists can be integrated into the existing workflow. |
| Traceability | Input checksums, model versions and prediction artifacts are recorded. |
| Sensor awareness | Processing depends on the characteristics of optical, multispectral or SAR observations. |
| Reproducibility | Training scripts, dataset manifests and evaluation configurations are maintained. |
| Separation of concerns | Frontend, backend, analytical services and persistence operate as distinct layers. |

---

## End-to-End Workflow

```mermaid
flowchart TD

    A["Upload Earth Observation Imagery"]
    B["Enter Natural-Language Query"]
    C["Native Raster Preflight"]
    D{"Input Compatibility"}
    E["Reject Invalid Input"]
    F["Preserve Original Raster & Metadata"]
    G["Understand User Intent"]
    H["Determine Analysis Task"]
    I["Select Compatible Specialist"]
    J["Execute Model / Analytical Tool"]
    K["Generate Prediction & Spatial Evidence"]
    L["Aggregate and Validate Evidence"]
    M["Estimate Reliability"]
    N["Generate Structured Answer"]
    O["Interactive Visualization"]
    P["Persist Mission & Execution Records"]
    Q["Download Analysis Report"]

    A --> C
    B --> G
    C --> D
    D -->|Invalid| E
    D -->|Compatible| F
    F --> G
    G --> H --> I --> J
    J --> K --> L --> M --> N
    N --> O
    N --> P
    P --> Q
```

The above diagram represents the intended end-to-end analysis workflow. Validation enforcement, model dispatch consistency and reliability calibration remain subject to the release acceptance requirements described in the limitations section.

### Supported Analysis Modes

| Analysis Mode | Required Input | Primary Output |
|---|---|---|
| Single Optical Image | One optical observation | VQA, captioning, classification or grounding |
| Single Multispectral Image | Supported multiband raster | Spectral analysis or segmentation |
| Single SAR Image | Supported radar observation | Backscatter analysis or flood prediction |
| Bi-Temporal Analysis | Two compatible dated observations | Change masks and temporal interpretation |
| Optical–SAR Analysis | Optical and radar observation pair | Joint analysis and sensor comparison |
| Region Intelligence | Available regional observations | Spatial evidence and contextual relationships |

---

## AI Models and Methodologies

SatQuery AI uses a collection of pretrained models, locally adapted models, task-specific neural networks and deterministic geospatial algorithms.

Rather than relying on a single foundation model for every task, the platform implements specialist intelligence for different sensor modalities and analytical requirements.

### Model Overview

| Model / Method | Primary Task | Approach | Implementation |
|---|---|---|---|
| RemoteCLIP ViT-B/32 | Scene classification and retrieval | Remote-sensing pretrained vision-language encoder | `remoteclip.py` |
| RemoteCLIP Rank-8 Adapter | Domain adaptation | Residual adaptation over frozen embeddings | `eurosat_adaptation.py` |
| TinyRS / Qwen2-VL | Optical VQA and captioning | Pretrained remote-sensing VLM | `tinyrs.py` |
| Grounding DINO Tiny | Object grounding | Open-vocabulary object detection | `dino_grounding.py` |
| RemoteCLIP Region Retrieval | Coarse spatial grounding | Image-text similarity ranking | `optical_grounding.py` |
| Multichannel Adapters | SAR and multispectral adaptation | Lightweight encoder and residual adaptation | `domain_adaptation.py` |
| OSCD Change CNN | Binary optical change detection | Supervised change segmentation | `optical_change.py` |
| Directional Change CNN | Building gain and loss | Supervised directional segmentation | `directional_change.py` |
| Frozen ResNet-18 + Decoder | Directional temporal analysis | Transfer learning | `directional_change.py` |
| STURM SAR CNN | Radar flood segmentation | Two-channel convolutional model | `sar_flood.py` |
| STURM Multispectral CNN | Optical flood segmentation | Nine-channel convolutional model | `sar_flood.py` |
| STURM Optical–SAR Fusion | Joint flood segmentation | Learned sensor-feature fusion | `optical_sar_fusion.py` |
| Gated Residual Fusion | Adaptive multisensor fusion | Learned confidence-gated residual architecture | `optical_sar_fusion.py` |
| SAR Presence VQA Heads | Radar VQA research | Statistical or pretrained image embeddings with question features | `train_bigearthnet_sar_head.py` |
| General Multisensor VQA | Sensor-specific analytical questions | Deterministic statistics and spectral indices | `multisensor_vqa.py` |
| General Optical–SAR Analysis | Water and built-up mapping | Deterministic sensor-aware fusion | `general_optical_sar.py` |
| SAR Temporal Analysis | Backscatter change detection | Radiometric difference and threshold analysis | `sar_change.py` |

The model list includes operational inference services and experimental research implementations. Availability depends on the input product, compatible checkpoint files and configured runtime environment.

---

### 1. RemoteCLIP — Remote-Sensing Visual Representation

RemoteCLIP is a remote-sensing-oriented vision-language representation model based on contrastive image-text learning.

SatQuery AI integrates the RemoteCLIP ViT-B/32 backbone to identify semantic relationships between satellite imagery and candidate textual descriptions.

#### Working Principle

```mermaid
flowchart LR
    A["Optical Image"] --> B["RemoteCLIP Image Encoder"]
    C["Candidate Scene Descriptions"] --> D["RemoteCLIP Text Encoder"]
    B --> E["Image Embedding"]
    D --> F["Text Embeddings"]
    E --> G["Cosine Similarity"]
    F --> G
    G --> H["Ranked Scene Predictions"]
```

The visual and textual representations are projected into a shared embedding space.

Cosine similarity is calculated as:

$$
S(I,T)=
\frac{f_I(I)\cdot f_T(T)}
{\|f_I(I)\|\|f_T(T)\|}
$$

Where:

- \(I\) represents the input image.
- \(T\) represents a candidate textual description.
- \(f_I\) is the image encoder.
- \(f_T\) is the text encoder.

The description with the highest similarity is selected as the leading scene candidate.

#### Applications

- Satellite scene classification.
- Land-cover description ranking.
- Image-text retrieval.
- Coarse text-guided region retrieval.
- Remote-sensing feature extraction.

Cosine similarity is a ranking score and should not automatically be interpreted as a calibrated probability.

---

### 2. RemoteCLIP Domain Adaptation

General visual representations may not sufficiently capture domain-specific Earth observation characteristics.

SatQuery AI investigates lightweight domain adaptation by training a rank-8 residual adapter over frozen RemoteCLIP embeddings.

#### Adaptation Architecture

```mermaid
flowchart LR
    A["EuroSAT RGB Image"] --> B["Frozen RemoteCLIP Encoder"]
    B --> C["Visual Embedding"]
    C --> D["Rank-8 Residual Adapter"]
    C --> E["Residual Addition"]
    D --> E
    E --> F["Adapted Embedding"]
    F --> G["Scene Classification"]
    G --> H["Cross-Entropy Training"]
```

An adapted feature representation can be expressed as:

$$
z_{\text{adapted}} = z + A_{\theta}(z)
$$

Where:

- \(z\) is the frozen pretrained embedding.
- \(A_{\theta}\) is the trainable residual adapter.
- \(z_{\text{adapted}}\) is the task-adapted representation.

#### Implementation Characteristics

- Frozen pretrained visual backbone.
- Parameter-efficient residual adaptation.
- Controlled training, validation and test partitions.
- Cross-entropy classification objective.
- Checkpoint persistence.
- Dataset and model provenance.
- Baseline-versus-adapted model comparison.

This experiment uses residual feature adaptation. It is not presented as full-model LoRA fine-tuning.

Additional experimental adaptation architectures are available for multispectral classification, SAR classification, VQA feature alignment and grounding reranking.

---

### 3. TinyRS — Visual Question Answering and Captioning

TinyRS is a remote-sensing vision-language model built on the Qwen2-VL model family.

It is integrated into SatQuery AI for optical visual question answering and natural-language scene captioning.

#### Working Principle

```mermaid
flowchart TD
    A["Satellite Image"] --> B["Image Processor"]
    C["Natural-Language Question"] --> D["Text Tokenization"]
    B --> E["Visual Representation"]
    D --> F["Text Representation"]
    E --> G["Vision-Language Model"]
    F --> G
    G --> H["Autoregressive Answer Generation"]
    H --> I["Scene Caption / VQA Response"]
```

The model conditions language generation on both the input image and the user query.

Example questions:

- What type of land cover is visible?
- Does the image contain agricultural fields?
- Describe the geographic scene.
- Are there visible water bodies?
- What infrastructure can be identified?

The TinyRS integration primarily targets supported optical RGB representations. Native SAR and arbitrary multispectral tensors require appropriate dedicated analytical pathways.

---

### 4. Grounding DINO — Text-Guided Object Localization

Grounding DINO is an open-vocabulary object-detection model capable of locating candidate objects based on natural-language referring expressions.

SatQuery AI integrates Grounding DINO Tiny for object-sized spatial grounding.

#### Working Principle

```mermaid
flowchart LR
    A["Optical Image"] --> C["Visual Feature Extraction"]
    B["Referring Expression"] --> D["Text Feature Extraction"]
    C --> E["Cross-Modal Detection"]
    D --> E
    E --> F["Candidate Bounding Boxes"]
    F --> G["Thresholding & Deduplication"]
    G --> H["Source-Pixel Localization"]
```

#### Example Queries

| Query | Expected Output |
|---|---|
| Locate the aircraft. | Candidate aircraft bounding boxes. |
| Highlight the buildings. | Candidate built-up object regions. |
| Find the harbor on the right side. | Text-conditioned localization. |
| Identify the visible bridge. | Candidate bridge bounding box. |

Predicted regions are mapped back to original image-relative coordinates.

Detection scores and candidate boxes represent model predictions, not independently confirmed object presence.

---

### 5. RemoteCLIP-Based Region Grounding

A separate region retrieval approach divides optical imagery into overlapping candidate windows and ranks each window according to its similarity to a textual query.

The highest-ranking window is returned as a coarse spatial reference.

This approach is useful for scene-level regions that may not correspond to discrete object bounding boxes.

However, a highly ranked window does not guarantee that the requested object exists. Grounding DINO and the RemoteCLIP region retrieval service are therefore maintained as distinct localization methods.

---

### 6. Optical Bi-Temporal Change Detection

The trained optical change-detection model processes aligned observations acquired at two different times.

The objective is to identify pixels that are likely to have undergone visual or structural change.

#### Working Principle

```mermaid
flowchart TD
    A["Before Image - T1"] --> C["Raster Alignment"]
    B["After Image - T2"] --> C
    C --> D["Shared Valid-Pixel Mask"]
    D --> E["Trained Change CNN"]
    E --> F["Change Probability Map"]
    F --> G["Thresholded Change Mask"]
    G --> H["Spatial Hotspots"]
    G --> I["Change Statistics"]
    H --> J["Temporal Analysis Report"]
    I --> J
```

The binary change mask is derived from the model prediction:

$$
M_{\text{change}}(x,y)=
\begin{cases}
1, & P_{\text{change}}(x,y)\geq \tau\\
0, & P_{\text{change}}(x,y)<\tau
\end{cases}
$$

Where:

- \(P_{\text{change}}\) is the predicted change probability.
- \(\tau\) is the selected decision threshold.

The model is trained using optical temporal-image datasets such as OSCD.

The binary model identifies possible change but does not inherently establish the semantic type or direction of the change.

---

### 7. Directional and Semantic Change Intelligence

Directional change analysis aims to distinguish different types of transitions rather than treating every changed pixel as the same category.

The project includes a directional building-change implementation and a transfer-learning experiment using frozen ResNet-18 features.

#### Analytical Outputs

- Building gain regions.
- Building loss regions.
- Net building change.
- Directional segmentation overlays.
- Image-relative change localization.
- Change-based question answering.

The net change is represented as:

$$
N_{\text{net}}=N_{\text{gain}}-N_{\text{loss}}
$$

The CDVQA service combines supported trained-model outputs and deterministic transition analysis to answer temporal questions.

The individual method used for a prediction should be identified in its execution provenance.

---

### 8. SAR Image Processing and Flood Segmentation

Synthetic Aperture Radar is an active remote-sensing technology that measures microwave backscatter.

Unlike passive optical imagery, SAR observations do not depend on reflected sunlight and can provide useful information under many cloud-covered conditions.

SatQuery AI includes radar preprocessing and a dedicated CNN-based flood segmentation model.

#### Supported Processing Concepts

- VV and VH polarization handling.
- Radar backscatter representation.
- Speckle reduction.
- Lee filtering.
- Radiometric unit handling.
- Valid-pixel masking.
- Spatial alignment.
- Native radar band preservation.

#### SAR Flood Workflow

```mermaid
flowchart LR
    A["SAR VV / VH Observation"]
    B["Sensor-Specific Preprocessing"]
    C["Two-Channel CNN"]
    D["Flood Probability Map"]
    E["Flood Segmentation Mask"]
    F["Mask-Derived Spatial Answers"]

    A --> B --> C --> D --> E --> F
```

The trained flood specialist targets supported STURM-style Sentinel-1 inputs.

General SAR analysis is also available through deterministic backscatter statistics and supported question templates.

These rule-based tools are distinct from a trained general-purpose SAR vision-language model.

---

### 9. Multispectral Flood Segmentation

Multispectral imagery contains spectral bands beyond the standard red, green and blue channels.

SatQuery AI includes a trained nine-channel optical flood segmentation model for the supported STURM-Fusion Sentinel-2 product layout.

The specialist uses native multispectral bands rather than relying exclusively on browser-generated RGB previews.

Additional deterministic spectral analysis includes concepts such as:

#### Normalized Difference Vegetation Index

$$
NDVI=\frac{NIR-Red}{NIR+Red}
$$

#### Normalized Difference Water Index

$$
NDWI=\frac{Green-NIR}{Green+NIR}
$$

These indices can provide useful analytical signals when their required bands, units and sensor-product assumptions are valid.

Spectral index thresholds are not universal substitutes for trained and validated land-cover models.

---

### 10. Optical–SAR Multimodal Fusion

Optical and SAR sensors provide complementary observations of the same geographic region.

| Optical Information | SAR Information |
|---|---|
| Spectral reflectance | Microwave backscatter |
| Colour and vegetation characteristics | Surface structure and roughness |
| Visible land-cover boundaries | Radar scattering characteristics |
| Contextual scene appearance | Useful observations under many cloud conditions |

SatQuery AI investigates learned feature fusion to combine these complementary modalities.

#### Learned Fusion Architecture

```mermaid
flowchart TD

    A["Sentinel-2 Multispectral Imagery"]
    B["Sentinel-1 SAR Imagery"]

    A --> C["Optical Preprocessing"]
    B --> D["SAR Preprocessing"]

    C --> E["Optical Feature Encoder"]
    D --> F["SAR Feature Encoder"]

    E --> G["Multisensor Feature Fusion"]
    F --> G

    G --> H["Gated Residual Fusion"]
    H --> I["Joint Segmentation Prediction"]

    E --> J["Optical-Only Prediction"]
    F --> K["SAR-Only Prediction"]

    J --> L["Sensor Agreement Analysis"]
    K --> L
    I --> L

    L --> M["Fused Prediction & Spatial Evidence"]
```

The fusion research compares independent single-sensor models against a learned joint model.

A conceptual gated residual formulation is:

$$
F_{\text{joint}} =
F_{\text{optical}}+
g(F_{\text{optical}},F_{\text{SAR}})
\odot R(F_{\text{optical}},F_{\text{SAR}})
$$

Where:

- \(F_{\text{optical}}\) represents optical features.
- \(F_{\text{SAR}}\) represents radar features.
- \(g\) represents a learned gate.
- \(R\) represents a learned residual contribution.
- \(\odot\) represents element-wise multiplication.

This illustrates the residual gating principle; the precise network implementation is available in `optical_sar_fusion.py`.

#### Fusion Capabilities

- Trained flood segmentation on compatible paired products.
- Optical-only and SAR-only comparison.
- Learned feature integration.
- Sensor disagreement visualization.
- Conflict hotspot extraction.
- Cloud-occlusion robustness experiments.

#### General Sensor-Aware Analysis

A separate deterministic fusion service supports broader water and built-up mapping using spectral indices, optical statistics and radar backscatter thresholds.

Sensor profiles for Sentinel and Cartosat/RISAT-oriented workflows are available in the implementation. Operational generalization to Cartosat-2S and RISAT data has not been established through hidden evaluator testing.

---

### 11. SAR Temporal Change Analysis

SAR temporal change analysis compares compatible radar observations acquired at different times.

A backscatter difference can be expressed as:

$$
\Delta \sigma^0 =
\sigma^0_{T_2}-\sigma^0_{T_1}
$$

The service identifies regions that exceed configured change thresholds.

The result represents a potential radar backscatter change, which may arise from surface moisture, vegetation, structure, acquisition geometry or other factors.

Backscatter differences alone do not prove a particular semantic land-cover transition.

---

## Agentic AI Orchestration

The agentic intelligence layer coordinates user queries, validated observations and specialist analytical services.

The implementation uses a structured Python orchestration approach instead of unrestricted autonomous tool execution.

### Nine-Stage Pipeline

| Stage | Operation | Responsibility |
|---|---|---|
| 1 | Query Understanding | Extract intent and analytical requirements. |
| 2 | Input Validation | Inspect observation compatibility and stored metadata. |
| 3 | Workflow Selection | Determine the primary and supporting tasks. |
| 4 | Service Selection | Identify applicable specialist models and tools. |
| 5 | Workflow Execution | Execute the selected analytical pathway. |
| 6 | Evidence Aggregation | Collect predictions and supporting spatial information. |
| 7 | Evidence Validation | Inspect evidence consistency and limitations. |
| 8 | Reliability Estimation | Derive available reliability and uncertainty indicators. |
| 9 | Answer Generation | Assemble the final structured response. |

```mermaid
flowchart LR
    S1["1. Query"]
    S2["2. Validate"]
    S3["3. Plan"]
    S4["4. Select"]
    S5["5. Execute"]
    S6["6. Aggregate"]
    S7["7. Verify"]
    S8["8. Reliability"]
    S9["9. Respond"]

    S1 --> S2 --> S3 --> S4 --> S5
    S5 --> S6 --> S7 --> S8 --> S9
```

### Example Task Routing

| User Query | Input Modality | Applicable Specialist |
|---|---|---|
| Describe this satellite image. | Optical RGB | TinyRS captioning |
| What is the dominant scene category? | Optical RGB | RemoteCLIP |
| Locate the aircraft. | Optical RGB | Grounding DINO |
| Identify possible flooding. | Compatible SAR | SAR flood CNN |
| Map flooding in this multispectral image. | Compatible multispectral | Multispectral flood CNN |
| What changed between these dates? | Bi-temporal optical | Optical change model |
| Did built-up area increase? | Compatible temporal imagery | Directional change / CDVQA |
| Where did radar backscatter change? | Bi-temporal SAR | SAR change service |
| Compare water evidence from both sensors. | Optical and SAR | Cross-modal analytical service |

### Model Registry

The model registry maintains information about:

- Model identifiers and versions.
- Supported analysis tasks.
- Supported sensor modalities.
- Model availability.
- Checkpoint information.
- Performance notes.
- Analytical capabilities.

The native orchestrator performs automatic task execution. Further release work focuses on ensuring that every registry selection directly matches the actual executed handler and its recorded provenance.

---

## Geospatial Processing Pipeline

Scientific interpretation of satellite imagery requires more than conventional image preprocessing.

SatQuery AI maintains a native raster-processing pathway using Rasterio and GDAL-backed geospatial operations.

```mermaid
flowchart TD
    A["Native Raster"]
    B["File Format Inspection"]
    C["CRS & Affine Extraction"]
    D["Band and Sensor Metadata"]
    E["No-Data Handling"]
    F["Footprint Compatibility"]
    G["Raster Reprojection"]
    H["Aligned Native Windows"]
    I["Model-Specific Processing"]

    A --> B --> C --> D --> E
    E --> F --> G --> H --> I
```

### Native Metadata

The processing pipeline maintains available information such as:

- Raster width and height.
- Native band count.
- Data type.
- Coordinate reference system.
- Affine transformation.
- Pixel resolution.
- Geographic footprint.
- Acquisition timestamp.
- Sensor modality.
- No-data values.
- Source-file checksum.
- Metadata provenance.

### Geographic Area Calculation

For a valid projected raster with appropriate metric units, the physical area represented by a pixel can be calculated from its affine transformation.

$$
A_{\text{pixel}}=|ae-bd|
$$

Where \(a,b,d,e\) are affine transformation coefficients expressed in compatible metric units.

For a mask containing \(N\) valid target pixels:

$$
A_{\text{total}}=N\times A_{\text{pixel}}
$$

$$
A_{\text{ha}}=\frac{A_{\text{total}}}{10,000}
$$

$$
A_{\text{km}^2}=\frac{A_{\text{total}}}{1,000,000}
$$

Non-metric or geographic-coordinate rasters require appropriate reprojection or geodesic area calculations.

For non-georeferenced benchmark images, measurements are reported in pixel space rather than inventing physical geographic areas.

### Data Integrity

Original raster assets and visual previews are conceptually maintained as separate artifacts.

This ensures that browser display transformations do not automatically replace native sensor data required for scientific analysis.

---

## Evidence and Explainability

SatQuery AI associates analytical outputs with source observations, spatial predictions and execution provenance.

### Evidence Types

| Evidence | Description |
|---|---|
| Source observation | Original optical, multispectral or SAR raster. |
| Bounding box | Text-guided candidate localization. |
| Segmentation mask | Predicted flood, built-up or change regions. |
| Spatial hotspot | Localized region of analytical interest. |
| Temporal evidence | Dated before-and-after observations. |
| Sensor agreement | Comparison of independent optical and SAR predictions. |
| Model provenance | Actual model identifier, version and checkpoint information. |
| Execution record | Workflow stage, input description and execution status. |
| Output artifact | Persisted prediction or visualization result. |

### Evidence Knowledge Graph

```mermaid
graph LR

    R["Region"] -->|contains| O["Observation"]
    O -->|used by| M["Mission"]
    M -->|executes| P["Analytical Specialist"]
    P -->|produces| E["Evidence"]
    E -->|supports| A["Analytical Answer"]
    P -->|records| X["Execution Provenance"]
    X -->|references| C["Model Checkpoint"]
    E -->|associated with| S["Spatial Region"]
```

The knowledge graph provides an interactive representation of relationships between geographic regions, observations, analytical operations and evidence.

### Reliability and Uncertainty

The confidence service combines available signals such as:

- Model observables.
- Evidence strength.
- Input quality.
- Spatial compatibility.
- Temporal consistency.
- Sensor agreement.

The current implementation includes heuristic transformations and weighted reliability estimation.

Although confidence-related infrastructure is implemented, empirical statistical calibration remains a research and validation task. Current reliability scores must not be interpreted automatically as verified probabilities of correctness.

---

## Technology Stack

### Artificial Intelligence and Machine Learning

| Technology | Purpose |
|---|---|
| Python | Core analytical implementation |
| PyTorch | Deep learning and model training |
| Hugging Face Transformers | Vision-language and grounding model integration |
| OpenCLIP | RemoteCLIP representation learning |
| NumPy | Numerical and array-based computation |
| Pillow | Image preparation and visualization |
| PyArrow | Dataset and training-data processing |
| Convolutional Neural Networks | Segmentation and temporal change detection |
| Transfer Learning | Adaptation of pretrained representations |
| Residual Feature Adaptation | Parameter-efficient remote-sensing adaptation |

### Geospatial Engineering

| Technology | Purpose |
|---|---|
| Rasterio | Native raster ingestion and processing |
| GDAL | Underlying geospatial raster operations |
| GeoTIFF | Georeferenced raster data format |
| GeoJSON | Geographic evidence representation |
| CRS Transformations | Coordinate-system handling |
| Raster Reprojection | Spatial alignment |
| Spectral Indices | Deterministic multispectral analysis |
| SAR Backscatter Processing | Radar-specific analytical operations |

### Backend

| Technology | Purpose |
|---|---|
| FastAPI | REST API and backend services |
| Uvicorn | ASGI application server |
| Pydantic | Request and response validation |
| SQLAlchemy | Object-relational database mapping |
| SQLite | Local development database |
| PostgreSQL | Production-oriented database configuration |
| PostGIS | Spatial database deployment extension |
| ThreadPoolExecutor | Local asynchronous inference execution |

### Frontend

| Technology | Purpose |
|---|---|
| React | Interactive user interface |
| TypeScript | Type-safe frontend development |
| Vite | Frontend build tooling |
| Tailwind CSS | Responsive styling |
| MapLibre GL | Interactive geospatial visualization |
| D3.js | Knowledge graph visualization |
| Recharts | Benchmark and analytical charts |
| React Router | Application navigation |

### Deployment and Engineering

| Technology | Purpose |
|---|---|
| Docker | Containerized application environment |
| Docker Compose | Multi-container orchestration |
| Nginx | Frontend serving and reverse proxy |
| GitHub Actions | Continuous integration |
| Python unittest | Backend automated testing |
| ESLint | Frontend static analysis |
| Git | Version control |
| Railway Configuration | Alternative hosting configuration |

---

## Repository Structure

```text
SatQuery-AI/
│
├── .github/
│   └── workflows/
│       └── ci.yml
│
├── backend/
│   ├── app/
│   │   ├── api/
│   │   │   └── routes/
│   │   │       ├── auth.py
│   │   │       ├── benchmarks.py
│   │   │       ├── bitemporal.py
│   │   │       ├── jobs.py
│   │   │       ├── missions.py
│   │   │       ├── model_registry.py
│   │   │       ├── optical_sar.py
│   │   │       ├── raster_preflight.py
│   │   │       ├── regions.py
│   │   │       └── single_image.py
│   │   │
│   │   ├── core/
│   │   │   └── config.py
│   │   │
│   │   ├── db/
│   │   │   ├── models.py
│   │   │   ├── migrations.py
│   │   │   ├── session.py
│   │   │   └── sql/
│   │   │
│   │   ├── orchestration/
│   │   │   ├── orchestrator.py
│   │   │   └── workflow_planner.py
│   │   │
│   │   ├── schemas/
│   │   │
│   │   ├── services/
│   │   │   ├── adaptation_manifest.py
│   │   │   ├── adapter_registry.py
│   │   │   ├── benchmark_store.py
│   │   │   ├── cdvqa.py
│   │   │   ├── confidence.py
│   │   │   ├── correlation.py
│   │   │   ├── directional_change.py
│   │   │   ├── dino_grounding.py
│   │   │   ├── domain_adaptation.py
│   │   │   ├── eurosat_adaptation.py
│   │   │   ├── evidence.py
│   │   │   ├── general_optical_sar.py
│   │   │   ├── inference_runtime.py
│   │   │   ├── job_queue.py
│   │   │   ├── knowledge_graph.py
│   │   │   ├── multisensor_vqa.py
│   │   │   ├── native_uploads.py
│   │   │   ├── optical_change.py
│   │   │   ├── optical_grounding.py
│   │   │   ├── optical_sar_fusion.py
│   │   │   ├── query_understanding.py
│   │   │   ├── raster_ingestion.py
│   │   │   ├── raster_pairs.py
│   │   │   ├── remoteclip.py
│   │   │   ├── sar_change.py
│   │   │   ├── sar_flood.py
│   │   │   ├── sar_preprocessing.py
│   │   │   ├── tinyrs.py
│   │   │   └── ...
│   │   │
│   │   ├── demo_data/
│   │   ├── static/
│   │   └── main.py
│   │
│   ├── scripts/
│   │   ├── evaluate_benchmarks.py
│   │   ├── evaluate_cdvqa_building.py
│   │   ├── evaluate_grounding_pilot.py
│   │   ├── evaluate_rsvqa.py
│   │   ├── prepare_bigearthnet_sar.py
│   │   ├── prepare_rsvqa_test.py
│   │   ├── train_bigearthnet_sar_head.py
│   │   ├── train_directional_change.py
│   │   ├── train_oscd_change.py
│   │   ├── train_rsvqa_head.py
│   │   ├── train_sturm_fusion.py
│   │   └── ...
│   │
│   ├── tests/
│   ├── requirements.txt
│   ├── requirements-ml.txt
│   └── seed.py
│
├── frontend/
│   ├── public/
│   ├── src/
│   │   ├── api/
│   │   ├── components/
│   │   ├── features/
│   │   │   ├── benchmark/
│   │   │   ├── correlation/
│   │   │   ├── dashboard/
│   │   │   ├── knowledge-graph/
│   │   │   ├── mission-history/
│   │   │   ├── model-registry/
│   │   │   ├── new-analysis/
│   │   │   ├── region-intelligence/
│   │   │   ├── results-evidence/
│   │   │   ├── upload-analysis/
│   │   │   └── workspace/
│   │   ├── hooks/
│   │   ├── layout/
│   │   └── App.tsx
│   │
│   ├── nginx.conf
│   ├── package.json
│   └── vite.config.ts
│
├── docs/
│   └── implementation-matrix.md
│
├── data/                       # Local, Git-ignored assets
│   ├── checkpoints/             # Model weights and adapters
│   ├── benchmarks/              # Downloaded datasets and results
│   └── samples/                 # Local raster samples
│
├── Dockerfile.backend
├── Dockerfile.frontend
├── docker-compose.yml
├── railway.json
├── TODO.md
└── README.md
```

The `data/` directory contains locally managed model weights, datasets and experimental artifacts. Its contents are not included automatically when cloning the repository.

---

## Datasets and Training Resources

SatQuery AI integrates publicly available remote-sensing research datasets for domain adaptation, model development and experimental evaluation.

| Dataset | Modality | Research Application |
|---|---|---|
| EuroSAT RGB | Optical | Remote-sensing scene classification and adaptation |
| BigEarthNet.txt | Multispectral / SAR | Image-text learning and SAR VQA research |
| RSVQA | Optical | Visual question answering |
| VRSBench | Optical | VQA, captioning and grounding evaluation |
| OSCD | Bi-temporal optical | Binary change detection |
| SECOND | Bi-temporal optical | Directional and semantic change analysis |
| CDVQA | Bi-temporal optical | Change-based visual question answering |
| STURM-Fusion | Optical and SAR | Flood segmentation and multisensor fusion |
| Sentinel-1 observations | SAR | Radar preprocessing and analysis |
| Sentinel-2 observations | Multispectral | Optical and spectral analysis |

### Official Dataset Resources

- [EuroSAT](https://github.com/phelber/EuroSAT)
- [BigEarthNet.txt](https://txt.bigearth.net/)
- [BigEarthNet.txt Hugging Face Dataset](https://huggingface.co/datasets/BIFOLD-BigEarthNetv2-0/BigEarthNet.txt)
- [RSVQA](https://rsvqa.sylvainlobry.com/)
- [VRSBench](https://github.com/lx709/VRSBench)
- [OSCD](https://rcdaudt.github.io/oscd/)
- [CDVQA](https://github.com/YZHJessica/CDVQA)
- [STURM-Fusion](https://huggingface.co/datasets/taylor-millin-reade/STURM-fusion-24)
- [Copernicus Data Space Ecosystem](https://dataspace.copernicus.eu/)

### Dataset Management Principles

- Preserve original dataset provenance.
- Record dataset revisions where available.
- Maintain training, validation and test assignments.
- Avoid using test data for model fitting.
- Record model-selection procedures.
- Use scene-grouped or event-grouped partitions where applicable.
- Preserve source-file checksums.
- Respect individual dataset licensing and redistribution conditions.
- Distinguish project-defined subsets from complete official benchmarks.

---

## Experimental Results

This section summarizes documented project experiments.

Unless otherwise stated, the reported results represent limited pilot studies or project-specific evaluation configurations, not full official benchmark rankings.

Detailed experiment descriptions, dataset provenance, reproduction commands and limitations are maintained in:

[Implementation Matrix](docs/implementation-matrix.md) | [Development Checklist](TODO.md)

### 1. RemoteCLIP Domain Adaptation — EuroSAT

A rank-8 residual adapter was trained over frozen RemoteCLIP representations.

The documented experiment used a 60-image held-out EuroSAT test subset.

| Model | Correct Predictions | Test Accuracy |
|---|---:|---:|
| General-purpose CLIP ViT-B/32 | 24 / 60 | 40.0% |
| RemoteCLIP ViT-B/32 | 20 / 60 | 33.3% |
| RemoteCLIP + Rank-8 Adapter | 34 / 60 | **56.7%** |

**Observed improvement over RemoteCLIP: approximately 23.3 percentage points.**

The experiment demonstrates that targeted feature adaptation can improve task-specific scene classification within the evaluated subset.

```text
General CLIP          ████████             40.0%
RemoteCLIP            ███████              33.3%
Adapted RemoteCLIP    ███████████          56.7%
```

These results do not establish performance across the complete EuroSAT dataset.

### 2. Text-Guided Grounding — VRSBench Pilot

| Model | Mean IoU | Predictions with IoU ≥ 0.50 |
|---|---:|---:|
| RemoteCLIP Window Retrieval | 0.097 | 0 / 8 |
| Grounding DINO Tiny | **0.289** | **3 / 8** |

Grounding DINO produced improved localization compared with coarse RemoteCLIP window retrieval on the eight-image validation pilot.

The evaluation remains limited in sample size and does not represent an official full VRSBench score.

### 3. Optical Change Detection — OSCD

| Method | Change IoU | Change F1 |
|---|---:|---:|
| RGB Difference Baseline | 0.149 | 0.260 |
| Trained Optical Change CNN | **0.199** | **0.331** |

The trained model improved over the documented RGB-difference comparator on ten published OSCD RGB test pairs.

The absolute performance indicates that further model development is required to reduce missed changes and false-positive detections.

### 4. Directional Building Change Analysis

| Model | Building Gain IoU | Building Loss IoU | Macro IoU |
|---|---:|---:|---:|
| Directional Pixel CNN | 0.201 | 0.136 | 0.169 |
| Frozen ResNet-18 + Directional Decoder | **0.281** | **0.174** | **0.228** |

The transfer-learning experiment improved directional segmentation on the documented 12-pair SECOND evaluation selection.

### 5. CDVQA Building-Direction Pilot

| Method | Test Selection | Test2 Selection |
|---|---:|---:|
| Always-No Control | 50% | 50% |
| Directional Pixel CNN | 50% | 50% |
| ResNet-18 Directional Model | **75%** | **75%** |

Each evaluation selection contained 12 building-direction questions.

The improved experiment reused previously examined selections. These results should therefore be treated as exploratory comparisons rather than independent final generalization evidence.

### 6. SAR Presence VQA Research

| Experiment | Image + Question | Question-Only Control |
|---|---:|---:|
| SAR Statistical Features | 66.7% | 71.8% |
| Sentinel-1 MoCo Encoder Features | 61.5% | 69.2% |

The image-conditioned models did not outperform their respective question-only controls.

This result identifies an important research challenge involving visual-language alignment, language priors and radar representation quality.

The weaker general SAR VQA research checkpoints are not presented as validated operational models.

### 7. Optical–SAR Fusion — STURM-Fusion

#### Initial Fusion Ablation

| Model | Flood IoU | Flood F1 |
|---|---:|---:|
| Sentinel-2 Optical Only | **0.503** | **0.669** |
| Sentinel-1 SAR Only | 0.217 | 0.357 |
| Initial Optical–SAR Fusion | 0.331 | 0.497 |

The initial fusion experiment demonstrated learned multisensor integration but performed below the optical-only model on the documented held-out flood event.

#### Gated Residual Fusion Experiment

| Method | Reported Flood IoU |
|---|---:|
| Initial Fusion | 0.331 |
| Gated Residual Fusion | **0.426** |
| Optical-Only Reference | 0.503 |

**Reported relative improvement over the initial fusion baseline:**

$$
\frac{0.426-0.331}{0.331}\times100
\approx28.7\%
$$

```text
SAR Only              ████                  0.217
Initial Fusion        ███████               0.331
Gated Fusion          █████████             0.426
Optical Only          ██████████            0.503
```

The gated model improves upon the earlier fusion architecture, while the optical-only reference remains stronger under the documented standard evaluation conditions.

#### Cloud-Occlusion Experiment

| Model | Reported IoU under 40% Optical Occlusion |
|---|---:|
| Optical Only | 0.324 |
| Gated Optical–SAR Fusion | **0.335** |

The reported result suggests potential complementary radar utility under degraded optical conditions.

Further evaluation on independent flood events and genuine cloud-obscured observations is required.

The updated gated fusion metrics are recorded in the project development documentation. The associated local checkpoint and raw evaluation artifacts must be available to reproduce them.

### 8. Evaluation Metrics

#### Classification Accuracy

$$
Accuracy=\frac{Correct\ Predictions}{Total\ Predictions}
$$

#### Intersection over Union

$$
IoU=\frac{TP}{TP+FP+FN}
$$

#### F1-Score

$$
F1=\frac{2TP}{2TP+FP+FN}
$$

#### Additional Evaluation Measures

- Exact-match VQA accuracy.
- Category-wise question-answering accuracy.
- Grounding IoU.
- Caption token-overlap metrics.
- Directional change IoU.
- Single-sensor versus fused-model comparisons.
- Task-routing accuracy.
- Execution latency.
- Confidence reliability measurements.

The benchmark infrastructure is extensible, but official full-split evaluation and empirical confidence calibration remain subject to further validation.

---

## Installation and Setup

### Prerequisites

Ensure the following tools are available:

| Requirement | Recommended Environment |
|---|---|
| Python | 3.10 or compatible newer version |
| Node.js | 20 or later compatible version |
| npm | Included with Node.js |
| Git | For repository cloning |
| Docker | Optional containerized deployment |
| Docker Compose | Required for Compose deployment |
| GPU | Optional; CUDA-compatible GPU recommended for larger inference workloads |

Hardware requirements depend on the selected model checkpoints, image dimensions and analysis tasks.

CPU execution is possible for supported workflows, although larger vision-language models may require substantial memory and inference time.

---

### Step 1 — Clone the Repository

```bash
git clone https://github.com/sabarivasan-M/SatQuery-AI.git

cd SatQuery-AI
```

### Step 2 — Configure the Backend

```bash
cd backend

python -m venv .venv
```

Activate the virtual environment.

**Windows PowerShell:**

```powershell
.\.venv\Scripts\Activate.ps1
```

**Linux / macOS:**

```bash
source .venv/bin/activate
```

Install the Python dependencies:

```bash
python -m pip install --upgrade pip

pip install -r requirements-ml.txt
```

For the backend test suite, also install HTTPX:

```bash
pip install httpx
```

For PostgreSQL deployment, install the required database driver:

```bash
pip install "psycopg[binary]>=3.2,<4"
```

The additional HTTPX and PostgreSQL driver installation commands address dependencies that may not yet be included in the committed requirements files.

### Step 3 — Initialize the Database

From the `backend/` directory:

```bash
python seed.py
```

This initializes the development database and seeds available model registry information, demonstration regions, observations and sample missions.

Bundled demonstration imagery is intended for illustrating the application workflow and must not be treated as independent scientific validation.

### Step 4 — Start the Backend

```bash
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

Backend services:

| Service | Local URL |
|---|---|
| REST API | http://localhost:8000 |
| Swagger UI | http://localhost:8000/docs |
| ReDoc | http://localhost:8000/redoc |
| Health Check | http://localhost:8000/api/health |

### Step 5 — Configure the Frontend

Open a separate terminal from the repository root:

```bash
cd frontend

npm ci

npm run dev
```

Open the frontend at:

```text
http://localhost:5173
```

### Step 6 — Configure the Model Checkpoints

Before executing trained-model inference, prepare the required model checkpoints under the repository's local `data/checkpoints/` directory.

See the next section for the expected checkpoint layout.

A successful application startup does not establish that all trained models are available.

---

## Environment Configuration

SatQuery AI supports environment-driven application configuration.

| Variable | Description |
|---|---|
| `SATQUERY_ENV` | Application environment identifier |
| `SATQUERY_DEVICE` | Inference device: `auto`, `cpu` or `cuda` |
| `SATQUERY_DATABASE_URL` | SQLAlchemy database connection URL |
| `SATQUERY_DATA_DIR` | Local dataset and experiment directory |
| `SATQUERY_CHECKPOINTS_DIR` | Model checkpoint directory |
| `SATQUERY_UPLOAD_DIR` | Native raster and artifact storage |
| `SATQUERY_CORS_ORIGINS` | Comma-separated permitted frontend origins |
| `SATQUERY_AUTH_REQUIRED` | Enables mandatory API authentication |
| `SATQUERY_SECRET_KEY` | Authentication token signing secret |
| `SATQUERY_INFERENCE_WORKERS` | Local inference worker count |
| `VITE_API_BASE` | Frontend API base URL |

Example local development configuration using PowerShell:

```powershell
$env:SATQUERY_ENV = "development"
$env:SATQUERY_DEVICE = "cpu"
$env:SATQUERY_AUTH_REQUIRED = "false"
$env:SATQUERY_CORS_ORIGINS = "http://localhost:5173"
```

Example local development configuration using Bash:

```bash
export SATQUERY_ENV=development
export SATQUERY_DEVICE=cpu
export SATQUERY_AUTH_REQUIRED=false
export SATQUERY_CORS_ORIGINS=http://localhost:5173
```

The authentication-disabled configuration is intended only for trusted local development.

For production, configure mandatory authentication, a securely generated signing secret, restricted origins and protected database credentials.

---

## Model Checkpoint Configuration

Large pretrained model weights, locally trained checkpoints and dataset archives are excluded from Git version control.

The required checkpoints depend on the analytical tasks being executed.

### Expected Directory Structure

```text
data/
└── checkpoints/
    │
    ├── RemoteCLIP-ViT-B-32.pt
    │
    ├── eurosat-remoteclip-comparison-seed42/
    │   └── adapter.pt
    │
    ├── tinyrs/
    │   ├── config.json
    │   ├── model weights
    │   ├── tokenizer files
    │   └── processor configuration
    │
    ├── grounding-dino-tiny/
    │   ├── config.json
    │   ├── model weights
    │   └── processor configuration
    │
    ├── oscd-change-cnn-seed42/
    │   └── model.pt
    │
    ├── second-building-direction-seed42/
    │   └── model.pt
    │
    ├── second-building-resnet18-seed42/
    │   └── model.pt
    │
    ├── sturm-sar-cnn-seed42/
    │   └── model.pt
    │
    ├── sturm-multispectral-cnn-seed42/
    │   └── model.pt
    │
    ├── sturm-fusion-cnn-seed42/
    │   └── model.pt
    │
    └── sturm-fusion-gated-seed42/
        └── model.pt
```

The descriptive entries such as `model weights` and `tokenizer files` represent files provided by the corresponding upstream model repositories, rather than literal filenames.

### Pretrained Model Resources

| Model | Official Resource |
|---|---|
| RemoteCLIP | [GitHub](https://github.com/ChenDelong1999/RemoteCLIP) / [Hugging Face](https://huggingface.co/chendelong/RemoteCLIP) |
| TinyRS | [Hugging Face](https://huggingface.co/aybora/Qwen2-VL-TinyRS) |
| Grounding DINO Tiny | [Hugging Face](https://huggingface.co/IDEA-Research/grounding-dino-tiny) |
| Sentinel-1 MoCo Encoder | [Hugging Face](https://huggingface.co/torchgeo/resnet50_sentinel1_all_moco) |
| ResNet-18 | [Torchvision](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html) |

Use the model revisions and expected integrity information documented in `docs/implementation-matrix.md` and the corresponding loader implementations.

Locally trained checkpoints must be obtained from authorized experiment artifacts or reproduced using the project training scripts.

Not all trained weights are distributed as part of this repository.

### Training and Reproduction

From the `backend/` directory, example experiment entry points include:

```bash
python -m scripts.train_oscd_change --help

python -m scripts.train_directional_change --help

python -m scripts.train_sturm_fusion --help

python -m scripts.train_bigearthnet_sar_head --help

python -m scripts.train_rsvqa_head --help
```

These scripts require the corresponding datasets, model assets and compatible runtime environment.

Refer to the implementation matrix for the documented dataset layout and experiment-specific reproduction commands.

---

## Application Usage

### Workflow 1 — Optical Single-Image Analysis

1. Open the application dashboard.
2. Navigate to the image upload interface.
3. Select single-image analysis.
4. Upload a compatible optical GeoTIFF.
5. Provide sensor metadata where required.
6. Enter a natural-language query.
7. Validate and prepare the raster.
8. Execute the native analysis workflow or an applicable specialist.
9. Inspect the generated answer, evidence and execution records.

Example queries:

```text
Describe the land-cover characteristics of this scene.

Does this image contain agricultural fields?

Locate the visible aircraft.

Identify the dominant scene category.
```

### Workflow 2 — Bi-Temporal Change Analysis

1. Select bi-temporal analysis.
2. Upload the before and after observations.
3. Provide the actual acquisition timestamps.
4. Perform spatial compatibility validation.
5. Execute an appropriate change-analysis specialist.
6. Inspect the change mask and temporal statistics.

Example queries:

```text
What changed between these two observations?

Where are the largest concentrations of change?

Did the built-up area increase?

What fraction of the shared valid pixels was flagged as changed?
```

### Workflow 3 — Optical–SAR Analysis

1. Select optical–SAR analysis.
2. Upload the optical or multispectral raster.
3. Upload the corresponding SAR raster.
4. Declare the supported sensor modalities.
5. Validate spatial alignment and overlap.
6. Execute the applicable fusion or sensor-comparison workflow.
7. Inspect fused predictions and sensor disagreement evidence.

Example queries:

```text
Compare possible water regions identified by both sensors.

Map potential flooding using the optical and SAR observations.

Identify areas where the sensor predictions disagree.
```

For trained STURM fusion, use compatible sensor products and the corresponding specialist checkpoint configuration.

### Workflow 4 — Evidence and Reporting

After executing a mission, users can inspect:

- Source observations and metadata.
- Generated predictions.
- Spatial overlays.
- Model execution stages.
- Evidence validation.
- Reliability information.
- Knowledge graph relationships.
- Downloadable analysis reports.

---

## API Reference

The backend provides RESTful endpoints for mission management, geospatial validation, specialist inference, benchmarking and reporting.

Interactive API documentation is available at:

```text
http://localhost:8000/docs
```

### Core Analysis Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/api/health` | Application health status |
| POST | `/api/understand-query` | Natural-language query interpretation |
| POST | `/api/validate-inputs` | Observation compatibility validation |
| POST | `/api/analyze` | Execute a region-based analysis |
| POST | `/api/upload-and-analyze` | Legacy prototype upload workflow |
| POST | `/api/rasters/preflight` | Native raster preflight and preparation |
| POST | `/api/rasters/sar-preprocess` | SAR preprocessing |
| POST | `/api/missions/{id}/run-orchestrator` | Execute the native agentic workflow |
| POST | `/api/missions/{id}/single-image-inference` | Execute a single-image specialist |
| POST | `/api/missions/{id}/bitemporal-inference` | Execute temporal inference |
| POST | `/api/missions/{id}/optical-sar-inference` | Execute cross-modal inference |

### Mission and Evidence Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/api/missions` | Retrieve mission records |
| GET | `/api/missions/{id}` | Retrieve mission details |
| PATCH | `/api/missions/{id}/feedback` | Update mission feedback |
| GET | `/api/evidence/{id}` | Retrieve associated evidence |
| GET | `/api/knowledge-graph/{id}` | Retrieve evidence knowledge graph |
| POST | `/api/report/{id}` | Generate downloadable report |
| GET | `/api/models` | Retrieve model registry information |
| GET | `/api/regions` | Retrieve available regions |

### Authentication Endpoints

| Method | Endpoint | Description |
|---|---|---|
| POST | `/api/auth/register` | Register a user |
| POST | `/api/auth/login` | Authenticate a user |
| GET | `/api/auth/me` | Retrieve current user information |

### Benchmark Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/api/benchmarks` | Retrieve recorded evaluations |
| POST | `/api/benchmarks/sync` | Import available local reports |
| POST | `/api/benchmarks/run-system` | Execute the development system benchmark |
| GET | `/api/rasters/benchmark-samples` | List available benchmark imagery |

### Example — Native Raster Preflight

```bash
curl -X POST http://localhost:8000/api/rasters/preflight \
  -F "primary=@sample.tif" \
  -F "mode=single_image" \
  -F "primary_modality=optical" \
  -F "prepare_query=Describe this satellite image."
```

Use the returned mission identifier to invoke a compatible inference endpoint.

### Example — Agentic Analysis

```bash
curl -X POST \
  http://localhost:8000/api/missions/MISSION_ID/run-orchestrator
```

### Example — Optical VQA

```bash
curl -X POST \
  http://localhost:8000/api/missions/MISSION_ID/single-image-inference \
  -H "Content-Type: application/json" \
  -d '{"task":"vqa"}'
```

### Example — Optical–SAR Flood Fusion

```bash
curl -X POST \
  http://localhost:8000/api/missions/MISSION_ID/optical-sar-inference \
  -H "Content-Type: application/json" \
  -d '{"mode":"flood_fusion","sensor_profile":"sentinel"}'
```

Replace `MISSION_ID` with the identifier of a compatible prepared mission.

If authentication is enabled, include a valid bearer token:

```text
Authorization: Bearer YOUR_ACCESS_TOKEN
```

Refer to Swagger UI for the complete request schemas and supported parameters.

---

## Database Architecture

The persistence layer stores mission metadata, source raster information, analytical results, execution histories and benchmark records.

### Core Entities

| Entity | Purpose |
|---|---|
| Mission | Analysis request and result |
| Observation | Source observation information |
| UploadedRegion | Persistent uploaded-region metadata |
| RasterAsset | Native raster storage and provenance |
| ExecutionStep | Individual workflow stage |
| ModelExecution | Model-specific execution information |
| OutputArtifact | Persisted prediction output |
| Evidence | Supporting analytical information |
| ModelRegistryEntry | Specialist model configuration |
| BenchmarkRun | Recorded evaluation results |
| User | Authentication and user details |
| MissionOwnership | Resource ownership association |
| InferenceJob | Asynchronous inference state |
| ExternalObservation | Associated contextual observations |

### Conceptual Entity Relationships

```mermaid
erDiagram

    USER ||--o{ MISSION_OWNERSHIP : owns
    MISSION ||--o| MISSION_OWNERSHIP : associated_with
    MISSION ||--o{ RASTER_ASSET : contains
    MISSION ||--o{ EXECUTION_STEP : executes
    MISSION ||--o{ EVIDENCE : produces
    MISSION ||--o{ INFERENCE_JOB : schedules

    EXECUTION_STEP ||--o{ MODEL_EXECUTION : records
    EXECUTION_STEP ||--o{ OUTPUT_ARTIFACT : generates
```

The diagram represents the principal conceptual relationships. Exact database fields and constraints are defined in `backend/app/db/models.py`.

SQLite is used for local development. PostgreSQL/PostGIS configuration is included for deployment-oriented environments.

---

## Security and Reliability

The project incorporates security and reliability infrastructure appropriate for further production development.

### Implemented Mechanisms

- Password hashing.
- Signed bearer authentication tokens.
- Token expiration handling.
- Role-based access-control middleware.
- Mission ownership data models.
- Audit logging.
- Raster upload validation.
- Source-file checksum verification.
- Environment-based configuration.
- Model checkpoint loading safeguards.
- Per-mission inference concurrency controls.
- Database-recorded asynchronous inference jobs.

### Supported User Roles

| Role | Intended Responsibility |
|---|---|
| Admin | Administrative operations and system management |
| Analyst | Analysis execution and mission management |
| Viewer | Read-oriented access |

### Production Security Requirements

Before exposing the application to untrusted users:

- Enable mandatory authentication.
- Replace all development secrets.
- Configure secure database credentials.
- Enforce resource ownership on every relevant endpoint.
- Protect native raster and prediction artifact access.
- Configure appropriate request and storage limits.
- Enable HTTPS through the deployment environment.
- Verify authorization using multiple independent user accounts.
- Establish inference-job recovery and failure policies.

Authentication and authorization infrastructure is implemented, but comprehensive production security acceptance remains pending.

---

## Testing and Verification

The repository includes automated backend tests covering geospatial ingestion, persistence, model adaptation, specialist inference, orchestration, evidence, benchmarks and production-oriented features.

### Backend Tests

From the `backend/` directory:

```bash
pip install -r requirements-ml.txt

pip install httpx

python -m unittest discover -s tests -v
```

### Frontend Verification

From the `frontend/` directory:

```bash
npm ci

npm run lint

npm run build
```

### Benchmark Execution

From the `backend/` directory:

```bash
python -m scripts.evaluate_benchmarks --help
```

Development system benchmark:

```bash
python -m scripts.evaluate_benchmarks \
  --benchmark system \
  --save-db
```

RSVQA evaluation:

```bash
python -m scripts.evaluate_benchmarks \
  --benchmark rsvqa_lr \
  --max-samples 100
```

VRSBench evaluation:

```bash
python -m scripts.evaluate_benchmarks \
  --benchmark vrsbench \
  --max-samples 100
```

CDVQA evaluation:

```bash
python -m scripts.evaluate_benchmarks \
  --benchmark cdvqa
```

The above evaluation commands require compatible local datasets, manifests and model checkpoints.

Limited sample executions are development evaluations, not full official benchmark results.

### Verification Status

| Component | Status |
|---|---|
| Frontend linting | Verified in GitHub Actions |
| Frontend production build | Verified in GitHub Actions |
| Backend automated test infrastructure | Implemented |
| Phase-specific backend tests | Implemented |
| Model integration smoke tests | Documented for supported workflows |
| Backend CI | Dependency correction and successful rerun required |
| PostgreSQL integration | Further deployment verification required |
| Full official benchmarks | Further evaluation required |
| Hidden ISRO/SAC evaluation | Awaiting evaluator-provided data |

The live CI badge at the top of this README reflects the current GitHub Actions status.

Do not interpret the presence of automated tests as proof that every test is passing or that every AI model has been independently validated.

---

## Deployment

SatQuery AI includes Docker-based deployment configuration for the frontend, backend and PostgreSQL/PostGIS database.

### Container Architecture

```mermaid
flowchart TD

    U["User Browser"]

    subgraph DOCKER["Docker Compose Environment"]

        F["Frontend Container<br/>React + Nginx"]
        B["Backend Container<br/>FastAPI + PyTorch"]
        DB["Database Container<br/>PostgreSQL + PostGIS"]
        V["Mounted Data Directory<br/>Models + Raster Assets"]

        F --> B
        B --> DB
        B --> V

    end

    U --> F
```

### Docker Compose Setup

Before building the containers:

1. Ensure Docker and Docker Compose are installed.
2. Prepare the required local `data/checkpoints/` assets.
3. Add the required PostgreSQL driver to the backend dependency configuration.
4. Configure a strong authentication secret.
5. Replace development database credentials for non-local deployments.

Start the configured services:

```bash
docker compose up --build
```

Inspect container status:

```bash
docker compose ps
```

View backend logs:

```bash
docker compose logs -f backend
```

Stop the containers:

```bash
docker compose down
```

### Configured Services

| Service | Configured Port |
|---|---|
| Frontend | 80 |
| Backend | 8000 |
| PostgreSQL | Internal database service |

Docker configuration is included in the repository. A clean-environment production deployment must be verified before claiming production readiness.

---

## Applications and Use Cases

SatQuery AI is designed as a generalizable research-oriented geospatial intelligence platform with potential applications across several domains.

| Application | Potential Use |
|---|---|
| Disaster Management | Flood extent analysis and sensor-based damage assessment support |
| Urban Planning | Built-up area monitoring and infrastructure change analysis |
| Agriculture | Agricultural scene interpretation and vegetation analysis |
| Environmental Monitoring | Land-cover and water-region observation |
| Water Resource Management | Surface-water and wetland monitoring |
| Infrastructure Development | Temporal assessment of construction activity |
| Climate Research | Multitemporal Earth observation analysis |
| Geospatial Education | Interactive satellite-image interpretation |
| Remote-Sensing Research | Model adaptation, fusion experiments and benchmark evaluation |
| Earth Observation Decision Support | Evidence-linked analytical workflows |

The system is intended to support research and analytical decision-making. Its predictions are not independently certified for operational emergency response or other high-stakes applications.

---

## Technical Contributions

The project's principal engineering and experimental contributions include:

### 1. Unified Multimodal Geospatial Architecture

Integration of optical, multispectral, radar and temporal analysis workflows within one extensible application.

### 2. Parameter-Efficient Remote-Sensing Adaptation

Investigation of lightweight residual feature adaptation using frozen RemoteCLIP representations.

### 3. Specialist-Based Agentic Analysis

Integration of query understanding, modality-aware task planning and multiple analytical specialists through a structured nine-stage pipeline.

### 4. Optical–SAR Gated Residual Fusion

Development and investigation of learned fusion architectures that attempt to exploit complementary optical and radar information.

### 5. Sensor Disagreement Intelligence

Comparison of independent sensor predictions to identify agreement, disagreement and potentially conflicting spatial evidence.

### 6. Evidence-Linked Model Execution

Association of source imagery, model versions, checkpoint fingerprints, output artifacts and analytical results.

### 7. Reproducible Experimental Infrastructure

Maintenance of dataset preparation, training scripts, benchmark evaluation services and documented baseline comparisons.

### 8. Full-Stack Geospatial Visualization

Integration of machine learning outputs with interactive maps, spatial overlays, mission histories and knowledge graphs.

These are project-level technical contributions. Claims of research novelty relative to prior literature require a separate systematic comparison.

---

## Development Roadmap

The development of SatQuery AI follows ten engineering phases.

| Phase | Development Area | Current State |
|---|---|---|
| 1 | Native raster ingestion and geospatial processing | Advanced implementation |
| 2 | Database and persistent storage | Advanced implementation |
| 3 | Remote-sensing model adaptation | Implemented with further research validation |
| 4 | Single-image intelligence | Implemented with modality limitations |
| 5 | Bi-temporal change intelligence | Implemented with further semantic validation |
| 6 | Optical–SAR multimodal fusion | Implemented and experimentally evaluated |
| 7 | Dynamic agentic orchestration | Native pipeline implemented |
| 8 | Evidence and confidence | Implemented; empirical calibration pending |
| 9 | Benchmark evaluation | Evaluation infrastructure and pilot studies |
| 10 | Production engineering and deployment | Infrastructure implemented; release verification pending |

Detailed implementation and acceptance information is maintained in:

- [Implementation Matrix](docs/implementation-matrix.md)
- [Phase-Wise Development Checklist](TODO.md)
- [GitHub Actions](https://github.com/sabarivasan-M/SatQuery-AI/actions)

---

## Current Limitations

SatQuery AI remains an actively developed engineering and research project.

The following limitations are documented to ensure transparent interpretation of the system:

1. Several model evaluations use limited project-defined subsets rather than complete official benchmark splits.
2. Model checkpoints and large experiment artifacts are managed outside the committed Git repository.
3. General SAR and multispectral VQA include deterministic analytical methods rather than a universally trained multisensor foundation model.
4. Some semantic change interpretations combine trained predictions with rule-based analysis.
5. Optical–SAR fusion does not consistently outperform optical-only inference under all evaluated conditions.
6. Sentinel-trained specialist models have not been independently validated for unrestricted Cartosat-2S or RISAT inference.
7. Confidence estimation includes heuristic reliability transformations that require empirical calibration.
8. The model registry and actual executable dispatch require further consistency validation.
9. Some legacy demonstration workflows use synthetic imagery and prototype analytical methods.
10. The current local asynchronous execution mechanism requires additional restart-recovery validation.
11. Comprehensive resource-level authorization and production security testing remain necessary.
12. Full official benchmark execution and hidden evaluator testing are pending.
13. Backend dependency and clean-environment deployment verification remain release acceptance requirements.

These limitations provide a foundation for continued research, experimentation and engineering improvements.

---

## Future Scope

Potential future enhancements include:

### Artificial Intelligence

- Larger-scale remote-sensing VLM adaptation.
- Improved SAR image-language representation learning.
- More robust semantic change segmentation.
- Advanced cross-modal attention architectures.
- Quality-aware multisensor fusion.
- Vision-language grounding specialized for satellite imagery.
- Uncertainty-aware prediction and abstention.

### Geospatial Intelligence

- Wider satellite sensor-product compatibility.
- Large-area tiled inference.
- Cloud-aware optical processing.
- Improved physical registration-quality assessment.
- Extended spatial and temporal reasoning.
- Additional geospatial data-source integrations.

### Research and Evaluation

- Full prescribed benchmark evaluation.
- Independent multisensor ablation studies.
- Geographic domain-shift evaluation.
- Task-specific confidence calibration.
- Model efficiency and latency benchmarking.
- Reproducible public experiment artifact distribution.

### Production Engineering

- Verified GPU inference deployment.
- Restart-resilient distributed job processing.
- Comprehensive resource ownership enforcement.
- Monitoring and model observability.
- Cloud-native raster storage.
- Automated frontend end-to-end testing.
- Scalable deployment configurations.

---

## Contributing

Contributions, technical discussions and research improvements are welcome.

Potential contribution areas include remote-sensing model development, geospatial algorithms, multimodal learning, benchmark evaluation, frontend visualization and production engineering.

### Contribution Workflow

1. Fork the repository.
2. Create a dedicated feature branch.
3. Implement and document the proposed improvement.
4. Execute relevant tests.
5. Commit the changes.
6. Submit a pull request describing the implementation and verification results.

Example:

```bash
git checkout -b feature/improve-model-inference

git add .

git commit -m "Improve remote-sensing model inference"

git push origin feature/improve-model-inference
```

Contributions involving AI models or benchmark results should include clear model provenance, dataset information, evaluation methodology and known limitations.

---

## References and Acknowledgements

SatQuery AI builds upon publicly available research, datasets, pretrained models and open-source software.

### Research Models

- [RemoteCLIP — A Vision Language Foundation Model for Remote Sensing](https://github.com/ChenDelong1999/RemoteCLIP)
- [TinyRS — Remote-Sensing Vision-Language Model](https://huggingface.co/aybora/Qwen2-VL-TinyRS)
- [Qwen2-VL](https://github.com/QwenLM/Qwen2-VL)
- [Grounding DINO](https://github.com/IDEA-Research/GroundingDINO)
- [OpenCLIP](https://github.com/mlfoundations/open_clip)
- [TorchGeo](https://github.com/microsoft/torchgeo)
- [Torchvision ResNet Models](https://docs.pytorch.org/vision/stable/models.html)

### Research Datasets

- [EuroSAT](https://github.com/phelber/EuroSAT)
- [BigEarthNet.txt](https://txt.bigearth.net/)
- [RSVQA](https://rsvqa.sylvainlobry.com/)
- [VRSBench](https://github.com/lx709/VRSBench)
- [Onera Satellite Change Detection](https://rcdaudt.github.io/oscd/)
- [CDVQA](https://github.com/YZHJessica/CDVQA)
- [PerASCD](https://github.com/SathShen/PerASCD)
- [STURM-Fusion](https://huggingface.co/datasets/taylor-millin-reade/STURM-fusion-24)

### Open-Source Engineering Resources

- [PyTorch](https://pytorch.org/)
- [Hugging Face Transformers](https://github.com/huggingface/transformers)
- [Rasterio](https://rasterio.readthedocs.io/)
- [GDAL](https://gdal.org/)
- [FastAPI](https://fastapi.tiangolo.com/)
- [SQLAlchemy](https://www.sqlalchemy.org/)
- [React](https://react.dev/)
- [MapLibre GL JS](https://maplibre.org/maplibre-gl-js/docs/)
- [D3.js](https://d3js.org/)

The project acknowledges the authors and maintainers of all third-party research models, datasets and software components.

SatQuery AI integrates and extends these resources through project-specific engineering, analytical workflows, adaptation experiments and application development.

---

## Licensing

Third-party models, datasets and software components remain subject to their respective licenses.

Users must comply with the original licensing, attribution and redistribution conditions when downloading datasets, reproducing experiments or deploying model checkpoints.

A repository-level license should be added after confirming contributor ownership and compatibility with the included third-party resources.

Public availability of source code does not automatically grant unrestricted rights to redistribute all associated models and datasets.

---

<div align="center">

## SatQuery AI

**From Earth Observation Data to Evidence-Grounded Geospatial Intelligence**

Remote Sensing • Computer Vision • Multimodal AI • Agentic Systems • Geospatial Engineering

[GitHub Repository](https://github.com/sabarivasan-M/SatQuery-AI) |
[Implementation Documentation](docs/implementation-matrix.md) |
[Development Roadmap](TODO.md)

---

*Developed as an engineering and research-oriented project exploring the intersection of artificial intelligence, Earth observation and intelligent geospatial systems.*

</div>
