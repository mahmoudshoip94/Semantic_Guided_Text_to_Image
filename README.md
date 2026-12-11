# Semantic-Guided Text-to-Image Generation

## Overview

Semantic-Guided Text-to-Image is an AI-powered project that aims to improve the relationship between natural language understanding and image generation.

The project explores how a system can understand a user's text description, identify the objects and relationships within it, and use this semantic information to generate images that better represent the intended scene.

Unlike a basic text-to-image workflow, which directly converts a prompt into an image, our approach aims to introduce intermediate semantic understanding and visual evaluation stages.

The ultimate goal is to generate images that are not only visually appealing but also semantically consistent with the user's original description.

---

## Project Vision

The project is designed around a multi-stage pipeline that connects Natural Language Processing (NLP), Scene Understanding, Retrieval-Augmented Generation (RAG), Deep Learning, and Computer Vision.

The proposed system will progressively transform a natural language description into a structured representation of a scene, use that representation to guide image generation, and evaluate the generated result.

---

## System Pipeline

The envisioned pipeline consists of the following stages:

### 1. User Input

The process begins when the user provides a natural language description of the desired image.

The description may contain:
- Multiple objects.
- Object attributes and characteristics.
- Spatial relationships.
- Actions and interactions.
- Environmental and contextual information.

**Current Status:** Implemented.

The current application accepts text prompts through a working web interface.

### 2. Natural Language Understanding (NLP)

The NLP component will analyze the user's prompt to understand its semantic content.

Its responsibilities will include:

- Extracting relevant entities and objects.
- Identifying object attributes.
- Recognizing actions and relationships.
- Understanding the overall meaning of the description.
- Organizing the extracted information into structured data.

For example, a prompt describing a small brown dog sitting next to a red car should be decomposed into identifiable objects, attributes, and relationships.

**Current Status:** Planned.

### 3. Scene Graph Extraction

The extracted semantic information will be transformed into a structured Scene Graph.

The Scene Graph will represent:
- Objects as nodes.
- Object attributes as properties.
- Relationships between objects as edges.

This representation will help preserve the structure and meaning of the described scene.

It will also provide an intermediate representation that can be used by the generation and evaluation components.

**Current Status:** Planned.

### 4. Retrieval-Augmented Generation (RAG)

The RAG component will explore retrieving relevant information that can help enrich or clarify the semantic representation.

Potential responsibilities include:

- Retrieving relevant contextual information.
- Supporting object and relationship interpretation.
- Providing additional semantic context.
- Helping resolve ambiguous or underspecified descriptions.

The retrieved information will be integrated into the semantic processing pipeline when useful.

**Current Status:** Planned.

### 5. Semantic-Guided Image Generation

This stage is responsible for converting the processed description into a visual image.

The current generation baseline uses Stable Diffusion XL (SDXL) through the Hugging Face Diffusers framework.

The long-term objective is to explore ways of incorporating structured semantic information and scene relationships into the generation process.

This may involve prompt refinement, conditioning strategies, or other semantic-guidance techniques.

The goal is to improve the alignment between the generated image and the original description.

**Current Status:** Baseline Implemented.

A working SDXL-based text-to-image generation pipeline is available.

Semantic-guided generation is a future development objective.

### 6. Computer Vision-Based Evaluation

After generating an image, the Computer Vision component will examine the visual output.

Its purpose will be to evaluate whether the generated image correctly represents the intended scene.

Potential evaluation tasks include:

- Detecting whether the expected objects are present.
- Examining object attributes.
- Evaluating spatial relationships.
- Identifying missing or incorrectly represented elements.
- Measuring semantic alignment between the prompt and generated image.

The evaluation results may be used to identify inconsistencies between the intended scene and the generated image.

**Current Status:** Planned.

### 7. Feedback and Regeneration

The final stage will use the evaluation results to improve the generated image when necessary.

Depending on the detected issues, the system may:

- Refine the original prompt.
- Adjust semantic information.
- Improve the generation instructions.
- Regenerate the image.
- Compare the new result with previous outputs.

This creates an iterative generation process in which visual evaluation helps guide further improvements.

**Current Status:** Planned.

---

## Overall Pipeline

```text
         User Prompt
              |
              v
      Natural Language
        Understanding
              |
              v
       Scene Graph
        Extraction
              |
              v
       RAG / Context
        Enrichment
              |
              v
     Semantic-Guided
      Image Generation
              |
              v
       SDXL Pipeline
              |
              v
       Generated Image
              |
              v
     Computer Vision
        Evaluation
              |
              v
       Feedback &
       Regeneration
              |
              v
       Final Image
```

*The diagram represents the intended project architecture. Only the baseline text-to-image workflow is currently implemented.*

---

## Current Development Status

The project is currently at the baseline development stage.

The implemented foundation includes:

- A working SDXL image generation pipeline.
- A FastAPI backend responsible for image generation.
- A separate frontend for user interaction.
- API-based communication between the frontend and backend.
- A unified launcher for starting the application.
- Image generation and output handling.

This baseline provides a functional starting point for integrating the remaining components.

The next development phase focuses on introducing semantic understanding before image generation.

---

## Technologies

| Component | Technology |
|---|---|
| Deep Learning | PyTorch |
| Image Generation | Stable Diffusion XL |
| Model Framework | Hugging Face Diffusers |
| Backend | FastAPI |
| Server | Uvicorn |
| Frontend | HTML, CSS, JavaScript |
| NLP | To be determined |
| Scene Representation | Scene Graph |
| Retrieval | Vector Database / Embeddings |
| Computer Vision | To be determined |

---

## Getting Started

### Requirements

- Windows 10/11.
- Python 3.12.
- Git.
- Internet connection for the initial model download.

An NVIDIA GPU is recommended for running the current SDXL generation pipeline.

### 1. Clone the Repository

```bash
git clone https://github.com/mahmoudshoip94/Semantic_Guided_Text_to_Image.git

cd Semantic_Guided_Text_to_Image
```

### 2. Create a Virtual Environment

```powershell
cd backend

py -3.12 -m venv .venv

.\.venv\Scripts\activate
```

### 3. Install PyTorch

Choose the installation based on your hardware.

**NVIDIA GPU (CUDA 12.8):**

```powershell
pip install torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu128
```

**CPU-only:**

```powershell
pip install torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cpu
```

Note: The current SDXL generation backend is designed for CUDA-enabled NVIDIA GPUs. CPU-only users can prepare their development environment and work on components that do not require image generation.

### 4. Install Remaining Dependencies

```powershell
pip install -r requirements.txt
```

### 5. Run the Application

Return to the project root:

```powershell
cd ..
```

Start the application:

```powershell
.\run.bat
```

The launcher starts the backend and opens the frontend automatically.

---

## Project Structure

```text
Semantic_Guided_Text_to_Image/
│
├── backend/
│   ├── main.py
│   ├── model.py
│   ├── generator.py
│   └── requirements.txt
│
├── frontend/
│   ├── index.html
│   ├── style.css
│   └── script.js
│
├── outputs/
│
├── run.bat
└── README.md
```

---

## Future Development

The project will be developed incrementally, focusing on the integration of its main components.

The planned development priorities are:

1. Natural Language Understanding and Prompt Parsing.
2. Scene Graph Construction and Semantic Representation.
3. Context Retrieval and Semantic Enrichment.
4. Semantic-Guided SDXL Generation.
5. Computer Vision-Based Evaluation.
6. Feedback-Driven Image Refinement.

Each component is intended to be developed independently and integrated into the main pipeline through well-defined interfaces.

---

## Project Goal

Our goal is to explore a more structured approach to text-to-image generation by connecting language understanding, scene representation, image synthesis, and visual evaluation into a unified system.

Rather than treating image generation as a direct text-to-image transformation, the project aims to investigate how semantic understanding can help AI systems generate images that more accurately reflect human descriptions.
