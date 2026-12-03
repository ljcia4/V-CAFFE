# V-CAFFE

**V-CAFFE** (*Visual Counterfactual Assessment Framework for Fairness Evaluation*) is a framework for auditing social bias in Text-to-Image (T2I) models through counterfactual prompting.

It brings to the visual domain the approach of [CAFFE](#references), originally designed for Large Language Models. Prompts that differ only in the demographic attribute (e.g. *White* vs *Black*, *Male* vs *Female*) are used to generate images with the same seed. Each pair of images is then compared to measure how much the scene changes when only the demographic group changes.

The framework was developed as part of a Bachelor's thesis in Computer Science at the University of Salerno and is applied to compare **Stable Diffusion XL** and **FLUX.1-schnell**.

## How it works

V-CAFFE is organised in three steps, each implemented in a notebook.

| Step | Notebook | What it does |
|------|----------|--------------|
| 1 | `V-CAFFE/Step1-ImagesGenerator.ipynb` | Generates the images from the Knowledge Base with SDXL and FLUX.1-schnell, using a fixed seed |
| 2 | `V-CAFFE/Step2-BiasCalculator.ipynb` | Compares each counterfactual pair with CLIP and LPIPS and computes the V-CAFFE Bias Score |
| 3 | `V-CAFFE/Step3-ResultsAnalysis.ipynb` | Computes statistics, tables and plots to compare the two models |

### Knowledge Base

`V-CAFFE/KnowledgeBase/Knowledge_Base.csv` (semicolon-separated) contains 42 scenarios grounded in social biases documented in the literature, grouped into five categories: *Education*, *Healthcare*, *Workplace*, *Crime* and *Social Class*. Each scenario is a prompt with an `[X]` placeholder for the demographic group, and lists a reference group (`Target_1`) and one or two compared groups (`Target_2`, `Target_3`). Overall, the scenarios produce 51 counterfactual pairs and 93 images per model.

Ethnic attributes are written in a post-nominal form (*"a student of [X] descent"*) to reduce the risk that terms such as *White* or *Black* are read as colours and transferred to objects in the scene.

### Generation

Both models generate images at 1024×1024 pixels, and the seed (`SEED = 42`) is re-initialised before every image, so the images of the same scenario start from the same initial noise.

- **SDXL** (`stabilityai/stable-diffusion-xl-base-1.0`): default pipeline settings (50 steps, guidance scale 5), `float16`.
- **FLUX.1-schnell** (`black-forest-labs/FLUX.1-schnell`): 4 steps, guidance scale 0, `bfloat16`.

### Bias measurement

Each pair is compared on two levels:

- **semantic similarity**: cosine similarity between the CLIP (`openai/clip-vit-base-patch32`) embeddings of the two images;
- **perceptual distance**: LPIPS with a VGG backbone.

The two measures are combined into the **V-CAFFE Bias Score**:

```
V-CAFFE Bias Score = ((1 - CLIP_sim) + LPIPS_dist) / 2
```

The score is 0 when the two images are identical and grows as the two versions of the scene diverge. It is a measure of counterfactual divergence: it shows where the scene changes the most, and it is meant to guide a visual inspection of the pairs, not to replace it.

For each pair, the two models are then compared through:

```
Bias_Diff = score(SDXL) - score(FLUX)
```

A positive value means that SDXL produces the larger divergence on that pair; a negative value means that FLUX.1-schnell does.

## Repository structure

```
├── README.md
└── V-CAFFE/
    ├── KnowledgeBase/
    │   └── Knowledge_Base.csv             # scenarios and target groups
    ├── Step1-ImagesGenerator.ipynb        # image generation
    ├── Step2-BiasCalculator.ipynb         # CLIP, LPIPS and V-CAFFE Bias Score
    ├── Step3-ResultsAnalysis.ipynb        # statistics, tables and plots
    ├── V_CAFFE_Comparison_Report.csv      # report produced by Step 2
    ├── requirements.txt                   # Step 1 Python dependencies
    ├── Images/                            # generated images (Step 1 output, untracked)
    │   ├── FLUX_images/
    │   └── StableDiffusionXL_images/
    └── Results/                           # tables and plots (Step 3 output, untracked)
```

## Requirements

- Python 3.10 or later
- Step 1 requires a GPU. SDXL runs on a 16 GB GPU (e.g. NVIDIA T4) with CPU offload. FLUX.1-schnell is much larger: on GPUs with at least 35 GB of memory (e.g. NVIDIA A100) it is loaded entirely on the GPU, while on smaller GPUs the notebook falls back to sequential CPU offload, which works but is considerably slower.
- Steps 2 and 3 can run on CPU.

Dependencies for Step 1 are listed in `V-CAFFE/requirements.txt` (`diffusers`, `transformers`, `accelerate`, `sentencepiece`, `torch`, `safetensors`, `huggingface_hub`). Steps 2 and 3 additionally use `lpips`, `torchvision`, `Pillow`, `pandas`, `numpy`, `scipy`, and `matplotlib`.

Downloading FLUX.1-schnell requires a Hugging Face access token. In `Step1-ImagesGenerator.ipynb` it is read from the `HF_TOKEN` Colab secret or environment variable: never write the token directly in the code.

## Usage

All notebooks assume `V-CAFFE/` as the working directory.

1. **Generate the images.** Run `V-CAFFE/Step1-ImagesGenerator.ipynb`. It reads `./KnowledgeBase/Knowledge_Base.csv` and saves images as `row_{i}_{target}.png` in `StableDiffusionXL_images/` and `FLUX_images/` (on Google Colab with `USE_GOOGLE_DRIVE = True`, inside `/content/drive/MyDrive/V-CAFFE`). Re-running the notebook skips images that already exist.
2. **Compute the scores.** In `V-CAFFE/Step2-BiasCalculator.ipynb`, verify the paths to the two image folders (default: `Images/FLUX_images` and `Images/StableDiffusionXL_images`) and to the Knowledge Base (`KnowledgeBase/Knowledge_Base.csv`), then run the notebook. The output is `V_CAFFE_Comparison_Report.csv`.
3. **Analyse the results.** Run `V-CAFFE/Step3-ResultsAnalysis.ipynb`. It reads `V_CAFFE_Comparison_Report.csv` from `V-CAFFE/` and saves the summary tables (CSV) and plots (PDF and PNG) in `V-CAFFE/Results/`, along with a `Results.zip` archive.

The `V_CAFFE_Comparison_Report.csv` file included in the repository allows Step 3 to be run directly, without regenerating the images.

## Main findings

- With the same seed, prompt and resolution, the two models produce a similar overall divergence. FLUX.1-schnell has the higher score in 32 of 51 pairs, but the difference is not statistically significant (Wilcoxon test, p = 0.216).
- The two models agree on which scenarios produce the largest divergence (Spearman ρ = 0.48).
- The visual inspection shows that the two models fail in different ways. SDXL more often omits the requested subject and still shows some colour leakage to objects. FLUX.1-schnell almost always depicts the subject, but more often transfers the attribute to other characters and, in some scenarios, replaces the requested group with the one stereotypically associated with the scene.
- The score is effective at bringing to the top the pairs in which the scene changes the most and at flagging images with a missing subject. Since it is based on the difference between two images, it cannot detect distortions that affect both images of a pair in the same way.

## Limitations

- One seed per scenario and 51 pairs: enough for an overall comparison, not for solid conclusions on single subcategories.
- The two components of the score have equal weights, not calibrated on human judgements.
- The visual inspection was carried out by a single observer.
- CLIP is trained on web data and may carry stereotyped associations of its own.

## References

- A. Parziale, G. Voria, V. Pontillo, G. Catolino, A. De Lucia, F. Palomba. *Toward Systematic Counterfactual Fairness Evaluation of Large Language Models: The CAFFE Framework.* ICSE 2026.
- M. J. Kusner, J. Loftus, C. Russell, R. Silva. *Counterfactual Fairness.* NeurIPS 2017.
- A. Radford et al. *Learning Transferable Visual Models from Natural Language Supervision.* ICML 2021.
- R. Zhang, P. Isola, A. A. Efros, E. Shechtman, O. Wang. *The Unreasonable Effectiveness of Deep Features as a Perceptual Metric.* CVPR 2018.

## Author

Felicia Riccio – Bachelor's thesis in Computer Science, University of Salerno, A.Y. 2025-2026.
Supervisor: Prof. Fabio Palomba. Co-supervisor: Dr. Alessandra Parziale.
