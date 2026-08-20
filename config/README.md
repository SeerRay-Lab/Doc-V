# Configuration Guide

If you want to run the project locally, the usual workflow is:

1. Copy `example.yaml` to a new YAML file.
2. Replace the values with your own dataset paths and model names.
3. Point the project to the customized file when running experiments.

---

## 1. Configuration structure

The example configuration follows this layout:

```yaml
dataset:
  name: mmlongbench-doc

  data:
    annotation_file: MMLongBench-Doc/data/raw/mmlongbench-doc.json
    document_root: MMLongBench-Doc/documents
    normalized_file: data/mmlongbench-doc/mmlongbench-doc.json

  images:
    image_type: jpg
    image_root: MMLongBench-Doc/test/images
    dpi: 144
    resized_image_root: MMLongBench-Doc/test/images_1024
    resized_image_size: 1024

  thumbnails:
    thumbnail_root: MMLongBench-Doc/test/thumbnails
    page_size: 256
    border: 3
    margin: 10
    max_pages: 108
    max_grid_dim: 6

  retrieval:
    model: vidore/colqwen2.5-v0.2
    image_embedding_dir: MMLongBench-Doc/test/embeddings_colqwen
    text_embedding_dir:
    output_file: MMLongBench-Doc/data/retrieval_results.jsonl

  generation:
    baseline_model: Qwen/Qwen2.5-VL-7B-Instruct
    agent_model: Qwen/Qwen2.5-VL-7B-Instruct
    results_dir: results
```

The configuration is grouped under `dataset` and contains the following sections:

- `data`: annotation and document paths
- `images`: original and resized image directories
- `thumbnails`: thumbnail generation and page-grid settings
- `retrieval`: embedding model and retrieval output paths
- `generation`: generation models and result directories

---

## 2. Field explanations

### 2.1 dataset.name

```yaml
dataset:
  name: mmlongbench-doc
```

This is the dataset identifier. It usually matches the dataset being used in the experiment and helps keep configuration files organized.

### 2.2 data

```yaml
data:
  annotation_file: ...
  document_root: ...
  normalized_file: ...
```

- `annotation_file`: path to the raw annotation JSON file, which usually contains questions, answers, and document IDs.
- `document_root`: root directory containing the original documents, such as PDFs or source files.
- `normalized_file`: output path for normalized samples stored in a unified schema.

Notes:

- Use real absolute paths when possible.
- Relative paths are also allowed if they resolve correctly from the project root.
- If a dataset does not provide raw document files, `document_root` can be left empty.

### 2.3 images

```yaml
images:
  image_type: jpg
  image_root: ...
  dpi: 144
  resized_image_root: ...
  resized_image_size: 1024
```

- `image_type`: page image format, such as `jpg` or `png`.
- `image_root`: directory containing original high-resolution page images.
- `dpi`: input image DPI.
- `resized_image_root`: directory for resized images used in later processing.
- `resized_image_size`: target image size after resizing, often used to cap visual token usage.

### 2.4 thumbnails

```yaml
thumbnails:
  thumbnail_root: ...
  page_size: 256
  border: 3
  margin: 10
  max_pages: 108
  max_grid_dim: 6
```

- `thumbnail_root`: directory used to save page thumbnails or page-grid images.
- `page_size`: size of each page thumbnail in pixels.
- `border`: spacing between adjacent thumbnails.
- `margin`: outer margin around the thumbnail grid.
- `max_pages`: maximum number of pages considered when making a thumbnail grid.
- `max_grid_dim`: maximum grid dimension, e.g. `6` means a `6 x 6` grid at most.

### 2.5 retrieval

```yaml
retrieval:
  model: vidore/colqwen2.5-v0.2
  image_embedding_dir: ...
  text_embedding_dir:
  output_file: ...
```

- `model`: embedding model used for image or text representations.
- `image_embedding_dir`: directory for storing image embeddings.
- `text_embedding_dir`: directory for text embeddings. Leave it empty if text retrieval is not needed.
- `output_file`: path to the retrieval result file, usually in JSONL format.

### 2.6 generation

```yaml
generation:
  baseline_model: Qwen/Qwen2.5-VL-7B-Instruct
  agent_model: Qwen/Qwen2.5-VL-7B-Instruct
  results_dir: results
```

- `baseline_model`: model used for the baseline generation pipeline.
- `agent_model`: model used by the agent-style generation pipeline.
- `results_dir`: output directory where generated results are saved.

---

## 3. How to customize your own config

The recommended approach is to copy `example.yaml` and then edit only the values relevant to your setup:

```bash
cp config/example.yaml config/my_dataset.yaml
```

Then update the file with your own paths and model information:

```yaml
dataset:
  name: my_dataset

  data:
    annotation_file: /path/to/your/raw.json
    document_root: /path/to/your/documents
    normalized_file: /path/to/your/normalized.json

  images:
    image_type: jpg
    image_root: /path/to/your/images
    dpi: 144
    resized_image_root: /path/to/your/images_1024
    resized_image_size: 1024

  retrieval:
    model: /path/to/your/retrieval-model
    image_embedding_dir: /path/to/your/embeddings
    text_embedding_dir:
    output_file: /path/to/your/retrieval_results.jsonl

  generation:
    baseline_model: Qwen/Qwen2.5-VL-7B-Instruct
    agent_model: Qwen/Qwen2.5-VL-7B-Instruct
    results_dir: /path/to/your/results
```