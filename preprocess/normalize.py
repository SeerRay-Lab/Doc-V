import yaml
import json
from pathlib import Path
from loguru import logger
import argparse

def process_mmlongbench(yaml_file):
    """Normalize MMLongBench dataset annotations into a unified format."""
    logger.info(f"Processing {yaml_file}")

    with open(yaml_file, 'r') as f:
        cfg = yaml.safe_load(f)
    
    annotation_file = cfg['dataset']['data']['annotation_file']
    normalized_file = cfg['dataset']['data']['normalized_file']

    logger.info(
        "Parameters:\n{}",
        yaml.dump(
            {"data": cfg["dataset"]["data"]},
            sort_keys=False
        )
    )

    if not Path(annotation_file).exists():
        logger.error(f"Annotation file not found: {annotation_file}")
        raise FileNotFoundError(f"Annotation file not found: {annotation_file}")

    if Path(normalized_file).exists():
        logger.info(f"Normalized file already exists: {normalized_file}")
        return

    normalized_path = Path(normalized_file).parent
    normalized_path.mkdir(parents=True, exist_ok=True)

    normalized_data = []

    with open(annotation_file, 'r') as f:
        if '.jsonl' in annotation_file:
            data = [json.loads(line) for line in f]
        else:
            data = json.load(f)

    for id, item in enumerate(data):
        normalized_data.append({
            "q_id": str(id),
            "question": item['question'],
            "doc_id": item['doc_id'].split('.pdf')[0],
            "answer": item['answer'],
            "evidence_pages": json.loads(item['evidence_pages']),
            "doc_type": item['doc_type'],
            "evidence_sources": item['evidence_sources'],
            "answer_format": item['answer_format'],
        })
    
    with open(normalized_file, 'w') as f:
        json.dump(normalized_data, f, indent=4)

    logger.info(f"Process Successfully. Normalized file saved to {normalized_file}")

def process_dude(yaml_file):
    return

def process_mp_docvqa(yaml_file):
    return

def process_longdocurl(yaml_file):
    return

def process_slidevqa(yaml_file):
    """Normalize SlideVQA dataset annotations into a unified format."""
    logger.info(f"Processing {yaml_file}")

    with open(yaml_file, 'r') as f:
        cfg = yaml.safe_load(f)
    
    annotation_file = cfg['dataset']['data']['annotation_file']
    normalized_file = cfg['dataset']['data']['normalized_file']

    logger.info(
        "Parameters:\n{}",
        yaml.dump(
            {"data": cfg["dataset"]["data"]},
            sort_keys=False
        )
    )

    if not Path(annotation_file).exists():
        logger.error(f"Annotation file not found: {annotation_file}")
        raise FileNotFoundError(f"Annotation file not found: {annotation_file}")

    if Path(normalized_file).exists():
        logger.info(f"Normalized file already exists: {normalized_file}")
        return

    normalized_path = Path(normalized_file).parent
    normalized_path.mkdir(parents=True, exist_ok=True)

    normalized_data = []

    with open(annotation_file, 'r') as f:
        if '.jsonl' in annotation_file:
            data = [json.loads(line) for line in f]
        else:
            data = json.load(f)

    for id, item in enumerate(data):
        normalized_data.append({
            "q_id": item['qa_id'],
            "question": item['question'],
            "doc_id": item['doc_id'],
            "answer": item['answer'],
            "evidence_pages": item['evidence_pages']
        })
    
    with open(normalized_file, 'w') as f:
        json.dump(normalized_data, f, indent=4)

    logger.info(f"Process Successfully. Normalized file saved to {normalized_file}")

    return

def main():
    parser = argparse.ArgumentParser(
        description=(
            "Normalize raw dataset annotations into a unified format. "
            "The output file must contain the following required fields: "
            "`q_id`, `question`, `doc_id`, `answer`, and `evidence_pages`. "
            "Additional fields may be included as needed by specific evaluation scripts."
        )
    )
    parser.add_argument('--yaml_file', type=str, required=True)
    args = parser.parse_args()

    yaml_file = args.yaml_file
    if 'mmlongbench' in yaml_file:
        process_mmlongbench(yaml_file)
    elif 'dude' in yaml_file:
        process_dude(yaml_file)
    elif 'mp-docvqa' in yaml_file:
        process_mp_docvqa(yaml_file)
    elif 'longdocurl' in yaml_file:
        process_longdocurl(yaml_file)
    elif 'slidevqa' in yaml_file:
        process_slidevqa(yaml_file)
    else:
        raise ValueError("Unknown dataset")

if  __name__ == "__main__":
    logger.opt(colors=True).info(
        "<bold><cyan>"
        "   🚀  STARTING  DATA  NORMALIZATION"
        "</cyan></bold>"
    )
    main()
