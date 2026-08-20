import yaml
import json
from pathlib import Path
from loguru import logger
import argparse

def process_dataset(yaml_file):
    """Normalize SlideVQA dataset annotations into a unified format."""
    logger.info(f"Processing {yaml_file}")

    with open(yaml_file, 'r') as f:
        cfg = yaml.safe_load(f)

    dataset_name = cfg['dataset']['name']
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
        if 'mmlongbench-doc' in dataset_name:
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
        elif 'slidevqa' in dataset_name:
            normalized_data.append({
                "q_id": str(id),
                "question": item['question'],
                "doc_id": item['doc_id'],
                "answer": item['answer'],
                "evidence_pages": item['evidence_pages']
            })
        elif 'dude' in dataset_name:
            evidence_pages = set()
            for answers_page_bounding_boxes in item['answers_page_bounding_boxes']:
                for answer_page_bounding_box in answers_page_bounding_boxes['bounding_boxes']:
                    evidence_pages.add(answer_page_bounding_box['page'])
            normalized_data.append({
                "q_id": item['questionId'],
                "question": item['question'],
                "doc_id": item['docId'],
                "answer": item['answers'],
                "evidence_pages": list(evidence_pages),
                "answer_variants": item['answer_variants'],
                "answer_type": item['answer_type'],
                "data_split": item['data_split'],
            })
        elif 'mp-docvqa' in dataset_name:
            mapping = {}
            for idx, page_id in enumerate(item['page_ids']):
                mapping[f"{item['questionId']}_{idx}"] = page_id
            normalized_data.append({
                "q_id": item['questionId'],
                "question": item['question'],
                "doc_id": item['questionId'],
                "original_doc_id": item['doc_id'],
                "answer": item['answers'],
                "evidence_pages": item['answer_page_idx'],
                "mapping": mapping,
            })
        elif "longdocurl" in dataset_name:
            mapping = {}
            for idx, image in enumerate(item['images']):
                mapping[f"{item['questionId']}_{idx}"] = image
            evidence_pages = []
            for evidence_page in item['evidence_pages']:
                evidence_pages.append(evidence_page - len(item['images']) - 1)
            normalized_data.append({
                "q_id": item['question_id'],
                "question": item['question'],
                "doc_id": item['question_id'],
                "original_doc_id": item['doc_no'],
                "answer": item['answer'],
                "evidence_pages": evidence_pages,
                "mapping": mapping,
                "question_type": item['question_type'],
                "detailed_evidences": item['detailed_evidences'],
                "evidence_sources": item['evidence_sources'],
                "answer_format": item['answer_format'],
                "task_tag": item['task_tag'],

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
    process_dataset(yaml_file)

if  __name__ == "__main__":
    logger.opt(colors=True).info(
        "<bold><cyan>"
        "   🚀  STARTING  DATA  NORMALIZATION"
        "</cyan></bold>"
    )
    main()
