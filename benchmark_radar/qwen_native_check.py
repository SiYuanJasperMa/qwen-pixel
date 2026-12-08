"""Independently compare API multimodal prompt IDs with the native Qwen processor."""
import argparse
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--plan', type=Path, required=True)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    root = Path(plan['root'])
    from transformers import AutoProcessor
    processor = AutoProcessor.from_pretrained(plan['model_path'], trust_remote_code=True)
    processor.image_processor.size = {'shortest_edge': 262144, 'longest_edge': 262144}
    checks = []
    trace_paths = []
    for case_id in plan['canary_ids']:
        case = root / 'generation' / plan['model_name'] / 'cases' / case_id
        for metadata_path in sorted(case.glob('turn_*/call_metadata.json')):
            metadata = json.loads(metadata_path.read_text())
            if metadata.get('raw_response_path'):
                trace_paths.append(Path(metadata['raw_response_path']))
    if len(trace_paths) < 5:
        raise ValueError('Five complete native API canary responses required')
    for path in trace_paths:
        record = json.loads(path.read_text())
        identity = record['identity']
        images = identity['image_paths']
        content = [{'type': 'image', 'image': images[0]}, {'type': 'text', 'text': identity['text']}]
        for label, image in zip(identity['extra_image_labels'], images[1:]):
            content.extend([{'type': 'text', 'text': label}, {'type': 'image', 'image': image}])
        messages = [{'role': 'system', 'content': identity['system']}, {'role': 'user', 'content': content}]
        encoded = processor.apply_chat_template(messages, tools=[], tokenize=True, return_dict=True,
            return_tensors='pt', add_generation_prompt=True, reasoning_effort='off', preserve_thinking=True)
        expected = encoded['input_ids'][0].tolist()
        actual = record['response']['prompt_token_ids']
        check = {'trace': str(path), 'images': len(images), 'native_tokens': len(expected),
                 'api_tokens': len(actual), 'exact_native_ids': actual == expected,
                 'trace_sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
        checks.append(check)
    receipt = {'all_exact': all(c['exact_native_ids'] for c in checks), 'checks': checks,
               'model_path': plan['model_path'], 'images_max_pixels_each': 262144}
    (root / 'native_canary_check.json').write_text(json.dumps(receipt, indent=2) + '\n')
    if not receipt['all_exact']:
        print(json.dumps(receipt, indent=2))
        raise ValueError('API Qwen prompt differs from the independent native processor')
    (root / 'native_canary_verified.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps({'all_exact': True, 'checked_responses': len(checks),
                      'two_image_responses': sum(c['images'] == 2 for c in checks)}, indent=2))


if __name__ == '__main__':
    main()
