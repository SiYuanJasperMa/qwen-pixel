"""Compare ms-swift observations and labels against the native Qwen4 processor."""
import argparse
import copy
import json
import os
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', required=True)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--limit', type=int, default=4)
    args = p.parse_args()
    os.environ['IMAGE_MAX_TOKEN_NUM'] = '256'
    os.environ['IMAGE_MIN_TOKEN_NUM'] = '256'
    from swift.model import get_model_processor
    from swift.template import get_template
    import torch
    _, processor = get_model_processor(args.model, model_type='qwen4_moe',
                                       load_model=False, device_map='cpu', use_hf=True)
    processor.image_processor.size = {'shortest_edge': 262144, 'longest_edge': 262144}
    template = get_template(processor, template_type='qwen4_moe', max_length=8192,
                            max_pixels=262144, enable_thinking=False, preserve_thinking=True,
                            loss_scale='default', padding_free=False)
    template.set_mode('train')
    rows = [json.loads(x) for x in args.data.read_text().splitlines() if x.strip()]
    results = []
    for i, row in enumerate(rows[:args.limit]):
        encoded = template.encode(copy.deepcopy(row))
        messages = copy.deepcopy(row['messages'])
        assert len(row['images']) == 1 and messages[1]['content'].startswith('<image>')
        messages[1]['content'] = [{'type': 'image', 'image': row['images'][0]},
                                  {'type': 'text', 'text': messages[1]['content'][7:]}]
        options = dict(tools=[], tokenize=True, return_dict=True, return_tensors='pt',
                       reasoning_effort='off', preserve_thinking=True)
        native = processor.apply_chat_template(messages, add_generation_prompt=False, **options)
        prefix = processor.apply_chat_template(messages[:-1], add_generation_prompt=True, **options)
        ids = torch.tensor(encoded['input_ids'])
        labels = torch.tensor(encoded['labels'])
        nids = native['input_ids'][0]
        nlabels = nids.clone()
        nlabels[:prefix['input_ids'].shape[1]] = -100
        same_ids = torch.equal(ids, nids)
        same_labels = torch.equal(labels, nlabels)
        same_grid = torch.equal(encoded['image_grid_thw'], native['image_grid_thw'])
        pixel_max_difference = float((encoded['pixel_values'] - native['pixel_values']).abs().max()) if encoded['pixel_values'].shape == native['pixel_values'].shape else None
        results.append({'index': i, 'swift_tokens': len(ids), 'native_tokens': len(nids),
                        'input_ids_equal': same_ids, 'labels_equal': same_labels,
                        'supervised_tokens': int(labels.ne(-100).sum()),
                        'source_grid_equal': same_grid, 'pixel_max_difference': pixel_max_difference})
    verdict = {'rows': results, 'passed': all(r['input_ids_equal'] and r['labels_equal']
               and r['source_grid_equal'] and r['pixel_max_difference'] == 0 for r in results)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(verdict, indent=2) + '\n')
    print(json.dumps(verdict), flush=True)
    if not verdict['passed']:
        raise SystemExit(2)


if __name__ == '__main__':
    main()
