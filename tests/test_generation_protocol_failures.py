import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from generation_protocol_failures import confirmed_protocol_failure


class FontAllocationFailure(unittest.TestCase):
    def test_completed_font_render_is_a_program_failure(self):
        row = {'call_metadata': {'output_tokens': 4110, 'truncated': False},
               'execution': {'status': 'failed', 'error':
                   'PIL/ImageFont.py getmask2 return self.font.render '\
                   'PIL.Image.DecompressionBombError: Image size (978450192 pixels) exceeds limit'}}
        self.assertEqual(confirmed_protocol_failure(row),
                         'completed_program_font_render_exceeds_PIL_pixel_limit')

    def test_input_image_rejection_stays_unconfirmed(self):
        row = {'call_metadata': {'output_tokens': 4110}, 'execution': {'status': 'failed',
               'error': 'PIL/Image.py Image.open PIL.Image.DecompressionBombError: exceeds limit'}}
        self.assertIsNone(confirmed_protocol_failure(row))

    def test_missing_completion_evidence_stays_unconfirmed(self):
        row = {'execution': {'status': 'failed', 'error':
               'ImageFont.py getmask2 self.font.render PIL.Image.DecompressionBombError: exceeds limit'}}
        self.assertIsNone(confirmed_protocol_failure(row))


if __name__ == '__main__':
    unittest.main()
