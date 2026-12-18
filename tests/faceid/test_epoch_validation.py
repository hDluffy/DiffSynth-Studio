import csv
import importlib.util
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('epoch_validation', ROOT / 'examples/minimax_h3_image/model_training/validate_faceid_epochs.py')
validation = importlib.util.module_from_spec(spec)
spec.loader.exec_module(validation)


class EpochValidationTests(unittest.TestCase):
    def test_numeric_order_and_fixed_selection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ('epoch-10.safetensors', 'epoch-2.safetensors', 'step-5.safetensors'):
                (root / name).touch()
            self.assertEqual([e for e, _ in validation.discover_epochs(root)], [2, 10])
            (root / 'image.png').write_bytes(b'test fixture')
            metadata = root / 'metadata.csv'
            with metadata.open('w', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=['image', 'edit_image', 'prompt'])
                writer.writeheader()
                for index in range(10):
                    writer.writerow(dict(image='image.png', edit_image='image.png', prompt=str(index)))
            first = validation.select_samples(metadata, root, 42)
            self.assertEqual(first, validation.select_samples(metadata, root, 42))
            self.assertEqual(len({s['row_index'] for s in first}), 4)

    def test_missing_score_does_not_become_zero_or_complete_mean(self):
        import json
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            samples = [dict(sample_id=str(i)) for i in range(4)]
            records = [dict(epoch=2, checkpoint='epoch-2', sample_id=str(i), seed=42,
                            status='ok' if i < 3 else 'face_count_0', similarity=.6 if i < 3 else None,
                            generated_image='test.png') for i in range(4)]
            validation.save_results(root, records, samples)
            row = json.loads((root / 'summary.json').read_text())[0]
            self.assertEqual(row['valid_count'], 3)
            self.assertAlmostEqual(row['mean_valid'], .6)
            self.assertIsNone(row['mean_all_four'])
            self.assertIn('<svg', (root / 'similarity.svg').read_text())

    def test_base_model_is_distinct_from_epoch_zero(self):
        import json
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            samples = [dict(sample_id=str(i)) for i in range(4)]
            records = [dict(epoch=epoch, checkpoint='base' if epoch is None else 'epoch-0',
                            sample_id=str(i), seed=42, status='ok', similarity=score,
                            generated_image='test.png')
                       for epoch, score in [(None, .4), (0, .6)] for i in range(4)]
            validation.save_results(root, records, samples)
            summary = json.loads((root / 'summary.json').read_text())
            self.assertEqual([r['epoch'] for r in summary], [None, 0])
            self.assertAlmostEqual(summary[0]['mean_all_four'], .4)
            self.assertAlmostEqual(summary[1]['mean_all_four'], .6)
            self.assertIn('Base model mean', (root / 'similarity.svg').read_text())


if __name__ == '__main__':
    unittest.main()
