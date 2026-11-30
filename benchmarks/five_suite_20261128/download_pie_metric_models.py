"""Download PIE's exact L/14 and ViT-B/8 assets into an independent cloud namespace."""
import argparse
from pathlib import Path
import sys

sys.dont_write_bytecode = True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--project', type=Path, required=True)
    args = parser.parse_args()
    import download_metric_models as downloader
    downloader.ROOT = args.project / 'benchmarks/five_suite_20261128/training_assets/pie_metric_models'
    downloader.main()


if __name__ == '__main__':
    main()
