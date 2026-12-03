"""Configure the complete local TRELLIS.2 image and texturing checkpoints."""
import argparse
import json
from pathlib import Path


def replace_root(value, model_dir):
    if isinstance(value, str):
        return value.replace('@MODEL_DIR@', str(model_dir))
    if isinstance(value, list):
        return [replace_root(item, model_dir) for item in value]
    if isinstance(value, dict):
        return {key: replace_root(item, model_dir) for key, item in value.items()}
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-dir', type=Path, required=True)
    parser.add_argument('--check', action='store_true', help='Validate local files without writing configuration')
    args = parser.parse_args()
    model_dir = args.model_dir.expanduser().resolve()
    deploy = Path(__file__).resolve().parent / 'deploy'
    inventory = json.loads((deploy / 'acceptance/model-weight-inventory.json').read_text())
    for entry in inventory['files']:
        path = model_dir / entry['path']
        if not path.is_file() or path.stat().st_size != entry['bytes']:
            parser.error('Missing or incomplete checkpoint: ' + str(path))
    configurations = {}
    for name in ('pipeline', 'texturing_pipeline'):
        template = json.loads((deploy / (name + '.tianshu.json')).read_text())
        configurations[name] = replace_root(template, model_dir)
    if args.check:
        print('All 11 local weight files and both pipeline configurations are ready')
        return
    for name, configuration in configurations.items():
        destination = model_dir / (name + '.json')
        if destination.exists():
            backup = model_dir / (name + '.before-tianshu.json')
            if not backup.exists():
                backup.write_bytes(destination.read_bytes())
        temporary = destination.with_suffix('.json.tmp')
        temporary.write_text(json.dumps(configuration, indent=2) + '\n')
        temporary.replace(destination)
        print('configured', destination)


if __name__ == '__main__':
    main()
