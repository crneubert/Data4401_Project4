"""Exact final CNN inference: fine-tuned ResNet-18, five-crop mean probabilities.

Requires only torch, torchvision, Pillow and numpy. This module does not read
annotations or use filenames/metadata as model inputs. File names only identify outputs.
"""
from pathlib import Path
import argparse,csv,hashlib,json
from tempfile import NamedTemporaryFile
import numpy as np
from PIL import Image
import torch
from torch import nn
from torchvision import models,transforms

CLASSES=['Alex','Kelly']
ROOT=Path(__file__).resolve().parent
DEFAULT_CHECKPOINT=ROOT/'notebook_outputs/best_finetuned_model.pt'
HOLDOUT2_OUTPUT = ROOT / 'final_cnn_handoff/cnn_holdout02_predictions.csv'

class FinalCNN:
    def __init__(self,checkpoint=DEFAULT_CHECKPOINT):
        torch.set_num_threads(4)
        checkpoint=Path(checkpoint)
        state=torch.load(checkpoint,map_location='cpu',weights_only=True)
        if state['classes']!=CLASSES:raise ValueError('Unexpected class mapping')
        self.model=models.resnet18(weights=None)
        self.model.fc=nn.Linear(self.model.fc.in_features,2)
        self.model.load_state_dict(state['model']);self.model.eval()
        self.checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        self.normalize=transforms.Compose([transforms.ToTensor(),transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
    @torch.inference_mode()
    def predict(self,paths):
        paths=[Path(p) for p in paths];rows=[]
        for start in range(0,len(paths),8):
            chunk=paths[start:start+8];views=[]
            for path in chunk:
                with Image.open(path) as image:
                    image=transforms.Resize(256,antialias=True)(image.convert('RGB'))
                    views.extend(self.normalize(crop) for crop in transforms.FiveCrop(224)(image))
            probs=self.model(torch.stack(views)).softmax(1).reshape(len(chunk),5,2).mean(1).numpy()
            for path,p in zip(chunk,probs):
                rows.append({'filename':path.name,'prediction':CLASSES[int(p.argmax())],
                             'probability_alex':float(p[0]),'probability_kelly':float(p[1])})
        return rows

def export_train_validation(model,data_dir=ROOT,manifest_path=None,output=None):
    data_dir=Path(data_dir);manifest_path=Path(manifest_path) if manifest_path else data_dir/'notebook_outputs/split.csv'
    with manifest_path.open() as f:manifest=list(csv.DictReader(f))
    selected=[row for row in manifest if row['split'] in ['train','validation']]
    if not selected:raise ValueError('Manifest has no train/validation rows')
    paths=[data_dir/row['class']/Path(row['path']).name for row in selected]
    predictions=model.predict(paths)
    for record,row in zip(predictions,selected):
        record['split']=row['split'];record['actual_photographer']=row['class']
        record['correct']=record['prediction']==row['class']
    if output:
        output=Path(output);output.parent.mkdir(parents=True,exist_ok=True)
        with output.open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(predictions[0]));writer.writeheader();writer.writerows(predictions)
    return predictions


def holdout2_images(directory):
    formats = {'.png', '.jpg', '.jpeg', '.webp', '.tif', '.tiff', '.bmp'}
    images = sorted(path for path in directory.iterdir()
                    if path.is_file() and path.suffix.lower() in formats)
    if not images:
        raise ValueError(f'No Holdout Set 2 images found in {directory}')
    return images


def export_holdout2(model, images, output=HOLDOUT2_OUTPUT):
    predictions = model.predict(images)
    output.parent.mkdir(parents=True, exist_ok=True)
    stream = NamedTemporaryFile(mode='w', encoding='utf-8', newline='', dir=output.parent,
                                delete=False)
    temporary = Path(stream.name)
    try:
        with stream:
            writer = csv.DictWriter(stream, fieldnames=list(predictions[0]))
            writer.writeheader()
            writer.writerows(predictions)
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,default=DEFAULT_CHECKPOINT)
    p.add_argument('--images',type=Path,help='Image file or directory')
    p.add_argument('--export-train-validation',type=Path,help='Output CSV; uses original split manifest')
    p.add_argument('--data-dir',type=Path,default=ROOT)
    p.add_argument('--holdout2', type=Path, metavar='DIRECTORY',
                   help=f'Export predictions for the supplied images to {HOLDOUT2_OUTPUT.relative_to(ROOT)}')
    args = p.parse_args()
    if args.holdout2 is not None:
        try:
            holdout2_paths = holdout2_images(args.holdout2)
        except (OSError, ValueError) as error:
            p.error(str(error))
    if not args.checkpoint.is_file():
        p.error(f'Checkpoint not found: {args.checkpoint}')
    model = FinalCNN(args.checkpoint)
    if args.holdout2 is not None:
        export_holdout2(model, holdout2_paths)
        print(f'Exported {len(holdout2_paths)} predictions to {HOLDOUT2_OUTPUT}')
    if args.export_train_validation:
        rows=export_train_validation(model,args.data_dir,output=args.export_train_validation);print(f'Exported {len(rows)} rows')
    if args.images:
        paths=[args.images] if args.images.is_file() else sorted(args.images.glob('*.png'))
        print(json.dumps(model.predict(paths),indent=2))
