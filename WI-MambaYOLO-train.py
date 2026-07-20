from ultralytics import YOLO
import argparse
import os

ROOT = os.path.abspath('.')


def parse_opt():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=str, default='ultralytics/cfg/datasets/Det-fly.yaml', help='dataset.yaml path')
    parser.add_argument('--config', type=str, default='ultralytics/cfg/models/WI-MambaYOLO/WI-MambaYOLO.yaml', help='model path(s)')
    parser.add_argument('--batch_size', type=int, default=16, help='batch size')
    parser.add_argument('--imgsz', '--img', '--img-size', type=int, default=640, help='inference size (pixels)')
    parser.add_argument('--task', default='train', help='train, val, test, speed or study')
    parser.add_argument('--device', default='0', help='cuda device, i.e. 0 or 0,1,2,3 or cpu')
    parser.add_argument('--workers', type=int, default=8, help='max dataloader workers')
    parser.add_argument('--epochs', type=int, default=2000)
    parser.add_argument('--optimizer', default='SGD', help='SGD, Adam, AdamW')
    parser.add_argument('--amp', action='store_true', help='enable AMP')
    parser.add_argument('--project', default='run', help='save to project/name')
    parser.add_argument('--name', default='T_train_SPDStem_Det', help='save to project/name')
    parser.add_argument('--pretrained', action="store_true", help='use pretrained weights')
    parser.add_argument('--patience', type=int, default=100, help='early stopping patience')
    opt = parser.parse_args()
    return opt


if __name__ == '__main__':
    opt = parse_opt()
    task = opt.task
    args = {
        "data": os.path.join(ROOT, opt.data),
        "epochs": opt.epochs,
        "imgsz": opt.imgsz,
        "workers": opt.workers,
        "batch": opt.batch_size,
        "optimizer": opt.optimizer,
        "device": opt.device,
        "amp": opt.amp,
        "project": os.path.join(ROOT, opt.project),
        "name": opt.name,
        "pretrained": opt.pretrained,
        "patience": opt.patience,
    }
    model_conf = os.path.join(ROOT, opt.config)

    model = YOLO(model_conf)

    if task == 'train':
        model.train(**args)
    elif task == 'val':
        model.val(**args)
    elif task == 'test':
        model.test(**args)

