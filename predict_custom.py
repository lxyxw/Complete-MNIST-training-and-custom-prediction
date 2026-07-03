import argparse
import csv
import re
from pathlib import Path

import torch
from PIL import Image, ImageOps
from torchvision import transforms

from models.small_cnn import SmallCNN


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp"}


def preprocess_image(image_path, invert=True, verbose=False):
    image = Image.open(image_path).convert("L")

    if invert:
        image = ImageOps.invert(image)#转灰度图

    image = image.resize((28, 28))

    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,)),
        ]
    )
    tensor = transform(image).unsqueeze(0)#填充第0元素 batchsize=1

    if verbose:
        print("image:", image_path)
        print("processed image size:", image.size)
        print("model input tensor:", tensor.shape)
        print("tensor min/max:", tensor.min().item(), tensor.max().item())

    return tensor


def load_model(checkpoint_path, device):
    model = SmallCNN().to(device)
    state_dict = torch.load(checkpoint_path, map_location=device)#来自训练好的模型
    model.load_state_dict(state_dict)
    model.eval()
    return model


def guess_true_label(image_path):
    match = re.search(r"[0-9]", Path(image_path).stem)#根据文件名猜客观答案
    if match is None:
        return ""
    return int(match.group(0))


def predict_image(model, image_path, device, invert=True, verbose=False):
    x = preprocess_image(image_path, invert=invert, verbose=verbose).to(device)

    with torch.no_grad():
        logits = model(x, debug=verbose)
        probs = torch.softmax(logits, dim=1)
        pred = probs.argmax(dim=1).item()
        confidence = probs.max(dim=1).values.item()#置信度，即最大预测数值的预测概率

    probabilities = probs.squeeze(0).cpu().tolist()#概率列表 把模型输出的概率，从 PyTorch tensor 变成普通 Python 列表
    true_label = guess_true_label(image_path)
    correct = "" if true_label == "" else int(pred == true_label)

    return {
        "image_path": str(image_path),
        "true_label": true_label,
        "pred_label": pred,
        "confidence": confidence,
        "correct": correct,
        "probabilities": probabilities,
    }


def iter_images(folder): #从文件夹里筛选图片文件
    folder = Path(folder)
    for path in sorted(folder.iterdir()):
        if path.suffix.lower() in IMAGE_EXTENSIONS:
            yield path


def save_results(rows, save_path):
    save_path = Path(save_path)
    save_path.parent.mkdir(exist_ok=True)
    fieldnames = ["image_path", "true_label", "pred_label", "confidence", "correct"]

    with open(save_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row[key] for key in fieldnames})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="outputs/best_model.pt")
    parser.add_argument("--image", default=None)
    parser.add_argument("--folder", default="custom_digits")
    parser.add_argument("--save", default="outputs/custom_results.csv")
    parser.add_argument("--no-invert", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
#     #--checkpoint
# 用哪个模型参数文件，默认 outputs/best_model.pt
# --image
# 只预测一张图片
# --folder
# 预测整个文件夹，默认 custom_digits
# --save
# 结果保存到哪里，默认 outputs/custom_results.csv
# --no-invert
# 不要反色
# --verbose
# 打印更详细的形状信息

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    model = load_model(args.checkpoint, device)
    invert = not args.no_invert

    if args.image is not None:
        image_paths = [Path(args.image)]
    else:
        image_paths = list(iter_images(args.folder))

    if not image_paths:
        raise FileNotFoundError("No image files found.")

    rows = []
    for image_path in image_paths:
        row = predict_image(
            model,
            image_path,
            device,
            invert=invert,
            verbose=args.verbose,
        )
        rows.append(row)
        print(
            f"{Path(row['image_path']).name}: "
            f"true={row['true_label']} "
            f"pred={row['pred_label']} "
            f"confidence={row['confidence']:.4f} "
            f"correct={row['correct']}"
        )

    save_results(rows, args.save)
    print("saved results:", args.save)


if __name__ == "__main__":
    main()
