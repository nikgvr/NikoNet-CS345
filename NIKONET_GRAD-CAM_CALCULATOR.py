import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import os
import matplotlib.pyplot as plt
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader, Subset
from pytorch_grad_cam import GradCAM, GradCAMPlusPlus
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image
from PIL import Image

#got bored of making cute comment headers so it is what it is

#hyperparameters
DATASET_PATH = "datasets/CUB-200-2011-Images"
MODEL_PATH = "best_model_NikoNet_BIRDS_Dataset.pth"
SPLIT_PATH = "dataset_splits.npz"
SAVE_FOLDER = "gradcam_eval"
BATCH_SIZE = 1

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

#transforms
test_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

#load and split dataset
full_dataset = datasets.ImageFolder(DATASET_PATH)
splits = np.load(SPLIT_PATH)

test_idx = splits["test_idx"]
test_dataset = Subset(
    datasets.ImageFolder(DATASET_PATH, transform=test_transform),
    test_idx
)

test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)

num_classes = len(full_dataset.classes)
class_names = full_dataset.classes

#load model
model = models.resnet50(weights=None)
model.fc = nn.Linear(model.fc.in_features, num_classes)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model = model.to(device)
model.eval()

#cam setup
target_layers = [model.layer4[-1]]
cam = GradCAM(model=model, target_layers=target_layers)
cam_plus = GradCAMPlusPlus(model=model, target_layers=target_layers)

#reference images
class_to_image = {}
for path, class_idx in full_dataset.samples:
    if class_idx not in class_to_image:
        class_to_image[class_idx] = path

def load_ref(path):
    img = Image.open(path).convert("RGB").resize((224, 224))
    return np.array(img) / 255.0

#denormalize the images
inv_norm = transforms.Normalize(
    mean=[-0.485 / 0.229, -0.456 / 0.224, -0.406 / 0.225],
    std=[1/0.229, 1/0.224, 1/0.225]
)

def denorm(x):
    return inv_norm(x).clamp(0,1).permute(1,2,0).cpu().numpy()

#evaluate and calculate
os.makedirs(SAVE_FOLDER, exist_ok=True)

correct = 0
total = 0

for idx, (img, label) in enumerate(test_loader):
    img = img.to(device)
    label = label.to(device)

    with torch.no_grad():
        out = model(img)
        probs = F.softmax(out, dim=1)
        top2_prob, top2_idx = torch.topk(probs, 2)

    top1 = top2_idx[0][0].item()
    top2 = top2_idx[0][1].item()

    if top1 == label.item():
        correct += 1
    total += 1

    #Grad-CAM
    targets1 = [ClassifierOutputTarget(top1)]
    targets2 = [ClassifierOutputTarget(top2)]

    cam1 = cam(img, targets1)[0]
    cam2 = cam(img, targets2)[0]
    campp1 = cam_plus(img, targets1)[0]
    campp2 = cam_plus(img, targets2)[0]

    img_np = denorm(img[0])

    vis1 = show_cam_on_image(img_np, cam1, use_rgb=True)
    vis2 = show_cam_on_image(img_np, cam2, use_rgb=True)
    vis3 = show_cam_on_image(img_np, campp1, use_rgb=True)
    vis4 = show_cam_on_image(img_np, campp2, use_rgb=True)

    ref1 = load_ref(class_to_image[top1])
    ref2 = load_ref(class_to_image[top2])

    #Plot
    fig, ax = plt.subplots(1, 7, figsize=(28,5))

    ax[0].imshow(img_np)
    ax[0].set_title(f"GT: {class_names[label.item()]}\nTop1: {class_names[top1]}\nTop2: {class_names[top2]}")
    ax[0].axis("off")

    ax[1].imshow(vis1); ax[1].set_title("GradCAM T1"); ax[1].axis("off")
    ax[2].imshow(vis2); ax[2].set_title("GradCAM T2"); ax[2].axis("off")
    ax[3].imshow(vis3); ax[3].set_title("GradCAM++ T1"); ax[3].axis("off")
    ax[4].imshow(vis4); ax[4].set_title("GradCAM++ T2"); ax[4].axis("off")
    ax[5].imshow(ref1); ax[5].set_title("Ref T1"); ax[5].axis("off")
    ax[6].imshow(ref2); ax[6].set_title("Ref T2"); ax[6].axis("off")

    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_FOLDER, f"{idx:04d}.png"))
    plt.close()

#stats becase needed
print(f"Test Accuracy: {correct / total:.4f}")