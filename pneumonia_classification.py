# -*- coding: utf-8 -*-
# Chest X-ray pneumonia classification: LeNet vs ResNet-50 (transfer learning) + Grad-CAM
# Google Colab (T4 GPU) 환경에서 셀 단위로 실행하도록 작성됨

# Cell 1 - GPU 확인

import torch

# GPU 사용 가능 여부 확인
# Colab 상단 메뉴: 런타임 → 런타임 유형 변경 → T4 GPU 선택
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'사용 디바이스: {device}')
if torch.cuda.is_available():
    print(f'GPU 이름: {torch.cuda.get_device_name(0)}')
else:
    print('⚠️  GPU가 감지되지 않았습니다. 런타임 유형을 확인하세요.')

"""#Cell 2-Kaggle 데이터 다운로드"""

from google.colab import files
import os

print("kaggle.json 파일을 업로드하세요")
files.upload()

os.makedirs('/root/.kaggle', exist_ok=True)
os.system('cp kaggle.json /root/.kaggle/')
os.system('chmod 600 /root/.kaggle/kaggle.json')

os.system('kaggle datasets download -d paultimothymooney/chest-xray-pneumonia')
os.system('unzip -q chest-xray-pneumonia.zip -d ./data')
print("✅ 데이터 다운로드 완료!")

"""#Cell 3-라이브러리 import"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, WeightedRandomSampler, random_split
import torchvision.transforms as transforms
from torchvision import models, datasets
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm_plt
from sklearn.metrics import confusion_matrix, roc_auc_score
import seaborn as sns
import cv2
import copy
import os
import warnings
warnings.filterwarnings('ignore')

# 한글 폰트 설정
os.system('apt-get install -y fonts-nanum -qq')
import matplotlib.font_manager as fm
fm.fontManager.addfont('/usr/share/fonts/truetype/nanum/NanumGothic.ttf')
plt.rcParams['font.family'] = 'NanumGothic'
plt.rcParams['axes.unicode_minus'] = False

print("✅ 라이브러리 import 완료")
print(f"PyTorch 버전: {torch.__version__}")

"""#Cell 4-데이터셋 구성 확인"""

data_dir  = './data/chest_xray'
train_dir = os.path.join(data_dir, 'train')
test_dir  = os.path.join(data_dir, 'test')

print("📁 데이터셋 구성")
print("-" * 40)
total = 0
for split in ['train', 'test']:
    split_dir = os.path.join(data_dir, split)
    for cls in ['NORMAL', 'PNEUMONIA']:
        cls_dir = os.path.join(split_dir, cls)
        count = len(os.listdir(cls_dir))
        total += count
        print(f"  {split:5s} / {cls:10s} : {count:5d}장")
print(f"  {'합계':>17s}   : {total:5d}장")

"""#Cell 5-데이터 전처리 및 분할"""

IMG_SIZE   = 224
BATCH_SIZE = 32

# 학습용: Data Augmentation 적용
train_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(),        # 좌우 반전
    transforms.RandomRotation(10),            # ±10도 회전
    transforms.ColorJitter(brightness=0.2,
                           contrast=0.2),     # 밝기·대비 조절
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std =[0.229, 0.224, 0.225])
])

# 테스트용: Augmentation 없이 정규화만
test_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std =[0.229, 0.224, 0.225])
])

# 데이터셋 로드
full_train = datasets.ImageFolder(train_dir, transform=train_transform)
test_ds    = datasets.ImageFolder(test_dir,  transform=test_transform)

# Train 80% / Val 20% 분할
train_size = int(0.8 * len(full_train))
val_size   = len(full_train) - train_size
train_ds, val_ds = random_split(full_train, [train_size, val_size],
                                generator=torch.Generator().manual_seed(42))

print(f"학습 데이터 : {len(train_ds):,}장")
print(f"검증 데이터 : {len(val_ds):,}장")
print(f"테스트 데이터: {len(test_ds):,}장")
print(f"클래스 순서  : {full_train.classes}  (0=NORMAL, 1=PNEUMONIA)")

"""#Cell 6-클래스 불균형 처리"""

# 클래스 불균형 확인
targets = [full_train.targets[i] for i in train_ds.indices]
counts  = np.bincount(targets)
print(f"학습셋 NORMAL   : {counts[0]}장")
print(f"학습셋 PNEUMONIA: {counts[1]}장")
print(f"불균형 비율      : 1 : {counts[1]/counts[0]:.1f}")

# WeightedRandomSampler: NORMAL에 높은 샘플링 가중치 부여
class_weights  = 1.0 / counts
sample_weights = [class_weights[t] for t in targets]
sampler = WeightedRandomSampler(
    weights     = sample_weights,
    num_samples = len(sample_weights),
    replacement = True
)

# DataLoader
train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, sampler=sampler,  num_workers=2)
val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False,    num_workers=2)
test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False,    num_workers=2)

# 클래스 분포 시각화
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, (title, cnts) in zip(axes, [
    ('(a) 학습 데이터', counts),
    ('(b) 테스트 데이터', np.bincount(test_ds.targets))
]):
    bars = ax.bar(['NORMAL', 'PNEUMONIA'], cnts,
                  color=['#4CAF50', '#F44336'], alpha=0.85,
                  edgecolor='black', linewidth=0.5)
    for b in bars:
        ax.text(b.get_x() + b.get_width()/2., b.get_height() + 20,
                str(int(b.get_height())), ha='center', fontweight='bold')
    ax.set_title(f'{title} 클래스 분포', fontsize=13)
    ax.set_ylabel('이미지 수')
    ax.set_ylim(0, max(cnts) * 1.2)
    ax.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig('class_distribution.png', dpi=150, bbox_inches='tight')
plt.show()

"""#Cell 7-샘플 이미지 확인"""

from PIL import Image

def denormalize(tensor):
    mean = np.array([0.485, 0.456, 0.406])
    std  = np.array([0.229, 0.224, 0.225])
    img  = tensor.numpy().transpose(1, 2, 0)
    img  = std * img + mean
    return np.clip(img, 0, 1)

fig, axes = plt.subplots(2, 4, figsize=(14, 7))
class_names = full_train.classes

for row, cls in enumerate(class_names):
    cls_dir = os.path.join(train_dir, cls)
    imgs    = sorted(os.listdir(cls_dir))[:4]
    for col, img_name in enumerate(imgs):
        img = Image.open(os.path.join(cls_dir, img_name)).convert('RGB')
        axes[row][col].imshow(img, cmap='gray')
        axes[row][col].set_title(cls, fontsize=10,
                                  color='green' if cls == 'NORMAL' else 'red')
        axes[row][col].axis('off')

plt.suptitle('X-ray 샘플 이미지\n위: NORMAL (정상)  /  아래: PNEUMONIA (폐렴)',
             fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig('sample_images.png', dpi=150, bbox_inches='tight')
plt.show()

"""#Cell 8-LeNet 모델 정의"""

class LeNet(nn.Module):
    def __init__(self, num_classes=2):
        super(LeNet, self).__init__()

        # 특징 추출부
        self.features = nn.Sequential(
            # Conv Block 1: 3채널 → 6채널
            nn.Conv2d(3, 6, kernel_size=5, padding=2),
            nn.BatchNorm2d(6),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),   # 224 → 112

            # Conv Block 2: 6채널 → 16채널
            nn.Conv2d(6, 16, kernel_size=5),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),   # 111 → 55

            # Conv Block 3: 16채널 → 32채널 (성능 향상을 위해 추가)
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),   # 55 → 27
        )

        # 분류부
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 27 * 27, 512),
            nn.ReLU(),
            nn.Dropout(0.5),   # 과적합 방지
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

lenet = LeNet(num_classes=2).to(device)
total = sum(p.numel() for p in lenet.parameters())
print(f"LeNet 총 파라미터 수: {total:,}개")

"""#Cell 9-ResNet-50 모델 정의"""

def build_resnet50(num_classes=2, pretrained=True):
    model = models.resnet50(pretrained=pretrained)

    # 사전학습 레이어 초기 동결
    for param in model.parameters():
        param.requires_grad = False

    # 마지막 FC 레이어만 교체
    in_features = model.fc.in_features   # 2048
    model.fc = nn.Sequential(
        nn.Linear(in_features, 256),
        nn.ReLU(),
        nn.Dropout(0.5),
        nn.Linear(256, num_classes)
    )
    return model

resnet = build_resnet50(num_classes=2, pretrained=True).to(device)

total_p     = sum(p.numel() for p in resnet.parameters())
trainable_p = sum(p.numel() for p in resnet.parameters() if p.requires_grad)
print(f"ResNet-50 전체 파라미터     : {total_p:,}개")
print(f"현재 학습 가능한 파라미터   : {trainable_p:,}개 (FC 레이어만)")

"""#Cell 10-학습 함수 정의"""

def train_model(model, train_loader, val_loader,
                model_name, num_epochs=30, lr=1e-3, unfreeze_epoch=10):

    # NORMAL에 3배 가중치 → Sensitivity 향상
    class_w   = torch.tensor([3.0, 1.0]).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_w)
    optimizer = optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()), lr=lr
    )
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)

    best_wts     = copy.deepcopy(model.state_dict())
    best_val_acc = 0.0
    history = {'train_loss': [], 'train_acc': [],
               'val_loss':   [], 'val_acc':   []}

    print(f"\n{'='*55}")
    print(f"  {model_name} 학습 시작  |  총 {num_epochs} Epoch")
    print(f"{'='*55}")

    for epoch in range(num_epochs):

        # ResNet: unfreeze_epoch부터 전체 레이어 학습
        if model_name == 'ResNet-50' and epoch == unfreeze_epoch:
            print(f"\n[Epoch {epoch}] 🔓 전체 레이어 Unfreeze — Fine-tuning 시작")
            for param in model.parameters():
                param.requires_grad = True
            optimizer = optim.Adam(model.parameters(), lr=lr * 0.1)
            scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)

        # 학습
        model.train()
        t_loss, t_correct = 0.0, 0
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss    = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            t_loss    += loss.item() * inputs.size(0)
            _, preds   = torch.max(outputs, 1)
            t_correct += (preds == labels).sum().item()

        train_loss = t_loss    / len(train_loader.dataset)
        train_acc  = t_correct / len(train_loader.dataset)

        # 검증
        model.eval()
        v_loss, v_correct = 0.0, 0
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs   = model(inputs)
                loss      = criterion(outputs, labels)
                v_loss   += loss.item() * inputs.size(0)
                _, preds  = torch.max(outputs, 1)
                v_correct += (preds == labels).sum().item()

        val_loss = v_loss    / len(val_loader.dataset)
        val_acc  = v_correct / len(val_loader.dataset)

        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        scheduler.step()

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_wts     = copy.deepcopy(model.state_dict())

        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"  Epoch [{epoch+1:2d}/{num_epochs}] "
                  f"Train Loss: {train_loss:.4f}  Acc: {train_acc:.4f} | "
                  f"Val Loss: {val_loss:.4f}  Acc: {val_acc:.4f}")

    print(f"\n✅ 최고 검증 정확도: {best_val_acc:.4f}")
    model.load_state_dict(best_wts)
    torch.save(model.state_dict(), f'{model_name}_best.pth')
    print(f"💾 모델 저장: {model_name}_best.pth")
    return model, history

print("학습 함수 준비 완료")

"""#Cell 11-학습 실행"""

# LeNet 학습 (약 5~10분)
lenet, lenet_hist = train_model(
    lenet, train_loader, val_loader,
    model_name='LeNet', num_epochs=30, lr=1e-3
)

# ResNet-50 학습 (약 10~20분)
resnet, resnet_hist = train_model(
    resnet, train_loader, val_loader,
    model_name='ResNet-50', num_epochs=30, lr=1e-3, unfreeze_epoch=10
)

"""#Cell 12-학습 곡선 시각화"""

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

titles = ["(a) LeNet Loss", "(b) LeNet Accuracy", "(c) ResNet-50 Loss", "(d) ResNet-50 Accuracy"]
histories = [lenet_hist, lenet_hist, resnet_hist, resnet_hist]
metrics  = [("train_loss","val_loss"), ("train_acc","val_acc"),
            ("train_loss","val_loss"), ("train_acc","val_acc")]

for ax, title, hist, (train_key, val_key) in zip(axes.flatten(), titles, histories, metrics):
    ax.plot(hist[train_key], label="Train", linewidth=2)
    ax.plot(hist[val_key],   label="Val",   linewidth=2)
    ax.set_title(title, fontsize=13)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss" if "Loss" in title else "Accuracy")
    ax.legend()
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("learning_curves.png", dpi=150)
plt.show()

"""#Cell 13- 평가 함수 및 실행"""

from sklearn.metrics import confusion_matrix
import seaborn as sns

def get_predictions(model, loader):
    model.eval()
    all_preds, all_labels, all_probs = [], [], []
    with torch.no_grad():
        for inputs, labels in loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            probs = torch.softmax(outputs, dim=1)[:, 1]
            preds = outputs.argmax(dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
    return np.array(all_labels), np.array(all_preds), np.array(all_probs)

# Best 모델 로드
lenet.load_state_dict(torch.load('LeNet_best.pth'))
resnet.load_state_dict(torch.load('ResNet-50_best.pth'))

lenet_labels,  lenet_preds,  lenet_probs  = get_predictions(lenet,  val_loader)
resnet_labels, resnet_preds, resnet_probs = get_predictions(resnet, val_loader)

class_names = ['NORMAL', 'PNEUMONIA']
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

for ax, labels, preds, title in zip(axes,
    [lenet_labels, resnet_labels],
    [lenet_preds,  resnet_preds],
    ['LeNet', 'ResNet-50']):
    cm = confusion_matrix(labels, preds)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                xticklabels=class_names, yticklabels=class_names)
    ax.set_title(f'{title} Confusion Matrix', fontsize=13)
    ax.set_ylabel('True Label')
    ax.set_xlabel('Predicted Label')

plt.tight_layout()
plt.savefig('confusion_matrix.png', dpi=150)
plt.show()

"""#Cell 14—Confusion Matrix"""

from sklearn.metrics import roc_curve, auc

fig, ax = plt.subplots(figsize=(8, 6))

for labels, probs, name in zip(
    [lenet_labels,  resnet_labels],
    [lenet_probs,   resnet_probs],
    ['LeNet', 'ResNet-50']):
    fpr, tpr, _ = roc_curve(labels, probs)
    roc_auc = auc(fpr, tpr)
    ax.plot(fpr, tpr, linewidth=2, label=f'{name} (AUC = {roc_auc:.4f})')

ax.plot([0,1],[0,1], 'k--', linewidth=1)
ax.set_xlabel('False Positive Rate', fontsize=12)
ax.set_ylabel('True Positive Rate', fontsize=12)
ax.set_title('ROC Curve Comparison', fontsize=14)
ax.legend(fontsize=11)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('roc_curve.png', dpi=150)
plt.show()

"""#Cell 15 — 성능 비교 차트"""

from sklearn.metrics import accuracy_score, recall_score, roc_auc_score

def compute_metrics(labels, preds, probs, model_name):
    acc  = accuracy_score(labels, preds)
    sens = recall_score(labels, preds, pos_label=1)   # Sensitivity (Pneumonia Recall)
    spec = recall_score(labels, preds, pos_label=0)   # Specificity (Normal Recall)
    auc_val = roc_auc_score(labels, probs)
    print(f"=== {model_name} ===")
    print(f"  Accuracy    : {acc:.4f}")
    print(f"  Sensitivity : {sens:.4f}  (Pneumonia Recall)")
    print(f"  Specificity : {spec:.4f}  (Normal Recall)")
    print(f"  AUC-ROC     : {auc_val:.4f}")
    print()
    return acc, sens, spec, auc_val

lenet_metrics  = compute_metrics(lenet_labels,  lenet_preds,  lenet_probs,  "LeNet")
resnet_metrics = compute_metrics(resnet_labels, resnet_preds, resnet_probs, "ResNet-50")

"""#Cell 16— Grad-CAM 구현"""

class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.activations = None
        self.gradients   = None
        target_layer.register_forward_hook(self._save_activation)
        target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, input, output):
        self.activations = output.detach()

    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def generate(self, input_tensor, class_idx=None):
        self.model.eval()
        output = self.model(input_tensor)
        if class_idx is None:
            class_idx = output.argmax(dim=1).item()
        self.model.zero_grad()
        output[0, class_idx].backward()
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = torch.relu(cam)
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        return cam.squeeze().cpu().numpy()

target_layer = resnet.layer4[-1].conv3
gradcam = GradCAM(resnet, target_layer)

"""#Cell 17 — Grad-CAM 시각화"""

def show_gradcam(model, gradcam_obj, loader, num_images=4):
    model.eval()
    fig, axes = plt.subplots(num_images, 2, figsize=(10, num_images * 3))
    class_names = ['NORMAL', 'PNEUMONIA']
    count = 0

    for inputs, labels in loader:
        for i in range(inputs.size(0)):
            if count >= num_images:
                break
            img_tensor = inputs[i:i+1].to(device)
            label = labels[i].item()

            cam = gradcam_obj.generate(img_tensor)

            # Denormalize
            mean = torch.tensor([0.485, 0.456, 0.406])
            std  = torch.tensor([0.229, 0.224, 0.225])
            img_np = inputs[i].clone() * std[:, None, None] + mean[:, None, None]
            img_np = img_np.permute(1, 2, 0).numpy().clip(0, 1)

            cam_resized = np.array(
                Image.fromarray((cam * 255).astype(np.uint8)).resize((224, 224))
            )

            axes[count, 0].imshow(img_np, cmap='gray')
            axes[count, 0].set_title(f'True: {class_names[label]}', fontsize=11)
            axes[count, 0].axis('off')

            axes[count, 1].imshow(img_np, cmap='gray')
            axes[count, 1].imshow(cam_resized, cmap='jet', alpha=0.5)
            axes[count, 1].set_title('Grad-CAM', fontsize=11)
            axes[count, 1].axis('off')

            count += 1
        if count >= num_images:
            break

    plt.suptitle('ResNet-50 Grad-CAM Visualization', fontsize=14)
    plt.tight_layout()
    plt.savefig('gradcam_results.png', dpi=150)
    plt.show()

show_gradcam(resnet, gradcam, val_loader, num_images=4)

"""#Cell 18 — 최종 결과 요약"""

print("=" * 57)
print(f"{'Model':<12} {'Accuracy':>10} {'Sensitivity':>12} {'Specificity':>12} {'AUC':>8}")
print("=" * 57)
for name, m in [("LeNet", lenet_metrics), ("ResNet-50", resnet_metrics)]:
    print(f"{name:<12} {m[0]:>10.4f} {m[1]:>12.4f} {m[2]:>12.4f} {m[3]:>8.4f}")
print("=" * 57)