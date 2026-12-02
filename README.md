# Chest X-ray Pneumonia Classification: LeNet vs ResNet-50

> 흉부 X선 영상으로 폐렴을 자동 분류하는 두 CNN(직접 설계한 LeNet 계열 vs ImageNet 사전학습 ResNet-50)을 같은 조건으로 비교하고, Grad-CAM으로 판단 근거를 시각화한 프로젝트

**경희대학교 멀티모달 머신러닝개론 텀 프로젝트 (2026.05)** · 개인 프로젝트

<p align="center">
  <img src="assets/gradcam.png" width="420" alt="Grad-CAM"><br>
  <sub>ResNet-50의 Grad-CAM. 폐렴으로 판정한 영상에서 활성화가 폐 실질 안쪽에 모입니다.</sub>
</p>

---

## Highlights

- **같은 조건에서 두 설계 방식 비교:** 처음부터 학습하는 소형 CNN과 사전학습 모델의 전이학습을 같은 데이터, 전처리, 학습량(30 epoch)으로 비교했습니다.
- **클래스 불균형 처리:** 정상:폐렴 = 1:2.9인 데이터에서 `WeightedRandomSampler`와 클래스 가중 cross-entropy(정상 3배)를 함께 적용했습니다.
- **점진적 fine-tuning:** ResNet-50은 처음 10 epoch 동안 마지막 FC 층(52만 파라미터)만 학습하고, 이후 전체 층을 풀어 학습했습니다. 전체 층을 푼 직후 검증 성능이 크게 올랐습니다.
- **해석 가능성:** Grad-CAM으로 모델이 폐 영역을 보고 판단하는지 확인했습니다.

## Data

[Kaggle Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) (Kermany et al., 2018), 소아 흉부 X선 5,856장

<img src="assets/class_distribution.png" width="640">

- 원래의 train 폴더를 8:2로 나눠 학습(4,172장) / 검증(1,044장)으로 사용
- 입력 224×224, ImageNet 평균·표준편차로 정규화
- 학습 증강: 좌우 반전, ±10° 회전, 밝기·대비 변화

## Models

| | LeNet 계열 CNN | ResNet-50 |
|---|---|---|
| 구조 | 합성곱 블록 3개 + FC, 직접 설계 | ImageNet 사전학습, FC만 2클래스로 교체 |
| 학습 파라미터 | 12.0M | 24.0M (처음 10 epoch은 FC 0.5M만) |
| 학습 | Adam (lr 1e-3), StepLR (10 epoch마다 ×0.5), 30 epoch, batch 32 | 동일 |

## Results (검증 세트 1,044장)

| | Accuracy | Sensitivity (폐렴) | Specificity (정상) | AUC-ROC |
|---|---|---|---|---|
| LeNet | 97.41% | 97.50% | 97.17% | 0.9968 |
| **ResNet-50** | **99.14%** | **99.21%** | **98.94%** | **0.9996** |

<img src="assets/confusion_matrix.png" width="640">

- 폐렴을 놓친 경우(False Negative)가 LeNet 19건에서 ResNet-50 6건으로 **68.4% 줄었습니다.** 진단 보조에서는 폐렴을 놓치는 쪽이 더 치명적이라 이 지표를 중요하게 봤습니다.

### 학습 곡선

<img src="assets/learning_curves.png" width="720">

- LeNet은 학습 손실은 꾸준히 줄었지만 검증 손실이 계속 크게 흔들렸습니다.
- ResNet-50은 Epoch 10에서 전체 층을 푼 직후 검증 손실이 급격히 떨어지고 안정적으로 수렴했습니다.

### ROC

<img src="assets/roc_curve.png" width="480">

## Limitations & Lessons

프로젝트를 다시 보면서 결과를 해석할 때 주의할 점을 정리했습니다.

- **검증 세트로 모델 선택과 평가를 함께 했습니다.** 검증 정확도가 가장 높은 epoch의 가중치를 고르고, 같은 검증 세트로 최종 성능을 보고했기 때문에 수치가 낙관적일 수 있습니다. 데이터셋에 따로 있는 테스트 세트(624장)로 최종 평가했어야 합니다.
- **환자 단위가 아니라 영상 단위로 나눴습니다.** 이 데이터셋에는 같은 환자의 영상이 여러 장 있을 수 있어서, 무작위로 나누면 같은 환자가 학습과 검증에 동시에 들어갈 수 있습니다.
- **검증 세트에도 학습용 증강이 적용됐습니다.** `random_split`으로 나눈 두 부분이 같은 `ImageFolder`(학습용 변환)를 공유하기 때문입니다. 검증용 데이터셋을 따로 만들어야 합니다.
- 단일 기관의 소아 데이터라 다른 병원·성인 영상에 일반화된다고 보기 어렵습니다.

## Usage

Google Colab(T4 GPU)에서 셀 단위로 실행하도록 작성했습니다.

1. Kaggle에서 API 토큰(`kaggle.json`)을 발급받습니다. 실행 중 업로드하라는 안내가 나오면 올립니다.
2. [pneumonia_classification.py](pneumonia_classification.py)를 Colab에 옮겨 `# Cell` 단위로 실행합니다. 데이터 다운로드, 학습, 평가, Grad-CAM까지 순서대로 진행됩니다.

## Tech Stack

Python · PyTorch · torchvision · scikit-learn · Grad-CAM · Google Colab

## Reference

D. S. Kermany et al., "Identifying Medical Diagnoses and Treatable Diseases by Image-Based Deep Learning," *Cell*, 2018.
