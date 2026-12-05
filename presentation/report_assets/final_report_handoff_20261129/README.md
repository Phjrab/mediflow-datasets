# MediFlow 기말 발표와 보고서

2026-11-29. 촬영 환경 적응과 MediFlow VLM 추가 학습을 기말 발표와 보고서에 옮길 때 사용하는 자료다. Word 원고 마지막 쪽의 캡처 번호가 발표 그림과 대응한다.

| 폴더 | 자료 | 보관 위치 |
| --- | --- | --- |
| `보고서/` | [MediFlow 기여 정리](보고서/기말_발표와_보고서_요약.md). 촬영·분석부터 장비별 어댑테이션, 최종 Test, VLM 추가 학습과 평가까지. 그림이 들어간 12쪽 편집용 원고는 `Papyrus_기말보고서_MediFlow_기여_정리.docx` | Markdown은 저장소 · Word는 로컬 |
| `발표_그림/` | `MediFlow_기말보고서_캡처_근거.zip`. 발표용 그림 19장, 캡션, 수치, 출처 | 로컬 전달용 ZIP |
| `촬영_예시_로컬/` | 촬영 과정 보강 Word 5쪽, 참여자별 환경 조사 사진의 국소 영역과 촬영 도구 캡처를 담은 발표 그림 8장 ZIP | 로컬 · 참여자 공유 동의 범위 확인 |
| `Colab_학습곡선_원본/` | 실행 결과에서 확인한 원본 PNG 8장과 파일별 검증 안내. 아래 `results/` 파일을 그대로 복사한 자료 | 로컬 복사본 · 원본은 저장소 |

## Colab 학습곡선 원본

| 포함 범위 | 저장소에 보존한 원본 |
| --- | --- |
| 기존 장비 3차 · 피부, 웹캠 얼굴, 두피 | [3차 원본](../../../results/camera_adaptation_stage3_20261110/stage3_learning_curves.png) |
| 기존 장비 4차 · 피부, 웹캠 얼굴, 두피 | [4차 원본](../../../results/camera_adaptation_stage4_before_refit_20261111/plots/learning_curves.png) |
| 스마트폰 1차 · 초기와 선정 모델 | [초기 모델](../../../results/smartphone_web_skin_adaptation_20261112/stage1_basic/learning_curves.png), [선정 모델](../../../results/smartphone_web_skin_adaptation_20261112/stage1_selected/learning_curves.png) |
| 스마트폰 2∼4차 | [2차](../../../results/smartphone_web_skin_adaptation_20261112/stage2/learning_curves.png), [3차](../../../results/smartphone_web_skin_adaptation_20261112/stage3/learning_curves.png), [4차 · 최종 선정](../../../results/smartphone_web_skin_adaptation_20261112/stage4/learning_curves.png) |
| 스마트폰 추가 5차 | [5차 원본](../../../results/smartphone_joint_adaptation_20261112/stage5/learning_curves.png) |

기존 장비 [1차](../../../results/camera_adaptation_stage1_20261110/plots/stage1_learning_curves.png)와 [2차](../../../results/camera_adaptation_stage2_20261110/plots/stage2_learning_curves.png)는 실제 epoch 기록으로 그린 보관 그림이다. Colab 원본 8장, 저장 이력으로 만든 곡선, 발표용으로 다시 구성한 비교 그래프는 각각 출처를 표시한다.

## 발표와 보고서 근거

- 촬영 방식과 사람별 조건 집계, 21회 학습, 모델 패키지는 [카메라 적응 전체 기록](../../../docs/research/camera_adaptation/ADAPTATION_COMPLETION_20261112.md)에 있다.
- 조절값과 영상·특징 분포 거리는 [원본 설정 목록](../adaptation_completion_20261112/README.md)과 [수치 비교](../adaptation_numeric_review_20261112/README.md)에 있다.
- 최종 Test 그림은 [웹캠·현미경 비교](../../../results/camera_adaptation_stage4_test_20261111/plots/test_comparison.png)와 [스마트폰 비교](../../../results/smartphone_final_test_20261112/plots/test_comparison.png)에서 찾는다.
- MediFlow VLM의 783스텝 학습 손실과 312장 결과는 [VLM 평가 보고서](https://github.com/Phjrab/mediflow-medvlm/blob/1e844eeaba76c44b9850313b0ba6d8b313264af2/results/kiosk-heldout-20261128/README.md)와 [원본 학습곡선](https://github.com/Phjrab/mediflow-medvlm/blob/1e844eeaba76c44b9850313b0ba6d8b313264af2/results/kiosk-heldout-20261128/training_loss.png)에 있다.
