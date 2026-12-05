# mediflow-datasets 브랜치 정리 · 2026-12-05

2026-12-06 KST 검증. 기존 초안 PR #2를 통해 CI 수정을 병합했다. 원격 작업 브랜치의 최종 커밋을 태그로 보관하고 삭제한 직후 브랜치 수는 **2개 → 1개**였다. 이 시점에 남은 브랜치는 `main`이고 열린 PR은 0건이었다. 이후 생성하는 정리 기록용 PR과 README 검토 PR은 이 집계 이후의 작업이다.

| 브랜치 | 분류 | 조치 | 백업 태그 | 관련 PR | 근거 |
| --- | --- | --- | --- | --- | --- |
| `main` | 기본 | PR 병합 | 해당 없음 | [#2](https://github.com/Phjrab/mediflow-datasets/pull/2) | `05fb39c`에서 병합 커밋 `74349fd`로 이동했다. |
| `copilot/fix-github-actions-job` | OPEN → MERGED | 기존 PR 병합 후 삭제 | [archive/copilot/fix-github-actions-job](https://github.com/Phjrab/mediflow-datasets/tree/archive/copilot/fix-github-actions-job) | [#2](https://github.com/Phjrab/mediflow-datasets/pull/2) | 시작 시점 `9ee9408`, 고유 커밋 2개, main에만 있던 커밋 11개. 최종 tip과 원격 태그가 `d773f3321c82f744b58d441ffaa990d93704cf66`로 일치했다. |

## CI 실패와 충돌 해결

두 브랜치의 기존 워크플로 파일은 Git blob `5be86b6`으로 동일했다. Ubuntu와 Python 3.12에서 dev 의존성을 설치하고 Ruff와 전체 pytest를 실행했다. 원래 브랜치의 push와 PR 검사는 모두 실패했고 GitHub가 해당 실행의 단계별 결과를 제공하지 않았다. [브랜치 push 검사](https://github.com/Phjrab/mediflow-datasets/actions/runs/35626122674) · [기존 PR 검사](https://github.com/Phjrab/mediflow-datasets/actions/runs/35626130277)

PR의 유일한 파일 변경은 노트북 ZIP에 저장된 보고서 체크섬 네 개였다. main은 그 ZIP을 삭제하고 보존된 패키지와 보고서를 검사하도록 테스트를 변경했다. 줄바꿈 차이를 처리한 후 CI가 통과했다. 이 이력에 따라 병합 커밋 `3337bff`에서 ZIP 삭제를 유지했다. [ZIP 삭제](https://github.com/Phjrab/mediflow-datasets/commit/acadeb8e7f1b16393fef9e3e501dec2428ca2dd2) · [대체 테스트](https://github.com/Phjrab/mediflow-datasets/commit/d3a11d4c7573ee73ac4af66acc53c4558dad1a88) · [통과 기록](https://github.com/Phjrab/mediflow-datasets/actions/runs/36452750956)

정리 시작 시 main은 설치와 Ruff를 통과했지만 스마트폰 테스트가 `cryptography`를 가져오는 단계에서 pytest가 종료됐다. PR #2에서 CI가 프로젝트의 `dev`·`smartphone` 의존성을 함께 설치하도록 했다. 러너는 테스트 코드, 모델 가중치, 보고서 등 검증용 경로만 받아 전체 pytest를 실행한다. 첫 시도에서 모델 목록 파일을 빠뜨려 덮어쓰기 방지 테스트 1건이 실패했다. 해당 파일을 포함하고 같은 테스트를 로컬에서 재검증했다. [main의 실패 작업](https://github.com/Phjrab/mediflow-datasets/actions/runs/46243462889/job/141285224790) · [첫 수정의 실패 작업](https://github.com/Phjrab/mediflow-datasets/actions/runs/47533557153/job/145715906112)

## 검증 결과

- 최종 커밋의 PR 및 push CI 모두 성공. PR 검사에서 **278개 통과, 3개 건너뜀**. 건너뛴 세 건은 선택 의존성 `pandas`를 사용하는 노트북 테스트다. [PR CI](https://github.com/Phjrab/mediflow-datasets/actions/runs/47533964576) · [push CI](https://github.com/Phjrab/mediflow-datasets/actions/runs/47533959463)
- macOS arm64, Python 3.13.2에서 Ruff로 `src`·`tests`의 Python 파일 141개를 검사했다. 합성 입력 20건이 통과했다. 아카이브 복원·무결성 5건, 실제 지문 검사 함수에 생성 파일을 넣은 5건, 스마트폰 외형 9건, 암호화 번들 검증 1건이다. 이후 모델 목록을 추가하고 덮어쓰기 방지 테스트 1건도 통과했다.
- 원본 촬영 이미지와 노트북 ZIP을 내려받거나 게시하지 않았다. 원격 태그를 먼저 push한 뒤 태그와 브랜치가 같은 커밋을 가리키는지, 해당 커밋이 main의 조상인지, 열린 PR이 브랜치를 사용하는지 다시 확인했다. 확인한 tip에 조건을 걸어 브랜치를 삭제했다.

원래 작업 브랜치의 보류 항목과 사용자 결정 사항은 없다.
