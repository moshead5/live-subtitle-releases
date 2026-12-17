# 라이브 자막 메이커 업데이트

앱이 실행될 때 `latest.json`을 읽고, 새 버전이면 `app-버전.zip`을 자동으로 받습니다.

- `latest.json`: 최신 버전 정보 (앱이 읽는 파일이므로 이름을 바꾸거나 지우지 마세요)
- `app-*.zip`: 버전별 업데이트 파일
- `source/`: 앱 소스 코드. exe 빌드에는 Noto CJK 글꼴(`app/fonts`)이 추가로 필요합니다.

## 새 버전 올리기

1. `source/app/version.py`의 `VERSION`을 올립니다.
2. `python source/publish.py . "바뀐 점"`을 실행합니다.
3. 바뀐 파일을 커밋해 `main`에 올립니다.
