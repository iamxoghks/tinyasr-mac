# tinyasr-mac · Apple Silicon용 한국어 음성 인식 미세조정

[TinyASR](https://huggingface.co/TelegramMessenger/TinyASR)의 한국어 미세조정 경로를 Rust와 Apple MLX로 이식한 비공식 프로젝트다. 짧은 음성과 교정문을 짝지어 가중치를 업데이트하고 저장한 후보를 원본 전사 엔진으로 다시 읽는다.

Apple M4 16 GiB에서 공개 한국어 음성 236초를 한 번 학습하는 데 디코더는 10.44초, 전체 모델은 15.45초 걸렸다. 초기화·저장·검증 시간은 제외했다. 검증용 음성 8개로 고른 디코더 후보와 원본의 문자 오류율은 별도로 분리한 32개 발화에서 모두 3.09%였다. 이 소규모 실험에서는 인식률 개선을 확인하지 못했다.

## 처음 한 번

Apple Silicon Mac, Rust 1.93 이상, Xcode의 C++ 및 Metal 도구, CMake, Git, curl이 필요하다. 설정과 첫 빌드는 공개 소스와 모델을 내려받는다. 이후 실행 중에는 네트워크와 Python이 필요 없다.

~~~sh
cd tinyasr-mac
./tools/prepare.sh
cargo build --release --locked
bin=./target/release/tinyasr-mac
"$bin" --help
~~~

CMake가 없다면 시스템 환경을 바꾸지 않고 이 폴더에만 준비할 수 있다. 다음 명령 뒤 같은 셸에서 빌드한다.

~~~sh
python3 -m venv runtime/build
runtime/build/bin/python -m pip install --only-binary=:all: cmake==4.5.2
export PATH="$PWD/runtime/build/bin:$PATH"
~~~

준비 스크립트는 엔진 Git 커밋과 모델 파일의 SHA-256을 검사한다. 엔진의 전체 모델 모음은 내려받지 않는다. Rust 바인딩은 MLX 및 MLX-C를 네이티브 라이브러리로 빌드한다. 실행 파일과 함께 MLX의 로컬 Metal 라이브러리 경로를 유지한다.

## 강연 녹음 준비

16 kHz 단일 채널 WAV 파일을 사용한다. PCM 16·24·32비트와 float32를 지원한다. 아래 예시는 사용 권한이 있는 강연 녹음을 기준으로 한다. 변환이 필요하면 FFmpeg로 원본을 보존하며 새 파일을 만든다.

~~~sh
mkdir -p runtime/my
ffmpeg -n -i /path/to/lecture.m4a -vn -ac 1 -ar 16000 -c:a pcm_s16le runtime/my/lecture.wav
"$bin" draft --audio runtime/my/lecture.wav --group session-01 --out runtime/my/train.jsonl
~~~

draft는 긴 녹음을 읽으면서 단어 시각, 쉼, 문장 끝을 이용해 짧은 구간과 전사 초안을 제안한다. 기본 전사기는 배포본이다. 완료된 후보를 보려면 새 출력 파일명과 함께 `--run 실험명`을 쓴다.

- 2초 이상 비어 있는 곳은 원본의 같은 구간을 한 번 따로 인식한다. 추가한 줄의 ID에는 `-retry-`를 표시한다. 그래도 남은 긴 공백은 터미널에 시각을 출력한다. 학습과 평가에는 이 보완 절차를 사용하지 않는다.
- 시간을 지정해 원본을 듣고 시작·끝과 문구를 고친 다음, 확인한 줄의 `"reviewed":false`를 `"reviewed":true`로 바꾼다. 짧은 발화가 빠지거나 잡음에 단어가 붙을 수 있다. 특히 다시 인식한 줄과 공백을 점검한다.
- 미확인 줄은 별도 파일에 남긴다. 미확인 줄이 하나라도 있으면 check, train, test가 중단된다.

직접 만들 때는 한 줄에 한 발화를 담은 UTF-8 JSONL을 쓴다. 음원 경로는 각 목록 파일이 있는 디렉터리를 기준으로 해석한다.

~~~json
{"id":"s01-001","group":"session-01","audio":"lecture.wav","start":12.5,"duration":3.2,"text":"오늘은 우리나라의 전통 놀이를 소개합니다."}
~~~

- 위 문장은 형식 예시다. 실제 구간에 들리는 말과 맞게 고친다. 학습할 때는 각 문장에 대응하는 음성이 필요하다.
- 한 구간은 0.25~15초, 정답은 1~256토큰이다. 한 문장 안에서 자연스럽게 끊는다. 짧은 파일은 시작 시각과 길이를 생략할 수 있다. 긴 파일은 초 단위로 범위를 지정한다. 원본을 자르거나 덮어쓸 필요가 없다.
- 같은 자리에서 녹음한 파일은 같은 group을 쓴다. **학습·검증·최종 평가에는 서로 다른 녹음을 쓴다.** 완전히 같은 파일·오디오 구간·그룹·정규화한 문장이 다른 묶음에 함께 있으면 중단한다. 재인코딩한 겹치는 구간은 자동으로 전부 찾기 어려우므로 group을 함께 쓴다.
- 화자가 실제로 말한 대로 적는다. 대본과 발화가 다를 때는 발화를 우선하고, 빠진 말을 대본에서 가져와 채우지 않는다. 숫자와 기호는 읽은 말로 적는다. 토큰으로 표현할 수 없는 글자가 있으면 해당 줄을 알려준다.
- JSONL의 선택 필드 sha256은 WAV 파일 전체의 SHA-256이다. 음성과 전사는 Git에서 제외한 runtime/ 아래에 보관한다. 평가용 표본은 전사기의 추측을 정답으로 사용하지 않도록 독립적으로 듣고 교정한다.

## 한국어 어휘 검사

~~~sh
"$bin" vocab 밤하늘 가을 달빛 한글
"$bin" vocab 윷판
"$bin" vocab --syllables 윷 윷판
~~~

기본 한국어 모델은 ‘윷판’의 첫 음절을 표현할 수 없다. 기본 설정에서 이런 문장은 학습을 중단시킨다. 실험 옵션 `--syllables 윷`을 check와 train 양쪽에 주면 기존에 비어 있던 23번 행으로 ‘윷’을 학습한다. 여러 음절은 공백 없이 지정한다. 기존 어휘에 없는 음절을 23~31번에 최대 9개까지 순서대로 배정한다.

새 글자는 학습 정답에 실제로 있어야 하며 decoder, last, full 중에서 선택한다. 원본 3,104개 행의 크기와 기존 유효 토큰 번호는 유지한다. 후보의 tokens.json과 TZF 어휘에만 새 매핑을 반영하고 FP32 파일의 메타데이터에도 순서를 기록한다. 이 매핑은 이 포트의 확장이다. 원본 SentencePiece 파일만 읽는 외부 학습 도구에는 새 매핑을 따로 구현해야 한다. 등록은 정확도를 보장하지 않는다.

## 실행

~~~sh
bin=./target/release/tinyasr-mac
"$bin" check --train runtime/my/train.jsonl --valid runtime/my/dev.jsonl
"$bin" train --train runtime/my/train.jsonl --valid runtime/my/dev.jsonl \
  --run lecture-01 --scope decoder --epochs 1 --batch 4 --lr 0.00001
"$bin" test --run lecture-01 --input runtime/my/test.jsonl
~~~

표본이 적으면 기본값인 decoder로 먼저 동작을 확인한다. 표에 적은 수는 선택한 텐서의 원소 수다. 한 번의 업데이트에서 모든 원소가 달라진다는 의미는 없다.

| --scope | 학습하는 부분 | 원소 수 |
|---|---|---:|
| joiner | 음성·문맥 투영, 토큰·지속 시간 출력 | 2,120,229 |
| decoder | 위 범위와 라벨 임베딩·두 문맥 합성곱·한국어 디코더 임베딩 | 4,120,102 |
| last | 위 범위와 마지막 인코더 스택·출력 정규화 | 17,795,206 |
| full | 음성 특징 입력과 인코더 23층을 포함한 추론 경로 전체 | 65,446,433 |

기본 장치는 Metal이다. CPU 경로는 --device cpu로 선택한다. 한 번에 한 발화씩 처리하고 --batch개 발화의 기울기를 누적해 업데이트한다. --seed는 셔플 순서에 쓰인다. 마지막 미완성 배치도 반영한다. 고정된 횟수만 학습한다. 검증과 평가에서 기울기를 갱신하지 않는다.

draft, train, test는 `~/Library/Application Support/LocalAI/resources/heavy.lock` 파일 잠금, AC 전원, 가용 메모리 3.5 GiB, 디스크 여유 40 GiB를 확인한다. 대기하려면 --wait를 붙인다. 학습 결과를 저장하기 직전에는 출력 공간을 포함해 41 GiB 이상을 확인한다. 프로세스의 RSS를 표본 관찰해 3 GiB에서 중단하며 MLX 메모리를 별도로 기록한다. 두 수치에는 중복이 있어 합산하지 않는다. 잠금 파일은 필요할 때 생성한다. 별도 LocalAI 서비스 설치는 필요 없다.

## 산출물과 검토

학습 출력은 새 runs/실험명/ 아래에 생긴다. 기존 이름을 재사용하지 않는다.

| 파일 | 내용 |
|---|---|
| model.safetensors | 원본 구조를 유지한 FP32 체크포인트. 저장 뒤 다시 읽어 모든 텐서를 대조한다. |
| tokens.json | 후보의 토큰 번호와 표기. 선택한 추가 음절까지 포함한다. |
| ko.tzf.gz | 공식 실행 형식의 후보. 지정하지 않은 텐서, 설정, 어휘는 배포본 바이트를 유지한다. |
| report.json | 저장과 검증이 끝난 뒤 생기는 완료 기록. 입력 지문, 설정, 전후 토큰당 손실, 검증 CER, 시간, 메모리, 출력 SHA-256이 들어 있다. |
| test.json | 분리해 둔 음성의 1회 평가. 이 결과를 보고 재조정하면 새 평가용 녹음이 필요하다. |

보고서가 없는 중단된 폴더는 미완성이다. 운영 자동 교체·공개·업로드는 없다. 실험 폴더는 입력 지문을 포함해 비공개로 유지한다.

test 명령에 --show-changes를 추가하면 정규화한 전사가 달라진 구간의 번호, 정답, 기존 전사와 후보 전사를 로컬 표준 오류로 출력한다. 기본값은 집계만 남긴다.

검증과 평가 모두 같은 원본 WAV 구간을 기본 빔 폭 4와 VAD로 전사한다. 문맥 힌트와 TinyPar는 끈다. 정답과 전사를 NFC로 정규화하고 공백·문장부호를 제외한 문자와 숫자를 비교한다. CER은 전체 편집 횟수를 전체 정답 문자 수로 나눈 값이다. 빈 전사도 누락에 포함한다. 학습 손실이 줄어도 새 녹음에서 지명·인명·문장 누락이 개선되는지는 별도로 들어 보고 판단한다.

## 재현용 공개 표본

[Google FLEURS 한국어](https://huggingface.co/datasets/google/fleurs/tree/70bb2e84b976b7e960aa89f1c648e09c59f894dd/data/ko_kr)에서 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)에 따라 원본 문장과 WAV 일부를 선택한다. 원본 train, dev, test를 유지한다. 각 압축 파일의 순서대로 한국어 및 기본 문장 부호로 구성된 10초 이하 발화를 문장 ID당 하나씩 받는다. 선택 결과와 음성 체크섬이 고정돼 있다. 짧은 공개 표본으로 구현과 호환성을 확인하는 실험이다.

~~~sh
python3 tools/fleurs.py
bin=./target/release/tinyasr-mac
"$bin" check --train runtime/fleurs/train.jsonl --valid runtime/fleurs/dev.jsonl
"$bin" train --train runtime/fleurs/train.jsonl --valid runtime/fleurs/dev.jsonl \
  --run fleurs-01 --scope decoder --epochs 1 --batch 4 --lr 0.00001
"$bin" test --run fleurs-01 --input runtime/fleurs/test.jsonl
~~~

## 구현 범위와 원자료

- [공식 학습 예제](https://huggingface.co/TelegramMessenger/TinyASR/blob/0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239/train/README.md)와 같은 한국어 원본 체크포인트와 v5 SentencePiece 인덱스를 사용한다. 배포본의 3,104개 출력 행을 유지한다.
- [Zapformer v10](https://huggingface.co/TelegramMessenger/TinyASR/tree/0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239/train/zapformer_v10)의 전체 문맥 계산을 MLX 연산으로 옮겼다. [Rust 엔진](https://github.com/dkaraush/tinyasr/tree/c2e03f26442ab2e4b9e14c3919a85eede2f86d84)에서 같은 80차원 필터뱅크와 배포용 전사를 그대로 사용한다.
- [TDT 손실](https://huggingface.co/TelegramMessenger/TinyASR/blob/0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239/train/support/tdt/tdt_loss.py)은 지속 시간 0~4, blank 0, sigma 0.05를 사용한다. 모든 정렬 경로를 합산한다. Rust가 로그 공간에서 순방향·역방향 확률을 계산하고, MLX가 그 기울기를 각 블록으로 역전파한다. 배치의 총 정답 토큰 수로 나누고 기울기 노름을 1로 제한한 뒤 Adam으로 업데이트한다.
- [공식 내보내기](https://huggingface.co/TelegramMessenger/TinyASR/blob/0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239/train/export_tzf_zapformer.py)의 투영 배율, 그룹별 INT4·INT8 양자화, FP16 스케일과 정렬을 따른다.
- 원본 레시피의 분산 학습, 가지치기 TDT, 보조 손실, 서로 다른 문맥 길이의 무작위 선택, 잡음 증강, QAT, 체크포인트 평균, 옵티마이저 재개와 다른 언어·Zipformer는 지원 범위에서 제외했다. 보조 학습 헤드 네 텐서는 원본을 보존한다.

## 라이선스와 출처

이 소스 코드는 [Apache License 2.0](LICENSE)에 따라 배포한다. [NOTICE](NOTICE)에 원본 출처와 변경 범위를 표시했다. 연산에는 [mlx-rs](https://github.com/oxiglade/mlx-rs)를 사용한다. 모델, 전사 엔진 소스, 외부 라이브러리, 녹음과 전사 데이터는 이 저장소에 포함되지 않는다. 다운로드하는 각 자료에는 해당 자료의 이용 조건이 적용된다.

## 개발 검증

모델을 불러오지 않는 검사도 고정한 엔진 소스가 필요하다. ./tools/prepare.sh --source-only로 소스만 먼저 준비할 수 있다.

~~~sh
cargo fmt --check
cargo clippy --release --locked --all-targets --no-deps -- -D warnings
cargo test --release --locked -- --test-threads=1
~~~

아래는 개발용 대조 절차다. 실제 학습과 전사에는 이 Python 환경을 쓰지 않는다. CPU 기준값은 고정된 공식 PyTorch 정의와 합성 잡음 한 건으로 만든다. 이 경로에서 사용하지 않는 k2와 icefall 등의 import를 대체한다. 한국어 가중치 전체를 읽어 평가 모드에서 순전파와 TDT 역전파를 실행한다.

~~~sh
./tools/prepare.sh
python3 tools/fleurs.py
python3.14 -m venv runtime/ref
runtime/ref/bin/python -m pip install --only-binary=:all: \
  torch==2.16.0 safetensors==0.8.0 numpy==2.6.0 \
  sentencepiece==0.2.3 kaldi-native-fbank==1.24.0
runtime/ref/bin/python tools/torch_reference.py
cargo test --release --locked -- --ignored --test-threads=1 --nocapture
~~~

기준 파일 runtime/reference.safetensors가 있으면 재생성을 생략한다. 비교할 때 필터뱅크 차이와 네트워크 차이를 분리한다. 같은 필터뱅크 입력으로 인코더·디코더·손실과 570개 텐서의 기울기를 대조한다. CPU 경로를 비교하려면 `TINYASR_TEST_DEVICE=cpu cargo test --release --locked parity::torch_parity -- --ignored --exact --nocapture`를 사용한다.

joiner와 last 범위는 같은 기준값의 해당 기울기를 비교한 뒤 고정한 가중치가 바뀌지 않는지 검사한다. 미학습 가중치의 재양자화 결과가 배포본과 일치하는지도 검사한다. 선택 음절 검사는 합성 입력으로 임베딩·출력 행 갱신과 공식 엔진 로드를 확인한다. 별도 검사에서 메모리 안의 출력 편향을 일시적으로 크게 만들어 23번 음절이 전사문까지 전달되는지 확인한다. 이 검사는 FLEURS 학습 음성 한 건으로 음성 감지를 작동시키며 후보에는 영향을 주지 않는다. 실제 발음 인식률은 별도 검증이 필요하다.
