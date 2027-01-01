# tinyasr-mac · Apple Silicon용 한국어 음성 인식 미세조정

[TinyASR](https://huggingface.co/TelegramMessenger/TinyASR)의 한국어 미세조정 경로를 Rust와 Apple MLX로 이식한 비공식 프로젝트다. 짧은 음성과 교정문을 짝지어 가중치를 업데이트하고 저장한 후보를 원본 전사 엔진으로 다시 읽는다.

인터뷰나 질의응답에서 빠진 말이 있는지 확인하려면 `draft --conversation`을 쓴다. 0.5.0에서 `--verbatim`을 함께 켜면 한 음절 응답과 말 사이의 짧은 머뭇거림도 다시 듣고 별도 파일에 복원 후보로 제안한다. 기본 초안은 유지한다. 개인 용어는 각자가 준비하고 입력과 가중치는 로컬에 둔다.

서울말 인터뷰 22명에서 면접자 음성을 남기고 주 화자의 짧은 말 23,316개를 확인했다. 0.4.0 대화 복원본과 비교해 0.5.0에서 `--verbatim`을 켠 복원본은 **2초 이하 포착률이 56.14%에서 56.69%로** 올랐다. 새로 잡은 128개 중 105개가 한 글자였다. 웃음을 말로 인식하거나 편집 자막에 없는 소리를 넣을 수 있다. 읽기용 자막을 만들 때는 먼저 기본 대화 모드를 써 본다.

[0.5 한국어 비교와 한계](docs/heuristics.md) · [대화 검토 방법](docs/conversation.md) · [여러 녹음 채점하기](docs/paired-evaluation.md) · [0.4 기자간담회 비교](docs/conversation.md#040까지의-실제-녹음-결과) · [0.3 검증 기록](docs/cli-validation.md)

이전 학습 기능 검증에서는 Apple M4에서 공개 한국어 표본으로 디코더를 학습했다. 3번째 업데이트 후 재개한 모델과 7번 연속 업데이트한 모델의 FP32 텐서 574개와 배포 파일이 일치했다. 검증용 8개 발화에서 원본, 일반 디코더 학습, 양자화 인식 디코더 학습의 문자 오류율은 모두 1.66%였다. [측정 조건과 제한](docs/validation.md)을 함께 확인한다.

[0.2.0 최적화 전후의 실행 시간 비교](docs/performance.md)는 초안 생성, 학습 명령 전체, 업데이트와 평가를 각각 측정한다. [정확성 검사와 반례](docs/invariants.md)에 중복 토큰의 Metal 기울기, 시간 경계, 검수·재개 조건과 수식 검증 범위를 정리했다.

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
- 자동 초안에는 `"origin":"draft"`가 붙는다. 검수 표시가 빠지거나 false 또는 null인 초안은 check, train, test에서 거부한다. 0.1에서 생성한 초안도 기존 ID·그룹·길이·체크섬이 유지되면 같은 규칙을 적용한다. 직접 만든 정답은 origin과 reviewed를 생략할 수 있다. 검수 전 줄은 별도 파일에 보관한다.

### 개인 용어와 누락 의심 구간

사용할 용어를 UTF-8 텍스트 파일에 한 줄에 하나씩 적는다. 개인 파일은 저장소 밖에 두는 것을 권장한다. 빈 줄과 중복은 제거한다. 파일은 64 KiB 이하, 구절당 256바이트 이하, 최대 64개다. 용어 검사와 복원은 각각 선택할 수 있다. 아래 예시에는 두 기능을 함께 썼다.

~~~sh
"$bin" hotwords --file "$HOME/Documents/my-terms.txt"
"$bin" draft --audio runtime/my/lecture.wav --group session-01 \
  --hotwords "$HOME/Documents/my-terms.txt" \
  --out runtime/my/lecture-draft.jsonl \
  --pause-review runtime/my/lecture-review.jsonl \
  --recover-out runtime/my/lecture-proposed.jsonl
~~~

- `hotwords`는 배포 파일에서 어휘표를 읽어 유효한 줄 수(`eligible`)와 중복·제외 줄 번호를 보고한다. `one_token`은 한 토큰, `over_12_tokens`는 길이 초과, `not_encodable`은 표현 불가다. `--run 실험명`을 주면 원본과 학습 후보를 각각 확인한다. `--strict`는 어느 한 모델에서라도 제외된 고유 구절이 있으면 실패한다. 적용 가능한 구절이 0개인 경우 draft와 test도 경고한다. 힌트로 쓸 수 있다는 판정만으로 실제 인식을 보장할 수는 없다.

- `--hotwords`는 현재 실행에서만 빔 탐색에 힌트를 준다. 첫 전사, 공백 재시도, 기본 검토용 전사에 같은 목록을 쓴다. `--verbatim`에서 새 제안을 확인할 때는 그 용어 목록을 끄고 다시 인식한다. 생략하면 힌트 없이 실행한다. [고정 엔진](https://github.com/dkaraush/tinyasr/blob/c2e03f26442ab2e4b9e14c3919a85eede2f86d84/src/context.rs#L52-L87)이 해당 모델에서 2~12개 토큰으로 표현할 수 있는 구절만 반영한다. 어휘를 확장하거나 모델을 학습하지 않는다.
- CLI는 용어 목록이나 경로를 로그·평가 보고서에 보관하지 않는다. 인식된 용어는 초안과 검토용 전사에 실제로 나타날 수 있다. 이 출력도 비공개로 관리한다. 저장소에서 `runtime/`, `runs/`, `*.txt`, `*.jsonl` 등을 Git 추적 대상에서 제외한다.
- `--pause-review`는 첫 전사에 0.32초 이상 빠진 말소리가 있는지 살핀다. 음성 활동 감지기(Silero VAD)가 0.8초 이상 쉼을 감지한 곳에서 구간을 나누고, 누락이 의심되는 구간만 최대 12초씩 다시 인식한다. 원본 초안과 2초 공백 재시도 결과는 그대로 유지한다.
- 누락 판정은 32ms짜리 완전한 프레임 10개가 연속으로 원래 초안 밖에 있는지 검사한다. 중간에 검토 구간 경계가 있으면 양쪽 구간을 모두 제시할 수 있다. 실제 누락 여부는 원음을 듣고 판단한다.
- 별도 검토용 JSONL에는 `start`, `duration`, 겹치는 초안의 `draft_ids`와 대체 전사 `alternative`가 들어 있다. 검토할 구간이 없으면 빈 파일이 생긴다. 대체 전사가 비어 있어도 원음을 확인한다. 시간이 겹친 ID를 전부 교체하면 앞 문장이 지워질 수 있다. 이 검토 파일은 학습 입력으로 사용할 수 없다.

#### 질의응답에서 짧은 말 찾기

~~~sh
"$bin" draft --audio runtime/my/lecture.wav --group session-01 \
  --conversation --out runtime/my/talk.jsonl \
  --pause-review runtime/my/talk-review.jsonl \
  --recover-out runtime/my/talk-proposed.jsonl
~~~

- `--conversation`은 `--pause-review`와 함께 쓴다. 기본 누락 검사에 더해 0.512초 이상 쉰 구간이나 파일 양끝을 기준으로 2초 이하의 발화를 찾는다. 초안이 덮지 못한 음성이 0.16초 이상 이어지면 새 검토 후보로 삼는다. 구간마다 전사기를 새로 시작한다. 목소리로 화자를 구별하지는 않는다.
- 0.2초, 0.5초, 1초의 앞뒤 문맥을 더해 복원 후보를 확인한다. 서로 다른 추가 구간 두 곳 이상에서 후보 문구가 확인돼야 별도 복원본에 반영한다. 긴 녹음 전체를 세 번 더 읽지 않는다. 판정과 검수 방법은 [대화 전사 안내](docs/conversation.md)에 있다.
- 짧은 응답과 머뭇거림까지 기록하려면 위 명령에 `--verbatim`을 추가한다. 기존 대화 복원 제안을 먼저 보존하고 보류된 구간만 재확인한다. 제안한 한 글자의 모음이 다르거나 숨소리를 말로 인식할 수 있다. [추가 확인 방식](docs/conversation.md#한-음절과-문장-사이의-누락)을 참고해 앞뒤를 함께 듣는다.
- `--beam`으로 전사 탐색 폭을 2~8 사이에서 바꿀 수 있다. 기본값은 4다. 첫 전사와 재시도, 검토에 모두 같은 값이 적용된다. `--hotwords`와 함께 쓸 수 있다. 빔 폭을 바꾸면 원래 초안도 달라질 수 있다.
- 한 글자 감탄사, 어미, 겹말은 빠질 수 있다. `evidence.status`가 `unstable` 또는 `no_text`인 곳도 들어 본다. 원문과 편집본은 [읽기용 사본과 구간별 평가](docs/conversation.md#읽기용-사본)로 분리한다.

#### 복원본 검수

`--recover-out`은 `--pause-review`와 함께 쓴다. 초안의 ID, 순서, 정규화한 기존 문구를 유지한 별도 JSONL을 만든다. **모든 줄이 미검수 상태다.** 검토 파일의 `proposal.action`을 살펴보고, `proposed_cut`과 경계가 움직인 `boundary_ids`의 음원을 앞뒤까지 듣는다. 원래 초안과 복원본에서 같은 구간을 중복 학습하지 않는다.

| 동작 | 확인할 부분 |
|---|---|
| `extend` | 유일하게 일치한 문장 앞이나 끝을 보충한다. 원래 문구가 짧거나 반복되면 보류한다. |
| `bridge` | 양옆에서 한 번씩만 일치하는 부분을 찾고 그 사이의 새 문구만 넣는다. 기본은 각 6자 이상, `--verbatim`의 추가 확인 시에는 각 4자 이상이면서 합계 12자 이상이다. 단어 시각에 따라 인접 구간의 경계도 조정할 수 있다. |
| `insert` | 기존 초안과 겹치지 않는 빈자리에 새 구간을 제안한다. 새 ID에 `-insert-`가 붙는다. |
| `inspect`, `unchanged` | 자동으로 반영하지 않는다. 대체 전사와 원음을 비교한다. |

추가 문자가 많은 구간부터 듣고 싶다면 선택 도구인 `jq`와 `ffplay`를 쓸 수 있다. 다음 명령은 복원 제안이 있는 행만 골라 동작, 추가 문자 수, 검토 시작 초, 길이(초), 대상 ID를 출력한다. 마지막 줄의 시작 시각과 길이를 원하는 행의 값으로 바꿔 앞뒤 문맥을 듣는다. 자동으로 보류한 `inspect` 행도 따로 확인한다.

~~~sh
jq -sr 'map(select(.proposal.proposed_cut))
  | sort_by(-.proposal.added_chars, .start)[]
  | [.proposal.action, .proposal.added_chars, .start, .duration, .proposal.target_id]
  | @tsv' runtime/my/lecture-review.jsonl
ffplay -nodisp -autoexit -ss 193.328 -t 5.824 runtime/my/lecture.wav
~~~

출력 경로는 로컬 볼륨의 서로 다른 새 `.jsonl` 파일이어야 한다. 전사 전에 하드 링크로 대소문자·유니코드 별칭 등을 점검한다. 모든 파일을 완성한 뒤 검토 파일과 복원본을 먼저 저장하고 마지막에 주 초안을 저장한다. 일반 오류가 나면 이번 실행이 만든 링크만 회수한다. 강제 종료나 정전 시에는 일부 파일이 남을 수 있다.

### 정답 목록

직접 만들 때는 한 줄에 한 발화를 담은 UTF-8 JSONL을 쓴다. 음원 경로는 각 목록 파일이 있는 디렉터리를 기준으로 해석한다.

~~~json
{"id":"s01-001","group":"session-01","audio":"lecture.wav","start":12.5,"duration":3.2,"text":"오늘은 우리나라의 전통 놀이를 소개합니다."}
~~~

- 위 문장은 형식 예시다. 실제 구간에 들리는 말과 맞게 고친다. 학습할 때는 각 문장에 대응하는 음성이 필요하다.
- 한 구간은 0.25~15초, 정답은 1~256토큰이다. 한 문장 안에서 자연스럽게 끊는다. 짧은 파일은 시작 시각과 길이를 생략할 수 있다. 긴 파일은 초 단위로 범위를 지정한다. 원본을 자르거나 덮어쓸 필요가 없다.
- 같은 자리에서 녹음한 파일은 같은 group을 쓴다. **학습·검증·최종 평가에는 서로 다른 녹음을 쓴다.** ID와 그룹명은 양끝 공백을 없애고 NFC로 정규화한다. 한 목록 안의 중복 ID와 목록 간 동일한 파일·오디오 구간·그룹·정규화 문장을 거부한다. 재인코딩한 겹치는 구간은 자동으로 전부 찾기 어려우므로 group을 함께 쓴다.
- 0.3부터는 신호 변화가 큰 위치 주변의 200ms PCM 지문도 비교한다. 같은 소리를 조금 다른 지점에서 자른 경우를 탐지한다. 학습·검증·평가 목록 간 일치와 최종 평가 내부 겹침은 거부한다. 학습 또는 검증 목록 내부에서 같은 파일의 시간이 겹치거나 일부 음성이 일치하면 줄 번호를 경고한다. `check`와 `train`에 `--strict-overlap`을 더하면 이 경고도 오류로 처리한다. 이전 버전의 보고서에는 부분 지문이 없다.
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

`--syllables`를 지정하면 기본 초기화 방식인 `--syllable-init neighbors`가 초성·중성·종성이 비슷한 기존 한글 한 음절 토큰 네 개를 고른다. 해당 행의 임베딩과 출력 가중치를 평균하고, 출력 편향은 이웃 평균에서 2를 뺀 값으로 시작한다. 새 글자가 과도하게 삽입되는지 실제 발화로 확인한다. 0.1의 초기값을 쓰려면 `--syllable-init reserved`를 선택한다. 음절을 추가하지 않으면 두 방식의 차이가 없다.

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

### 가장 좋은 검증 결과 선택

매 에포크가 끝날 때와 학습 완료 시에 배포 형식으로 내보내고 고정 엔진으로 검증 발화를 전사한다. 검증 CER이 낮은 순서, 빈 전사가 적은 순서, 단계가 이른 순서로 후보를 고른다. `--eval-every 3`은 매 세 에포크와 최종 단계에서 평가한다. `--eval-every 0`은 이전 검증 이력을 제외하고 마지막 모델만 평가한다. 검증 비용도 그만큼 달라진다. 최종 평가용 test는 선택에 사용하지 않는다.

`report.json`의 `validation_history`에는 비교한 단계가, `selected_step`에는 선택된 단계가 남는다. `model.safetensors`, `ko.tzf.gz`, `after`와 `validation`은 선택된 모델 기준이다. `steps`와 Adam 재개 파일은 마지막 업데이트를 가리킨다. 이전 단계가 선택되면 재개 파일에 그 후보의 학습 대상 가중치도 보관한다. 더 이른 시점이 선택되더라도 원본 모델보다 좋아졌는지는 검증 결과에서 따로 확인한다.

### 캐시와 양자화 인식 학습

- `--scope joiner`와 `--scope decoder`에서는 고정된 인코더 출력을 실행 중 메모리에서 재사용한다. `--cache-mib`의 기본값은 128, 최댓값은 512다. 0이면 끈다. 메모리 한도를 넘는 발화는 디스크 캐시가 없으면 다시 계산한다. 캐시를 써도 WAV 구간을 다시 읽어 변경 여부를 검사한다. 인코더를 갱신하는 last와 full에서는 자동으로 끈다.
- `--disk-cache-mib 512`로 여러 실행에 걸쳐 최대 512 MiB를 재사용할 수 있다. 기본값은 0이고 최대 4096 MiB다. 고정 인코더인 joiner와 decoder만 지원한다. 기존 항목을 자동 삭제하지 않으며 지정한 한도나 저장 공간 여유를 넘으면 추가 쓰기를 생략한다. CPU와 Metal, QAT 여부, 모델·입력·처리 코드가 다른 항목은 섞지 않는다.
- 캐시 파일은 음성에서 파생된 비공개 자료다. `runs/.encoder-cache-v1/`에 저장한다. `"$bin" cache info`로 개수와 바이트를 보고 `"$bin" cache clear`로 해당 캐시만 지울 수 있다. 무결성 검사가 실패하면 다시 계산한다. `report.json`의 `encoder_cache.disk`에 조회·기록·손상 건수가 남는다.
- 선택 옵션 `--qat`는 배포 모델에서 양자화하는 행렬 166개에만 INT4·INT8 반올림과 FP16 스케일 저장을 모사한다. 순전파와 역전파에 모사 가중치를 사용하고, 그 기울기를 FP32 원본 가중치에 그대로 전달한다(STE). Adam 상태와 최종 학습 파일은 FP32다. 이 옵션은 학습을 느리게 할 수 있다. 일반 학습의 손실과 직접 비교하지 말고 내보낸 모델로 검증한다.

### 중단과 재개

`--save-every N`은 N번 업데이트할 때마다, 그리고 마지막 업데이트 직후 최신 상태를 저장한다. 기본값은 100이며 0이면 정기·최종 저장을 끈다. `--stop-after STEP`은 지정한 누적 단계에서 체크포인트를 저장하고 최종 내보내기 전에 정상 종료한다. 에포크 경계에 예약된 검증은 수행한다. STEP은 이전 체크포인트보다 크고 최종 단계보다 작아야 한다.

아래는 28개 공개 학습 발화, 배치 4, 총 7회 업데이트에서 3회 후 멈추고 이어가는 예다. 먼저 아래 [공개 표본](#재현용-공개-표본)을 준비한다.

~~~sh
"$bin" train --train runtime/fleurs/train.jsonl --valid runtime/fleurs/dev.jsonl \
  --run part-01 --batch 4 --epochs 1 --save-every 2 --stop-after 3
"$bin" train --train runtime/fleurs/train.jsonl --valid runtime/fleurs/dev.jsonl \
  --run part-02 --batch 4 --epochs 1 --resume part-01
~~~

- `--resume`에는 이전 실험 이름, `--run`에는 새 이름을 넣는다. 중단된 실험에 유효한 `resume.json`이 있으면 마지막으로 저장된 단계부터 복원할 수 있다. 원래 폴더는 그대로 둔다. 검증 이력이 없는 0.2 체크포인트도 읽는다. 재개 지점이 검증 주기에 해당하면 그 모델부터 평가하며 이미 지나간 후보는 복원하지 않는다.
- `--epochs`는 처음부터 세는 총 목표다. 데이터와 목록 파일, 장치, scope, 추가 음절과 초기화 방식, QAT, seed, batch, lr이 이전과 같아야 한다. 캐시 크기와 저장 주기는 바꿀 수 있다. 시드로 셔플을 재현하고 완료한 배치를 건너뛴다. 이전 목표를 이미 채웠다면 같은 목표로 다시 내보내거나 더 큰 목표까지 이어서 학습할 수 있다.
- 학습 대상 가중치와 Adam의 1·2차 모멘트를 저장한다. 새 파일을 동기화하고 `resume.json`을 교체한 뒤 같은 실행에서 만든 직전 상태만 정리한다. 0.1의 최종 가중치에는 Adam 상태가 없어 재개할 수 없다. 기존 완료 모델은 draft와 test에서 읽을 수 있다.

draft, train, test는 `~/Library/Application Support/LocalAI/resources/heavy.lock` 파일 잠금, AC 전원, 가용 메모리 3.5 GiB, 디스크 여유 40 GiB를 확인한다. 대기하려면 --wait를 붙인다. 학습 결과를 저장하기 직전에는 출력 공간을 포함해 41 GiB 이상을 확인한다. 프로세스의 RSS를 표본 관찰해 3 GiB에서 중단하며 MLX 메모리를 별도로 기록한다. 두 수치에는 중복이 있어 합산하지 않는다. 잠금 파일은 필요할 때 생성한다. 별도 LocalAI 서비스 설치는 필요 없다.

## 산출물과 검토

학습 출력은 새 runs/실험명/ 아래에 생긴다. 기존 이름을 재사용하지 않는다.

| 파일 | 내용 |
|---|---|
| model.safetensors | 원본 구조를 유지한 FP32 체크포인트. 저장 뒤 다시 읽어 모든 텐서를 대조한다. |
| resume.json, optimizer-*.safetensors | 최신 누적 단계와 SHA-256, 재개용 가중치와 Adam 상태. 정기 저장을 끄고 중단하지 않으면 생기지 않는다. |
| tokens.json | 후보의 토큰 번호와 표기. 선택한 추가 음절까지 포함한다. |
| ko.tzf.gz | 공식 실행 형식의 후보. 지정하지 않은 텐서, 설정, 어휘는 배포본 바이트를 유지한다. |
| report.json | 저장과 검증이 끝난 뒤 생기는 완료 기록. 입력 지문, 설정, 전후 토큰당 손실, 검증 CER, 시간, 메모리, 출력 SHA-256이 들어 있다. |
| test.json | 분리해 둔 음성의 1회 평가. 이 결과를 보고 재조정하면 새 평가용 녹음이 필요하다. |

report.json이 없으면 아직 전사 후보로 쓸 수 없다. `steps`는 누적 업데이트 수다. `resumed_from_step`은 재개 지점이고 `train_time_s`는 이번 실행에서 업데이트에 사용한 시간이다. 모델 로드, 전후 손실 측정, 저장, 중간·최종 전사는 제외한다. 재개 시 before에 복원 직후 손실을 기록한다. 실험 폴더에는 입력 지문이 있으므로 비공개로 유지한다.

test 명령에 --show-changes를 추가하면 정규화한 전사가 달라진 구간의 번호, 정답, 기존 전사와 후보 전사를 로컬 표준 오류로 출력한다. 기본값은 집계만 남긴다.

검증과 평가 모두 같은 원본 WAV 구간을 기본 빔 폭 4와 VAD로 전사한다. 기본 설정에서는 문맥 힌트와 TinyPar를 끈다. 정답과 전사를 NFC로 정규화하고 공백·문장부호를 제외한 문자와 숫자를 비교한다. CER은 전체 편집 횟수를 전체 정답 문자 수로 나눈 값이다. 빈 전사도 누락에 포함한다. 학습 손실이 줄어도 새 녹음에서 지명·인명·문장 누락이 개선되는지는 별도로 들어 보고 판단한다.

초안 생성에는 최대 4개 스레드를 사용한다. 비교할 때는 원본과 후보가 최대 4개의 계산 스레드를 함께 쓴다. 발화가 여러 개면 먼저 끝난 스레드가 다음 발화를 맡고, 한 개면 모델당 최대 2개 스레드로 계산한다. 용어 적용 전후에 로드된 모델을 재사용하며 발화별 디코더와 음성 감지 상태는 매번 새로 만든다. 모델 두 개가 동시에 메모리에 올라가는 동안에도 자원 제한을 유지한다.

평가 전에 확정한 개인 용어 목록으로 비교하려면 **처음 test를 실행할 때** `--hotwords "$HOME/Documents/my-terms.txt"`를 추가한다. 힌트 없는 결과를 그대로 남기고 원본·후보에 같은 목록을 적용한 두 번째 비교를 `test.json`의 `with_hotwords`에 추가한다. 이 옵션은 `--show-changes`와 함께 쓰지 않는다. 최종 평가 자료를 듣고 용어를 골랐다면 다른 녹음으로 다시 검증한다.

## 재현용 공개 표본

[Google FLEURS 한국어](https://huggingface.co/datasets/google/fleurs/tree/70bb2e84b976b7e960aa89f1c648e09c59f894dd/data/ko_kr)에서 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)에 따라 원본 문장과 WAV 일부를 선택한다. 원본 train, dev, test를 유지한다. 개발·성능 확인용으로 train과 dev만 받으려면 `python3 tools/fleurs.py --train-dev-only`를 쓴다. 이때는 아래 마지막 test 명령을 생략한다. 각 압축 파일의 순서대로 한국어 및 기본 문장 부호로 구성된 10초 이하 발화를 문장 ID당 하나씩 받는다. 선택 결과와 음성 체크섬이 고정돼 있다. 짧은 공개 표본으로 구현과 호환성을 확인하는 실험이다.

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
- 원본 레시피의 분산 학습, 가지치기 TDT, 보조 손실, 서로 다른 문맥 길이의 무작위 선택, 잡음 증강, 체크포인트 평균과 다른 언어·Zipformer는 지원 범위에서 제외했다. 보조 학습 헤드 네 텐서는 원본을 보존한다.

## 라이선스와 출처

이 소스 코드는 [Apache License 2.0](LICENSE)에 따라 배포한다. [NOTICE](NOTICE)에 원본 출처와 변경 범위를 표시했다. 연산에는 [mlx-rs](https://github.com/oxiglade/mlx-rs)를 사용한다. 모델, 전사 엔진 소스, 외부 라이브러리, 녹음과 전사 데이터는 이 저장소에 포함되지 않는다. 다운로드하는 각 자료에는 해당 자료의 이용 조건이 적용된다.

## 개발 검증

모델을 불러오지 않는 검사도 고정한 엔진 소스가 필요하다. ./tools/prepare.sh --source-only로 소스만 먼저 준비할 수 있다.

~~~sh
cargo fmt --check
cargo clippy --release --locked --all-targets --no-deps -- -D warnings
cargo test --release --locked -- --test-threads=1
python3 -m unittest discover -s tests -p 'test_*.py' -q
~~~

모델과 FLEURS를 준비하면 `cargo test --release --locked --test workflow -- --ignored --test-threads=1`로 실제 CLI를 검사할 수 있다. 임시 폴더에서 공개 학습용 발화만 사용해 QAT, 두 번째 에포크 중단·재개, 빔 폭 8에서 대화 검토와 개인 용어 적용, 검수 누락 거부를 검사한다.

아래는 개발용 대조 절차다. 실제 학습과 전사에는 이 Python 환경을 쓰지 않는다. CPU 기준값은 고정된 공식 PyTorch 정의와 합성 잡음 한 건으로 만든다. 이 경로에서 사용하지 않는 k2와 icefall 등의 import를 대체한다. 한국어 가중치 전체를 읽어 평가 모드에서 순전파와 TDT 역전파를 실행한다.

~~~sh
./tools/prepare.sh
python3 tools/fleurs.py --train-dev-only
python3.14 -m venv runtime/ref
runtime/ref/bin/python -m pip install --only-binary=:all: \
  torch==2.16.0 safetensors==0.8.0 numpy==2.6.0 \
  sentencepiece==0.2.3 kaldi-native-fbank==1.24.0
runtime/ref/bin/python tools/torch_reference.py
cargo test --release --locked -- --ignored --test-threads=1 --nocapture
~~~

기준 파일 runtime/reference.safetensors가 있으면 재생성을 생략한다. 비교할 때 필터뱅크 차이와 네트워크 차이를 분리한다. 같은 필터뱅크 입력으로 인코더·디코더·손실과 570개 텐서의 기울기를 대조한다. CPU 경로를 비교하려면 `TINYASR_TEST_DEVICE=cpu cargo test --release --locked parity::torch_parity -- --ignored --exact --nocapture`를 사용한다.

joiner와 last 범위는 같은 기준값의 해당 기울기를 비교한 뒤 고정한 가중치가 바뀌지 않는지 검사한다. 미학습 가중치의 재양자화 결과가 배포본과 일치하는지도 검사한다. 선택 음절 검사는 합성 입력으로 임베딩·출력 행 갱신과 공식 엔진 로드를 확인한다. 별도 검사에서 메모리 안의 출력 편향을 일시적으로 크게 만들어 23번 음절이 전사문까지 전달되는지 확인한다. 이 검사는 FLEURS 학습 음성 한 건으로 음성 감지를 작동시키며 후보에는 영향을 주지 않는다. 실제 발음 인식률은 별도 검증이 필요하다.
