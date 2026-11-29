**[한국어](#ko) · [English](#en) · [中文](#zh) · [日本語](#ja) · [Oʻzbekcha](#uz) · [Русский](#ru) · [Tiếng Việt](#vi)**

---

<a id="ko"></a>

**[한국어](#ko) · [English](#en) · [中文](#zh) · [日本語](#ja) · [Oʻzbekcha](#uz) · [Русский](#ru) · [Tiếng Việt](#vi)**

---

<a id="ko"></a>

**[한국어](#ko)** · English · 中文 · 日本語 · O'zbekcha · Русский (번역 예정)

---
<a id="ko"></a>
# AI(인공지능) x 비즈니스 #1 인슈어테크_03_회귀모델

건강보험 가입자 1,337명의 나이 · 성별 · BMI · 자녀 수 · 흡연 여부 · 지역으로 1년 의료비(청구 금액)를 맞히는 회귀 모델을 만드는 인터랙티브 교재입니다. 버튼만 눌러 따라 하고, 같은 코드를 Google Colab 에서 그대로 실행할 수 있습니다. 평균의 함정 → 꼬리를 지키는 데이터 정리 → 모델 다섯 개의 곡선 → 여유분과 비용 → 최고 모델을 규칙표로 옮기는 대리모델 → 견적 앱까지 여섯 편입니다. 앞 시리즈: 인슈어테크_01 분류모델 · 02 분류모델_실전.

- 글: 글 · 안상선 ((주)M-Robo 대표)
- 라이선스: CC BY-NC 4.0 (글·코드·그림). 데이터는 원 출처의 조건을 따릅니다.
- 공개 주소: https://adminmrobo.github.io/ai-biz-insurtech-03/ (저장소 이름 `adminmrobo/ai-biz-insurtech-03` 은 가칭 — 바꾸려면 build/kit.py 의 CFG 와 code/common.py 의 REPO_URL 을 고친 뒤 다시 빌드)
- 2부 실전편: https://adminmrobo.github.io/ai-biz-insurtech-04/

## 언어

| 언어 | 폴더 | 상태 |
|---|---|---|
| 한국어 | `/` | 원본 |
| English · 中文 · 日本語 · O'zbekcha · Русский | `en/` `zh/` `ja/` `uz/` `ru/` | 번역 예정 |

페이지 오른쪽 위 언어 상자로 고릅니다. 선택은 브라우저에 기억되고(`it3_lang`), 주소에 `?lang=xx`를 붙여도 됩니다.

## 편 목록

| 편 | 파일 | 제목 | 유형 |
|---|---|---|---|
| 1 | `1_charges_question.html` | 모두에게 평균만: 평균의 함정 | 해설형 · 확인 문제 4 |
| 2 | `2_data_cleaning.html` | 지우지 말고 지킨다: 중복 · 이상치 · 로그 | 방법형 · 확인 문제 3 |
| 3 | `3_five_models.html` | 모델 다섯, 곡선 다섯 | 애니메이션형 · 확인 문제 4 · 가이드라인 |
| 4 | `4_margin_lab.html` | 여유분과 비용 실험실 | 실험실형 · 확인 문제 3 · 실험 과제 |
| 5 | `5_surrogate_tree.html` | 최고 모델을 흉내 내는 나무 | 해설형 · 확인 문제 4 |
| 6 | `6_quote_app.html` | 기준서가 곧 견적: 의료비 견적 앱 | 정리형 · 확인 문제 4 · 가이드라인 |

처음 화면 `index.html` · 교육자용 정답 `answers.html` (#a1 … #a6) · 확인 문제 모두 22개

## 폴더

```
├── index.html · 1_… ~ 6_….html · answers.html · 404.html
├── assets/                   식구 그림(인슈어테크_01·02 와 같은 파일) · hero.webp(키 비주얼) · s{n}.webp(편 끝 장면 1440×800) · c{n}.webp(지도 카드, 장면 가운데 720×660)
├── code/                     정식 코드: common.py(1부·2부 같은 파일), f1.py ~ f6.py
│   └── easy/                 초보용 코드: e1.py ~ e6.py (def·for·if·lambda·들여쓰기 없음)
├── data/                     insurance.csv · split.csv · surrogate_tree.json
├── prompts/                  AI 튜터 프롬프트 ai_prompt_1.md ~ ai_prompt_6.md
├── README.md · LICENSE.md · .nojekyll
```

## 데이터

- 원 출처: https://raw.githubusercontent.com/fintech-data/Revolution/main/data/insurance.csv
- `data/insurance.csv` 는 위 파일을 **그대로 복사**한 것입니다. md5 `d5364d06246fb4bfa4cc7d1ee89ebd0d` (원본과 같음). 1,338행 × 7열(age, sex, bmi, children, smoker, region, charges).
- 코드(`common.load_raw`)는 저장소 안 파일 → 저장소 raw 주소 → 원 출처 주소 순서로 읽습니다. 환경변수 `INS_DATA` 로 경로를 줄 수도 있습니다.
- 정리 규칙(`common.clean`): 완전히 같은 행 1건(행 번호 581)만 뺀다 → 1,337행. 맞힐 금액(charges)은 자르거나 고치지 않는다. IQR 밖 charges 139행 · bmi 9행은 그대로 둔다. 결측 없음.
- **가상 데이터 생성 · 데이터 증강(합성 행 · 행 복제 · 정답에 잡음)을 하지 않습니다.**
- 1부 나누기: charges 10분위 층화 80:20, `random_state=42` → 학습 1,069 / 시험 268 (`data/split.csv`). 2부 검증: 같은 10분위로 층화한 `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`.
- 기준선(모두에게 학습 평균 $13,250): 1부 시험 MAE $9,151 · R² −0.0001 · 고액 상위 10% MAE $28,371.
- 재현: `cd code && python f1.py` … (저장소 루트에서 `python code/f1.py` 도 됩니다)

## 주의

이 시리즈는 교육용 설명입니다. 보험 가입 · 보험료 · 보험금 심사 · 투자 · 의료에 대한 조언이 아닙니다. 데이터는 공개 학습 데이터 원본이며, 실제 보험사의 현재 보험료 산정 · 심사 기준을 뜻하지 않습니다. 건강 정보(흡연 · BMI)는 설명용이며 의료 조언이 아닙니다. 실제 보험료 산정에서 성별 · 지역 · 나이 같은 특성의 사용은 감독 규정에 따라 금지되거나 제한될 수 있습니다.

---

<a id="en"></a>

**[Korean](#ko)** · **English** · 中文 · 日本語 · O'zbekcha · Русский (translation planned)

---
<a id="ko"></a>
# AI (artificial intelligence) x Business #1 InsurTech_03_Regression model

This is an interactive course that builds a regression model predicting one-year medical costs (claim amounts) from the age, sex, BMI, number of children, smoking status, and region of 1,337 health insurance subscribers. Just press the buttons to follow along, and the same code can be run as is in Google Colab. It has six parts: the averages trap → data cleaning that protects the tail → curves of five models → safety margin and cost → a surrogate model that moves the best model into a rule table → an estimate app. Previous series: Insurtech_01 classification model · 02 classification model in practice.

- Article: Ahn Sangsun (CEO, M-Robo Inc.)
- License: CC BY-NC 4.0 (text, code, figures). Data follows the terms of its original source.
- Public address: https://adminmrobo.github.io/ai-biz-insurtech-03/ (the repo name `adminmrobo/ai-biz-insurtech-03` is a placeholder — to change it, edit CFG in build/kit.py and REPO_URL in code/common.py, then rebuild)
- Part 2, hands-on: https://adminmrobo.github.io/ai-biz-insurtech-04/

## Language

| Language | Folder | Status |
|---|---|---|
| 한국어 | `/` | Source |
| English · 中文 · 日本語 · O'zbekcha · Русский | `en/` `zh/` `ja/` `uz/` `ru/` | Translation pending |

Choose from the language box at the top right of the page. Your choice is remembered in the browser (`it3_lang`), and you can also add `?lang=xx` to the address.

## Chapter list

| Chapter | Files | Title | Type |
|---|---|---|---|
| 1 | `1_charges_question.html` | Average for everyone: the mean trap | Explainer · 4 check questions |
| 2 | `2_data_cleaning.html` | Keep, don't cut: duplicates · outliers · log | How-to · 3 check questions |
| 3 | `3_five_models.html` | Five models, five curves | Animation · 4 check questions · guidelines |
| 4 | `4_margin_lab.html` | Margin and cost lab | Lab · 3 check questions · lab tasks |
| 5 | `5_surrogate_tree.html` | A tree that imitates the best model | Explainer · 4 check questions |
| 6 | `6_quote_app.html` | The standard is the quote: a medical cost estimator app | Summary · 4 check questions · guidelines |

Start page `index.html` · answer key for educators `answers.html` (#a1 … #a6) · 22 check questions in total

## Folder

```
├── index.html · 1_… ~ 6_….html · answers.html · 404.html
├── assets/                   식구 그림(인슈어테크_01·02 와 같은 파일) · hero.webp(키 비주얼) · s{n}.webp(편 끝 장면 1440×800) · c{n}.webp(지도 카드, 장면 가운데 720×660)
├── code/                     정식 코드: common.py(1부·2부 같은 파일), f1.py ~ f6.py
│   └── easy/                 초보용 코드: e1.py ~ e6.py (def·for·if·lambda·들여쓰기 없음)
├── data/                     insurance.csv · split.csv · surrogate_tree.json
├── prompts/                  AI 튜터 프롬프트 ai_prompt_1.md ~ ai_prompt_6.md
├── README.md · LICENSE.md · .nojekyll
```

## Data

- Original source: https://raw.githubusercontent.com/fintech-data/Revolution/main/data/insurance.csv
- `data/insurance.csv` is an **exact copy** of the file above. md5 `d5364d06246fb4bfa4cc7d1ee89ebd0d` (same as the original). 1,338 rows × 7 columns (age, sex, bmi, children, smoker, region, charges).
- The code (`common.load_raw`) reads from the file in the repo first, then from the repo's raw URL, then from the original source URL. You can also set the path with the environment variable `INS_DATA`.
- Cleaning rule (`common.clean`): only remove one completely identical row (row number 581) → 1,337 rows. The target amount (charges) is neither trimmed nor altered. The 139 charges rows and 9 bmi rows outside the IQR are kept as is. No missing values.
- **We do not generate synthetic data or augment the data (no synthetic rows, no row duplication, no added noise to the answers).**
- Part 1 split: stratified 80:20 by 10 charges deciles, `random_state=42` → training 1,069 / test 268 (`data/split.csv`). Part 2 validation: `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` stratified on the same deciles.
- Baseline (predict the training mean $13,250 for everyone): Part 1 test MAE $9,151 · R² −0.0001 · MAE for the top 10% of costs $28,371.
- To reproduce: `cd code && python f1.py` … (you can also run `python code/f1.py` from the repo root)

## Note

This series is educational. It is not advice about buying insurance, insurance premiums, insurance claim decisions, investing, or medical matters. The data is the original public learning dataset and does not represent any insurer's current premium-setting or underwriting rules. Health information (smoking, BMI) is for illustration only and is not medical advice. In real premium pricing, using characteristics such as sex, region, or age may be prohibited or restricted under regulatory rules.

---

<a id="zh"></a>

**[한국어](#ko)** · English · 中文 · 日本語 · O'zbekcha · Русский (번역 예정)

---
<a id="ko"></a>
# AI（人工智能）x 商业 #1 保险科技_03_回归模型

这是一本交互式教材，用1,337名参保人的年龄、性别、BMI、子女数、是否吸烟和地区来预测一年医疗费用（理赔金额）的回归模型。只需点按钮即可跟着做，同样的代码也可以直接在Google Colab中运行。共六篇：平均值的陷阱 → 保留尾部的数据清洗 → 五个模型的曲线 → 余量与成本 → 把最优模型转为规则表的代理模型 → 报价应用。前一系列：InsurTech_01 分类模型 · 02 分类模型_实战。

- 文章：文章 · 安相善（(株)M-Robo 代表）
- 许可：CC BY-NC 4.0（文章、代码、图画）。数据遵循原出处的条件。
- 公开地址：https://adminmrobo.github.io/ai-biz-insurtech-03/（仓库名 `adminmrobo/ai-biz-insurtech-03` 为暂定 — 如需更改，请修改 build/kit.py 中的 CFG 和 code/common.py 中的 REPO_URL，然后重新构建）
- 第2部实战篇：https://adminmrobo.github.io/ai-biz-insurtech-04/

## 语言

| 语言 | 文件夹 | 状态 |
|---|---|---|
| 한국어 | `/` | 原文 |
| English · 中文 · 日本語 · O'zbekcha · Русский | `en/` `zh/` `ja/` `uz/` `ru/` | 待翻译 |

在页面右上角的语言框中选择。选择会记录在浏览器中（`it3_lang`），也可以在地址后加上 `?lang=xx`。

## 章节列表

| 章 | 文件 | 标题 | 类型 |
|---|---|---|---|
| 1 | `1_charges_question.html` | 对所有人都只给平均值：平均值的陷阱 | 讲解型 · 确认题 4 道 |
| 2 | `2_data_cleaning.html` | 不删除，要守住：重复 · 异常值 · 对数 | 方法型 · 确认题 3 道 |
| 3 | `3_five_models.html` | 五个模型，五条曲线 | 动画型 · 确认题 4 道 · 指南 |
| 4 | `4_margin_lab.html` | 余量与成本实验室 | 实验室型 · 确认题 3 道 · 实验任务 |
| 5 | `5_surrogate_tree.html` | 模仿最优模型的树 | 讲解型 · 确认题 4 道 |
| 6 | `6_quote_app.html` | 标准即报价：医疗费报价应用 | 整理型 · 确认题 4 道 · 指南 |

首页 `index.html` · 教师用答案 `answers.html`（#a1 … #a6）· 确认题共 22 道

## 文件夹

```
├── index.html · 1_… ~ 6_….html · answers.html · 404.html
├── assets/                   식구 그림(인슈어테크_01·02 와 같은 파일) · hero.webp(키 비주얼) · s{n}.webp(편 끝 장면 1440×800) · c{n}.webp(지도 카드, 장면 가운데 720×660)
├── code/                     정식 코드: common.py(1부·2부 같은 파일), f1.py ~ f6.py
│   └── easy/                 초보용 코드: e1.py ~ e6.py (def·for·if·lambda·들여쓰기 없음)
├── data/                     insurance.csv · split.csv · surrogate_tree.json
├── prompts/                  AI 튜터 프롬프트 ai_prompt_1.md ~ ai_prompt_6.md
├── README.md · LICENSE.md · .nojekyll
```

## 数据

- 原始来源：https://raw.githubusercontent.com/fintech-data/Revolution/main/data/insurance.csv
- `data/insurance.csv` 是上述文件的**原样复制**。md5 `d5364d06246fb4bfa4cc7d1ee89ebd0d`（与原文件相同）。1,338行 × 7列（age, sex, bmi, children, smoker, region, charges）。
- 代码（`common.load_raw`）按仓库内文件 → 仓库 raw 地址 → 原始来源地址的顺序读取。也可以通过环境变量 `INS_DATA` 指定路径。
- 清洗规则（`common.clean`）：只删除完全相同的一行（行号581）→ 1,337行。要预测的金额（charges）不做截断或修改。IQR之外的charges 139行、bmi 9行保持原样。无缺失值。
- **不做虚拟数据生成，也不做数据增强（合成行、行复制、给答案加噪声）。**
- 第1部划分：按 charges 十分位分层 80:20，`random_state=42` → 训练 1,069 / 测试 268（`data/split.csv`）。第2部验证：同样按十分位分层的 `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`。
- 基线（对所有人都预测训练均值 $13,250）：第1部测试 MAE $9,151 · R² −0.0001 · 高额前10% MAE $28,371。
- 复现：`cd code && python f1.py` …（在仓库根目录运行 `python code/f1.py` 也可以）

## 注意

本系列为教学说明，不构成投保、保费、理赔审核、投资或医疗方面的建议。数据为公开学习数据的原件，不代表任何真实保险公司当前的保费计算或审核标准。健康信息（吸烟、BMI）仅用于说明，不是医疗建议。在实际保费计算中，使用性别、地区、年龄等特征可能被监管规定禁止或限制。

---

<a id="ja"></a>

**[한국어](#ko)** · English · 中文 · 日本語 · O'zbekcha · Русский (번역 예정)

---
<a id="ko"></a>
# AI(人工知能) x ビジネス #1 インシュアテック_03_回帰モデル

健康保険加入者1,337人の年齢・性別・BMI・子ども数・喫煙の有無・地域から1年の医療費(請求額)を当てる回帰モデルを作るインタラクティブ教材です。ボタンを押すだけでついて来られ、同じコードをGoogle Colabでそのまま実行できます。平均の落とし穴 → テールを守るデータ整理 → モデル5つの曲線 → 余裕分と費用 → 最良のモデルを規則表へ移す代理モデル → 見積もりアプリまでの6編です。前のシリーズ：インシュアテック_01 分類モデル · 02 分類モデル_実践。

- 文：文 · アン・サンソン ((株)M-Robo 代表)
- ライセンス：CC BY-NC 4.0(文・コード・図)。データは元の出典の条件に従います。
- 公開URL: https://adminmrobo.github.io/ai-biz-insurtech-03/ (リポジトリ名 `adminmrobo/ai-biz-insurtech-03` は仮称です。変更する場合は build/kit.py の CFG と code/common.py の REPO_URL を直してから、ビルドし直してください)
- 第2部 実戦編: https://adminmrobo.github.io/ai-biz-insurtech-04/

## 言語

| 言語 | フォルダ | 状態 |
|---|---|---|
| 한국어 | `/` | 原文 |
| English · 中文 · 日本語 · O'zbekcha · Русский | `en/` `zh/` `ja/` `uz/` `ru/` | 翻訳予定 |

ページ右上の言語ボックスで選びます。選択はブラウザに記憶され(`it3_lang`)、アドレスに `?lang=xx` を付けても切り替えられます。

## 編の一覧

| 編 | ファイル | タイトル | 種類 |
|---|---|---|---|
| 1 | `1_charges_question.html` | みんなに平均だけ: 平均の罠 | 解説型 · 確認問題 4 |
| 2 | `2_data_cleaning.html` | 捨てずに守る: 重複 · 外れ値 · 対数 | 方法型 · 確認問題 3 |
| 3 | `3_five_models.html` | モデル五つ、曲線五本 | アニメーション型 · 確認問題 4 · ガイドライン |
| 4 | `4_margin_lab.html` | 余裕分と費用ラボ | 実験室型 · 確認問題 3 · 実験課題 |
| 5 | `5_surrogate_tree.html` | 最強モデルをまねる木 | 解説型 · 確認問題 4 |
| 6 | `6_quote_app.html` | 基準書がそのまま見積もり: 医療費見積もりアプリ | 整理型 · 確認問題 4 · ガイドライン |

トップ画面 `index.html` · 教員用の解答 `answers.html` (#a1 … #a6) · 確認問題は全部で22問

## フォルダ

```
├── index.html · 1_… ~ 6_….html · answers.html · 404.html
├── assets/                   식구 그림(인슈어테크_01·02 와 같은 파일) · hero.webp(키 비주얼) · s{n}.webp(편 끝 장면 1440×800) · c{n}.webp(지도 카드, 장면 가운데 720×660)
├── code/                     정식 코드: common.py(1부·2부 같은 파일), f1.py ~ f6.py
│   └── easy/                 초보용 코드: e1.py ~ e6.py (def·for·if·lambda·들여쓰기 없음)
├── data/                     insurance.csv · split.csv · surrogate_tree.json
├── prompts/                  AI 튜터 프롬프트 ai_prompt_1.md ~ ai_prompt_6.md
├── README.md · LICENSE.md · .nojekyll
```

## データ

- 原典: https://raw.githubusercontent.com/fintech-data/Revolution/main/data/insurance.csv
- `data/insurance.csv` は上記ファイルを**そのままコピー**したものです。md5 `d5364d06246fb4bfa4cc7d1ee89ebd0d` (原典と同じ)。1,338行 × 7列(age, sex, bmi, children, smoker, region, charges)。
- コード(`common.load_raw`)は、リポジトリ内のファイル → リポジトリの raw アドレス → 原典アドレス の順に読みます。環境変数 `INS_DATA` でパスを指定することもできます。
- 整理規則(`common.clean`): 完全に同じ行1件(行番号581)だけを除く → 1,337行。予測する金額(charges)は切ったり直したりしない。IQR の外側にある charges 139行・bmi 9行はそのまま残す。欠損なし。
- **仮想データの生成・データ拡張(合成行・行の複製・正解へのノイズ付加)は行いません。**
- 第1部の分割: charges の10分位で層化した 80:20、`random_state=42` → 学習 1,069 / 検証 268 (`data/split.csv`)。第2部の検証: 同じ10分位で層化した `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`。
- 基準線(全員に学習平均 $13,250): 第1部の検証 MAE $9,151 · R² −0.0001 · 高額上位10% MAE $28,371。
- 再現: `cd code && python f1.py` … (リポジトリのルートで `python code/f1.py` でも可)

## 注意

このシリーズは教育用の説明です。保険への加入・保険料・保険金の審査・投資・医療について助言するものではありません。データは公開されている学習用データの原典で、実際の保険会社の現在の保険料算定や審査基準を示すものではありません。健康情報(喫煙・BMI)は説明用であり、医療上の助言ではありません。実際の保険料算定で性別・地域・年齢などの特性を使うことは、監督規定により禁止または制限されている場合があります。

---

<a id="uz"></a>

**[Koreyscha](#ko)** · English · 中文 · 日本語 · O'zbekcha · Русский (tarjima kutilmoqda)

---
<a id="ko"></a>
# AI(sun‘iy intellekt) x biznes #1 Insurtech_03_regressiya modeli

1 337 nafar sog‘liqni sug‘urtalash mijozining yoshi, jinsi, BMI, bolalar soni, chekish holati va hududi bo‘yicha 1 yillik tibbiy xarajatni (da’vo summasi) bashorat qiluvchi regressiya modelini yaratish bo‘yicha interaktiv qo‘llanma. Tugmalar bilan kuzatib boring; bir xil kodni Google Colab’da to‘g‘ridan-to‘g‘ri ishga tushiring. O‘rtacha qiymat tuzog‘i → quyruqni saqlaydigan ma’lumotlarni tozalash → beshta modelning egri chiziqlari → zaxira va xarajat → eng yaxshi modelni qoidalar jadvaliga ko‘chiruvchi surrogat model → narx hisoblash ilovasi — jami olti qism. Oldingi seriya: insurtech_01 tasniflash modeli · 02 tasniflash modeli_amaliyot.

- Matn: Ahn Sangsun (M-Robo kompaniyasi rahbari)
- Litsenziya: CC BY-NC 4.0 (matn · kod · rasm). Maʼlumot asl manba shartlariga bo‘ysunadi.
- Ommaviy manzil: https://adminmrobo.github.io/ai-biz-insurtech-03/ (`adminmrobo/ai-biz-insurtech-03` ombor nomi vaqtinchalik — oʻzgartirish uchun build/kit.py dagi CFG va code/common.py dagi REPO_URL ni tahrirlab, qayta yigʻing)
- 2-qism amaliy: https://adminmrobo.github.io/ai-biz-insurtech-04/

## Til

| Til | Papka | Holat |
|---|---|---|
| 한국어 | `/` | Asl |
| English · 中文 · 日本語 · O'zbekcha · Русский | `en/` `zh/` `ja/` `uz/` `ru/` | Tarjima rejalashtirilgan |

Sahifaning oʻng yuqori burchagidagi til oynasidan tanlanadi. Tanlov brauzerda saqlanadi (`it3_lang`), manzilga `?lang=xx` qoʻshsa ham boʻladi.

## Qismlar roʻyxati

| Qism | Fayllar | Sarlavha | Turi |
|---|---|---|---|
| 1 | `1_charges_question.html` | Hammaga faqat oʻrtacha qiymat: oʻrtacha qiymat tuzogi | Izohli tur · tekshiruv savollari 4 ta |
| 2 | `2_data_cleaning.html` | Oʻchirmay saqlang: takrorlar · chetga chiqqanlar · log | Usul turi · tekshiruv savollari 3 ta |
| 3 | `3_five_models.html` | Besh model, besh egri | Animatsiyali tur · tekshiruv savollari 4 ta · qoʻllanma |
| 4 | `4_margin_lab.html` | Zaxira va xarajat laboratoriyasi | Laboratoriya turi · tekshiruv savollari 3 ta · amaliy topshiriq |
| 5 | `5_surrogate_tree.html` | Eng yaxshi modelga taqlid qiluvchi daraxt | Izohli tur · tekshiruv savollari 4 ta |
| 6 | `6_quote_app.html` | Qogʻoz qoida narxlash: tibbiy xarajat narxlash ilovasi | Xulosa turi · tekshiruv savollari 4 ta · qoʻllanma |

Boshlangʻich sahifa `index.html` · oʻqituvchi uchun javoblar `answers.html` (#a1 … #a6) · tekshiruv savollari jami 22 ta

## Papka

```
├── index.html · 1_… ~ 6_….html · answers.html · 404.html
├── assets/                   식구 그림(인슈어테크_01·02 와 같은 파일) · hero.webp(키 비주얼) · s{n}.webp(편 끝 장면 1440×800) · c{n}.webp(지도 카드, 장면 가운데 720×660)
├── code/                     정식 코드: common.py(1부·2부 같은 파일), f1.py ~ f6.py
│   └── easy/                 초보용 코드: e1.py ~ e6.py (def·for·if·lambda·들여쓰기 없음)
├── data/                     insurance.csv · split.csv · surrogate_tree.json
├── prompts/                  AI 튜터 프롬프트 ai_prompt_1.md ~ ai_prompt_6.md
├── README.md · LICENSE.md · .nojekyll
```

## Maʼlumot

- Asl manba: https://raw.githubusercontent.com/fintech-data/Revolution/main/data/insurance.csv
- `data/insurance.csv` yuqoridagi faylning **aynan nusxasi**. md5 `d5364d06246fb4bfa4cc7d1ee89ebd0d` (asl nusxa bilan bir xil). 1 338 qator × 7 ustun (age, sex, bmi, children, smoker, region, charges).
- Kod (`common.load_raw`) avval ombordagi fayl, keyin ombor raw manzili, soʻngra asl manba manzilidan oʻqiydi. Yoʻlni `INS_DATA` muhit oʻzgaruvchisi orqali ham berish mumkin.
- Tozalash qoidasi (`common.clean`): faqat bitta to‘liq bir xil qator (qator raqami 581) olib tashlanadi → 1 337 qator. Maqsadli summa (charges) kesilmaydi va o‘zgartirilmaydi. IQR tashqarisidagi charges 139 qator va bmi 9 qator o‘z holicha qoldiriladi. Bo‘sh qiymatlar yo‘q.
- **Sun’iy maʼlumot yaratilmaydi · maʼlumot kengaytirilmaydi (sintetik qatorlar, qatorlarni takrorlash, javobga shovqin qoʻshish yoʻq).**
- 1-qism ajratish: charges boʻyicha 10 ta kvantil boʻyicha qatlamlangan 80:20, `random_state=42` → oʻquv 1 069 / sinov 268 (`data/split.csv`). 2-qism tekshiruv: xuddi shu 10 kvantil boʻyicha qatlamlangan `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`.
- Asosiy taqqoslash (hammaga oʻquv oʻrtachasi $13 250): 1-qism sinov MAE $9 151 · R² −0,0001 · yuqori 10% xarajat MAE $28 371.
- Qayta ishlab chiqarish: `cd code && python f1.py` … (ombor ildizidan `python code/f1.py` ham ishlaydi)

## Ogohlantirish

Bu seriya taʼlim uchun tushuntirishdir. Sugʻurtaga yozilish, sugʻurta toʻlovi, toʻlov hisoblash, sarmoya yoki tibbiyot boʻyicha maslahat emas. Maʼlumot ochiq oʻquv maʼlumotining asl nusxasi boʻlib, sugʻurta kompaniyasining hozirgi toʻlov yoki koʻrib chiqish mezonlarini bildirmaydi. Sogʻliq maʼlumoti (chekish, BMI) faqat tushuntirish uchun, tibbiy maslahat emas. Haqiqiy sugʻurta toʻlovini hisoblashda jins, hudud, yosh kabi xususiyatlardan foydalanish nazorat qoidalariga koʻra taqiqlangan yoki cheklangan boʻlishi mumkin.

---

<a id="ru"></a>

**[한국어](#ko)** · English · 中文 · 日本語 · O'zbekcha · Русский (번역 예정)

---
<a id="ko"></a>
# AI (искусственный интеллект) x Бизнес #1 Страхование_03_регрессия

Интерактивный учебник по созданию регрессионной модели, которая предсказывает годовые медицинские расходы (сумму выставленных счетов) по возрасту, полу, ИМТ, числу детей, статусу курения и региону 1,337 держателей health-страховки. Достаточно нажимать кнопки, а тот же код можно запустить в Google Colab без изменений. Шесть выпусков: ловушка среднего → очистка данных, сохраняющая хвост → кривые пяти моделей → запас и затраты → суррогатная модель, переносящая лучшую модель в таблицу правил → приложение для оценки. Предыдущие серии: Инсуртех_01 Классификационная модель · 02 Классификационная модель_практика.

- Текст: Ан Сансун (генеральный директор M-Robo)
- Лицензия: CC BY-NC 4.0 (текст, код, рисунки). Данные соответствуют условиям исходного источника.
- Публичный адрес: https://adminmrobo.github.io/ai-biz-insurtech-03/ (имя репозитория `adminmrobo/ai-biz-insurtech-03` — рабочее; чтобы поменять, исправьте CFG в build/kit.py и REPO_URL в code/common.py и пересоберите)
- Часть 2, практическая: https://adminmrobo.github.io/ai-biz-insurtech-04/

## Язык

| Язык | Папка | Статус |
|---|---|---|
| 한국어 | `/` | Оригинал |
| English · 中文 · 日本語 · O'zbekcha · Русский | `en/` `zh/` `ja/` `uz/` `ru/` | Перевод запланирован |

Язык выбирается в поле в правом верхнем углу страницы. Выбор запоминается в браузере (`it3_lang`), а также можно добавить к адресу `?lang=xx`.

## Список выпусков

| Выпуск | Файлы | Название | Тип |
|---|---|---|---|
| 1 | `1_charges_question.html` | Среднее для всех: ловушка среднего | Объяснение · 4 проверочных вопроса |
| 2 | `2_data_cleaning.html` | Не удалять, а сохранить: дубликаты · выбросы · логарифм | Метод · 3 проверочных вопроса |
| 3 | `3_five_models.html` | Пять моделей, пять кривых | Анимация · 4 проверочных вопроса · рекомендации |
| 4 | `4_margin_lab.html` | Лаборатория запаса и стоимости | Лабораторная · 3 проверочных вопроса · задание |
| 5 | `5_surrogate_tree.html` | Дерево, которое подражает лучшей модели | Объяснение · 4 проверочных вопроса |
| 6 | `6_quote_app.html` | Стандарт — это и есть смета: приложение оценки медрасходов | Обзор · 4 проверочных вопроса · рекомендации |

Стартовая страница `index.html` · ответы для преподавателя `answers.html` (#a1 … #a6) · всего 22 проверочных вопроса

## Папка

```
├── index.html · 1_… ~ 6_….html · answers.html · 404.html
├── assets/                   식구 그림(인슈어테크_01·02 와 같은 파일) · hero.webp(키 비주얼) · s{n}.webp(편 끝 장면 1440×800) · c{n}.webp(지도 카드, 장면 가운데 720×660)
├── code/                     정식 코드: common.py(1부·2부 같은 파일), f1.py ~ f6.py
│   └── easy/                 초보용 코드: e1.py ~ e6.py (def·for·if·lambda·들여쓰기 없음)
├── data/                     insurance.csv · split.csv · surrogate_tree.json
├── prompts/                  AI 튜터 프롬프트 ai_prompt_1.md ~ ai_prompt_6.md
├── README.md · LICENSE.md · .nojekyll
```

## данные

- Первоисточник: https://raw.githubusercontent.com/fintech-data/Revolution/main/data/insurance.csv
- `data/insurance.csv` — **точная копия** указанного файла. md5 `d5364d06246fb4bfa4cc7d1ee89ebd0d` (совпадает с оригиналом). 1 338 строк × 7 столбцов (age, sex, bmi, children, smoker, region, charges).
- Код (`common.load_raw`) читает файл в таком порядке: файл в репозитории → raw-адрес репозитория → адрес первоисточника. Путь можно задать переменной окружения `INS_DATA`.
- Правило очистки (`common.clean`): удаляется одна полностью совпадающая строка (номер строки 581) → 1 337 строк. Целевое значение (charges) не обрезается и не исправляется. 139 строк charges и 9 строк bmi вне IQR оставляются как есть. Пропусков нет.
- **Синтетические данные, аугментацию (искусственные строки, копирование строк, шум в ответах) мы не делаем.**
- Часть 1, разбиение: стратифицированное 80:20 по 10 децилям charges, `random_state=42` → обучение 1 069 / проверка 268 (`data/split.csv`). Часть 2, валидация: `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` по тем же децилям.
- Базовая линия (всем — среднее обучающей выборки, $13 250): в части 1 на проверке MAE $9 151 · R² −0,0001 · MAE для верхних 10% дорогих случаев $28 371.
- Воспроизведение: `cd code && python f1.py` … (можно и из корня репозитория: `python code/f1.py`)

## Важно

Эта серия — учебные объяснения. Это не совет по страхованию, страховым премиям, рассмотрению страховых выплат, инвестициям или медицине. Данные — открытый учебный набор и не отражают действующие тарифы или правила андеррайтинга какой-либо страховой компании. Данные о здоровье (курение, ИМТ) приведены для объяснения и не являются медицинской рекомендацией. При реальном расчёте страховых премий использование таких признаков, как пол, регион или возраст, может быть запрещено или ограничено нормами регулятора.

---

<a id="vi"></a>

**[Tiếng Hàn](#ko)** · English · 中文 · 日本語 · O'zbekcha · Русский (sẽ dịch) · **Tiếng Việt**

---
<a id="ko"></a>
# AI (Trí tuệ nhân tạo) x Kinh doanh #1 Insurtech_03_Mô hình hồi quy

Sách tương tác xây mô hình hồi quy dự đoán chi phí y tế 1 năm (số tiền yêu cầu bồi thường) từ tuổi, giới tính, BMI, số con, hút thuốc và khu vực của 1.337 người có bảo hiểm y tế. Có thể bấm nút để làm theo, và chạy cùng mã trên Google Colab. Gồm sáu tập: cái bẫy của trung bình → xử lý dữ liệu giữ lại phần đuôi → đường cong của năm mô hình → phần dự phòng và chi phí → mô hình thay thế chuyển mô hình tốt nhất thành bảng quy tắc → ứng dụng báo giá. Chuỗi trước: Insurtech_01 mô hình phân loại · 02 phân loại thực hành.

- Bài viết: Ahn Sangsun (Giám đốc điều hành M-Robo)
- Giấy phép: CC BY-NC 4.0 (bài viết, mã, hình). Dữ liệu tuân theo điều kiện của nguồn gốc.
- Địa chỉ công khai: https://adminmrobo.github.io/ai-biz-insurtech-03/ (tên kho `adminmrobo/ai-biz-insurtech-03` chỉ là tạm — muốn đổi thì sửa CFG trong build/kit.py và REPO_URL trong code/common.py, rồi build lại)
- Phần 2 bản thực hành: https://adminmrobo.github.io/ai-biz-insurtech-04/

## Ngôn ngữ

| Ngôn ngữ | Thư mục | Trạng thái |
|---|---|---|
| 한국어 | `/` | Bản gốc |
| English · 中文 · 日本語 · O'zbekcha · Русский | `en/` `zh/` `ja/` `uz/` `ru/` | Dự kiến dịch |

Chọn ở ô ngôn ngữ phía trên bên phải trang. Lựa chọn được ghi nhớ trên trình duyệt (`it3_lang`), hoặc có thể thêm `?lang=xx` vào địa chỉ.

## Danh sách chương

| Chương | Tệp | Tiêu đề | Loại |
|---|---|---|---|
| 1 | `1_charges_question.html` | Chỉ trung bình cho mọi người: Cạm bẫy của trung bình | Giải thích · 4 câu kiểm tra |
| 2 | `2_data_cleaning.html` | Đừng xóa, hãy giữ: trùng lặp · ngoại lệ · log | Thực hành · 3 câu kiểm tra |
| 3 | `3_five_models.html` | Năm mô hình, năm đường cong | Dạng hoạt hình · 4 câu kiểm tra · hướng dẫn |
| 4 | `4_margin_lab.html` | Phòng thí nghiệm dự phòng và chi phí | Dạng phòng thí nghiệm · 3 câu kiểm tra · bài thí nghiệm |
| 5 | `5_surrogate_tree.html` | Cây bắt chước mô hình tốt nhất | Giải thích · 4 câu kiểm tra |
| 6 | `6_quote_app.html` | Bảng tiêu chuẩn chính là báo giá: ứng dụng báo giá chi phí y tế | Dạng tổng kết · 4 câu kiểm tra · hướng dẫn |

Trang đầu `index.html` · đáp án cho giảng viên `answers.html` (#a1 … #a6) · tổng cộng 22 câu kiểm tra.

## Thư mục

```
├── index.html · 1_… ~ 6_….html · answers.html · 404.html
├── assets/                   식구 그림(인슈어테크_01·02 와 같은 파일) · hero.webp(키 비주얼) · s{n}.webp(편 끝 장면 1440×800) · c{n}.webp(지도 카드, 장면 가운데 720×660)
├── code/                     정식 코드: common.py(1부·2부 같은 파일), f1.py ~ f6.py
│   └── easy/                 초보용 코드: e1.py ~ e6.py (def·for·if·lambda·들여쓰기 없음)
├── data/                     insurance.csv · split.csv · surrogate_tree.json
├── prompts/                  AI 튜터 프롬프트 ai_prompt_1.md ~ ai_prompt_6.md
├── README.md · LICENSE.md · .nojekyll
```

## Dữ liệu

- Nguồn gốc: https://raw.githubusercontent.com/fintech-data/Revolution/main/data/insurance.csv
- `data/insurance.csv` là bản **sao y nguyên** của tệp trên. md5 `d5364d06246fb4bfa4cc7d1ee89ebd0d` (giống bản gốc). 1.338 dòng × 7 cột (age, sex, bmi, children, smoker, region, charges).
- Mã (`common.load_raw`) đọc theo thứ tự: tệp trong kho → địa chỉ raw của kho → địa chỉ nguồn gốc. Cũng có thể truyền đường dẫn qua biến môi trường `INS_DATA`.
- Quy tắc làm sạch (`common.clean`): chỉ bỏ 1 dòng trùng hoàn toàn (số dòng 581) → còn 1.337 dòng. Số tiền cần dự đoán (charges) không bị cắt hay sửa. 139 dòng charges và 9 dòng bmi nằm ngoài IQR được giữ nguyên. Không có giá trị thiếu.
- **Không tạo dữ liệu giả · không tăng cường dữ liệu (dòng tổng hợp · nhân đôi dòng · thêm nhiễu vào đáp án).**
- Phần 1, chia: chia tầng theo thập phân vị charges 80:20, `random_state=42` → học 1,069 / kiểm tra 268 (`data/split.csv`). Phần 2, kiểm định: `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` chia tầng theo cùng thập phân vị.
- Đường cơ sở (mức trung bình học $13,250 cho tất cả mọi người): Phần 1, MAE kiểm tra $9,151 · R² −0.0001 · MAE top 10% chi phí cao $28,371.
- Tái lập: `cd code && python f1.py` … (cũng có thể chạy `python code/f1.py` từ thư mục gốc của kho).

## Lưu ý

Chuỗi bài này là phần giải thích phục vụ học tập. Không phải tư vấn mua bảo hiểm, phí bảo hiểm, thẩm định bồi thường, đầu tư hay y tế. Dữ liệu là bản gốc của bộ dữ liệu học tập công khai, không phản ánh biểu phí hay tiêu chuẩn thẩm định hiện hành của bất kỳ công ty bảo hiểm thực tế nào. Thông tin sức khỏe (hút thuốc · BMI) chỉ dùng để minh họa, không phải tư vấn y tế. Trong định phí bảo hiểm thực tế, việc sử dụng các đặc điểm như giới tính, khu vực, tuổi có thể bị cấm hoặc hạn chế theo quy định giám sát.

---

<a id="en"></a>

**[한국어](#ko) · [English](#en) · [中文](#zh) · [日本語](#ja) · [Oʻzbekcha](#uz) · [Русский](#ru) · [Tiếng Việt](#vi)**

---

<a id="ko"></a>

**[Korean](#ko)** · **English** · 中文 · 日本語 · O'zbekcha · Русский (translation planned)

---
<a id="ko"></a>
# AI (artificial intelligence) x Business #1 InsurTech_03_Regression model

This is an interactive course that builds a regression model predicting one-year medical costs (claim amounts) from the age, sex, BMI, number of children, smoking status, and region of 1,337 health insurance subscribers. Just press the buttons to follow along, and the same code can be run as is in Google Colab. It has six parts: the averages trap → data cleaning that protects the tail → curves of five models → safety margin and cost → a surrogate model that moves the best model into a rule table → an estimate app. Previous series: Insurtech_01 classification model · 02 classification model in practice.

- Article: Ahn Sangsun (CEO, M-Robo Inc.)
- License: CC BY-NC 4.0 (text, code, figures). Data follows the terms of its original source.
- Public address: https://adminmrobo.github.io/ai-biz-insurtech-03/ (the repo name `adminmrobo/ai-biz-insurtech-03` is a placeholder — to change it, edit CFG in build/kit.py and REPO_URL in code/common.py, then rebuild)
- Part 2, hands-on: https://adminmrobo.github.io/ai-biz-insurtech-04/

## Language

| Language | Folder | Status |
|---|---|---|
| 한국어 | `/` | Source |
| English · 中文 · 日本語 · O'zbekcha · Русский | `en/` `zh/` `ja/` `uz/` `ru/` | Translation pending |

Choose from the language box at the top right of the page. Your choice is remembered in the browser (`it3_lang`), and you can also add `?lang=xx` to the address.

## Chapter list

| Chapter | Files | Title | Type |
|---|---|---|---|
| 1 | `1_charges_question.html` | Average for everyone: the mean trap | Explainer · 4 check questions |
| 2 | `2_data_cleaning.html` | Keep, don't cut: duplicates · outliers · log | How-to · 3 check questions |
| 3 | `3_five_models.html` | Five models, five curves | Animation · 4 check questions · guidelines |
| 4 | `4_margin_lab.html` | Margin and cost lab | Lab · 3 check questions · lab tasks |
| 5 | `5_surrogate_tree.html` | A tree that imitates the best model | Explainer · 4 check questions |
| 6 | `6_quote_app.html` | The standard is the quote: a medical cost estimator app | Summary · 4 check questions · guidelines |

Start page `index.html` · answer key for educators `answers.html` (#a1 … #a6) · 22 check questions in total

## Folder

```
├── index.html · 1_… ~ 6_….html · answers.html · 404.html
├── assets/                   식구 그림(인슈어테크_01·02 와 같은 파일) · hero.webp(키 비주얼) · s{n}.webp(편 끝 장면 1440×800) · c{n}.webp(지도 카드, 장면 가운데 720×660)
├── code/                     정식 코드: common.py(1부·2부 같은 파일), f1.py ~ f6.py
│   └── easy/                 초보용 코드: e1.py ~ e6.py (def·for·if·lambda·들여쓰기 없음)
├── data/                     insurance.csv · split.csv · surrogate_tree.json
├── prompts/                  AI 튜터 프롬프트 ai_prompt_1.md ~ ai_prompt_6.md
├── README.md · LICENSE.md · .nojekyll
```

## Data

- Original source: https://raw.githubusercontent.com/fintech-data/Revolution/main/data/insurance.csv
- `data/insurance.csv` is an **exact copy** of the file above. md5 `d5364d06246fb4bfa4cc7d1ee89ebd0d` (same as the original). 1,338 rows × 7 columns (age, sex, bmi, children, smoker, region, charges).
- The code (`common.load_raw`) reads from the file in the repo first, then from the repo's raw URL, then from the original source URL. You can also set the path with the environment variable `INS_DATA`.
- Cleaning rule (`common.clean`): only remove one completely identical row (row number 581) → 1,337 rows. The target amount (charges) is neither trimmed nor altered. The 139 charges rows and 9 bmi rows outside the IQR are kept as is. No missing values.
- **We do not generate synthetic data or augment the data (no synthetic rows, no row duplication, no added noise to the answers).**
- Part 1 split: stratified 80:20 by 10 charges deciles, `random_state=42` → training 1,069 / test 268 (`data/split.csv`). Part 2 validation: `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` stratified on the same deciles.
- Baseline (predict the training mean $13,250 for everyone): Part 1 test MAE $9,151 · R² −0.0001 · MAE for the top 10% of costs $28,371.
- To reproduce: `cd code && python f1.py` … (you can also run `python code/f1.py` from the repo root)

## Note

This series is educational. It is not advice about buying insurance, insurance premiums, insurance claim decisions, investing, or medical matters. The data is the original public learning dataset and does not represent any insurer's current premium-setting or underwriting rules. Health information (smoking, BMI) is for illustration only and is not medical advice. In real premium pricing, using characteristics such as sex, region, or age may be prohibited or restricted under regulatory rules.

---

<a id="en"></a>

**[Korean](#ko)** · **English** · 中文 · 日本語 · O'zbekcha · Русский (translation planned)

---
<a id="ko"></a>
# AI (artificial intelligence) x Business #1 InsurTech_03_Regression model

This is an interactive course that builds a regression model predicting one-year medical costs (claim amounts) from the age, sex, BMI, number of children, smoking status, and region of 1,337 health insurance subscribers. Just press the buttons to follow along, and the same code can be run as is in Google Colab. It has six parts: the averages trap → data cleaning that protects the tail → curves of five models → safety margin and cost → a surrogate model that moves the best model into a rule table → an estimate app. Previous series: Insurtech_01 classification model · 02 classification model in practice.

- Article: Ahn Sangsun (CEO, M-Robo Inc.)
- License: CC BY-NC 4.0 (text, code, figures). Data follows the terms of its original source.
- Public address: https://adminmrobo.github.io/ai-biz-insurtech-03/ (the repo name `adminmrobo/ai-biz-insurtech-03` is a placeholder — to change it, edit CFG in build/kit.py and REPO_URL in code/common.py, then rebuild)
- Part 2, hands-on: https://adminmrobo.github.io/ai-biz-insurtech-04/

## Language

| Language | Folder | Status |
|---|---|---|
| 한국어 | `/` | Source |
| English · 中文 · 日本語 · O'zbekcha · Русский | `en/` `zh/` `ja/` `uz/` `ru/` | Translation pending |

Choose from the language box at the top right of the page. Your choice is remembered in the browser (`it3_lang`), and you can also add `?lang=xx` to the address.

## Chapter list

| Chapter | Files | Title | Type |
|---|---|---|---|
| 1 | `1_charges_question.html` | Average for everyone: the mean trap | Explainer · 4 check questions |
| 2 | `2_data_cleaning.html` | Keep, don't cut: duplicates · outliers · log | How-to · 3 check questions |
| 3 | `3_five_models.html` | Five models, five curves | Animation · 4 check questions · guidelines |
| 4 | `4_margin_lab.html` | Margin and cost lab | Lab · 3 check questions · lab tasks |
| 5 | `5_surrogate_tree.html` | A tree that imitates the best model | Explainer · 4 check questions |
| 6 | `6_quote_app.html` | The standard is the quote: a medical cost estimator app | Summary · 4 check questions · guidelines |

Start page `index.html` · answer key for educators `answers.html` (#a1 … #a6) · 22 check questions in total

## Folder

```
├── index.html · 1_… ~ 6_….html · answers.html · 404.html
├── assets/                   식구 그림(인슈어테크_01·02 와 같은 파일) · hero.webp(키 비주얼) · s{n}.webp(편 끝 장면 1440×800) · c{n}.webp(지도 카드, 장면 가운데 720×660)
├── code/                     정식 코드: common.py(1부·2부 같은 파일), f1.py ~ f6.py
│   └── easy/                 초보용 코드: e1.py ~ e6.py (def·for·if·lambda·들여쓰기 없음)
├── data/                     insurance.csv · split.csv · surrogate_tree.json
├── prompts/                  AI 튜터 프롬프트 ai_prompt_1.md ~ ai_prompt_6.md
├── README.md · LICENSE.md · .nojekyll
```

## Data

- Original source: https://raw.githubusercontent.com/fintech-data/Revolution/main/data/insurance.csv
- `data/insurance.csv` is an **exact copy** of the file above. md5 `d5364d06246fb4bfa4cc7d1ee89ebd0d` (same as the original). 1,338 rows × 7 columns (age, sex, bmi, children, smoker, region, charges).
- The code (`common.load_raw`) reads from the file in the repo first, then from the repo's raw URL, then from the original source URL. You can also set the path with the environment variable `INS_DATA`.
- Cleaning rule (`common.clean`): only remove one completely identical row (row number 581) → 1,337 rows. The target amount (charges) is neither trimmed nor altered. The 139 charges rows and 9 bmi rows outside the IQR are kept as is. No missing values.
- **We do not generate synthetic data or augment the data (no synthetic rows, no row duplication, no added noise to the answers).**
- Part 1 split: stratified 80:20 by 10 charges deciles, `random_state=42` → training 1,069 / test 268 (`data/split.csv`). Part 2 validation: `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` stratified on the same deciles.
- Baseline (predict the training mean $13,250 for everyone): Part 1 test MAE $9,151 · R² −0.0001 · MAE for the top 10% of costs $28,371.
- To reproduce: `cd code && python f1.py` … (you can also run `python code/f1.py` from the repo root)

## Note

This series is educational. It is not advice about buying insurance, insurance premiums, insurance claim decisions, investing, or medical matters. The data is the original public learning dataset and does not represent any insurer's current premium-setting or underwriting rules. Health information (smoking, BMI) is for illustration only and is not medical advice. In real premium pricing, using characteristics such as sex, region, or age may be prohibited or restricted under regulatory rules.

---

<a id="zh"></a>

**[Korean](#ko)** · **English** · 中文 · 日本語 · O'zbekcha · Русский (translation planned)

---
<a id="ko"></a>
# AI（人工智能）x 商业 #1 保险科技_03_回归模型

这是一本交互式教材，用1,337名参保人的年龄、性别、BMI、子女数、是否吸烟和地区来预测一年医疗费用（理赔金额）的回归模型。只需点按钮即可跟着做，同样的代码也可以直接在Google Colab中运行。共六篇：平均值的陷阱 → 保留尾部的数据清洗 → 五个模型的曲线 → 余量与成本 → 把最优模型转为规则表的代理模型 → 报价应用。前一系列：InsurTech_01 分类模型 · 02 分类模型_实战。

- 文章：文章 · 安相善（(株)M-Robo 代表）
- 许可：CC BY-NC 4.0（文章、代码、图画）。数据遵循原出处的条件。
- 公开地址：https://adminmrobo.github.io/ai-biz-insurtech-03/（仓库名 `adminmrobo/ai-biz-insurtech-03` 为暂定 — 如需更改，请修改 build/kit.py 中的 CFG 和 code/common.py 中的 REPO_URL，然后重新构建）
- 第2部实战篇：https://adminmrobo.github.io/ai-biz-insurtech-04/

## 语言

| 语言 | 文件夹 | 状态 |
|---|---|---|
| 한국어 | `/` | 原文 |
| English · 中文 · 日本語 · O'zbekcha · Русский | `en/` `zh/` `ja/` `uz/` `ru/` | 待翻译 |

在页面右上角的语言框中选择。选择会记录在浏览器中（`it3_lang`），也可以在地址后加上 `?lang=xx`。

## 章节列表

| 章 | 文件 | 标题 | 类型 |
|---|---|---|---|
| 1 | `1_charges_question.html` | 对所有人都只给平均值：平均值的陷阱 | 讲解型 · 确认题 4 道 |
| 2 | `2_data_cleaning.html` | 不删除，要守住：重复 · 异常值 · 对数 | 方法型 · 确认题 3 道 |
| 3 | `3_five_models.html` | 五个模型，五条曲线 | 动画型 · 确认题 4 道 · 指南 |
| 4 | `4_margin_lab.html` | 余量与成本实验室 | 实验室型 · 确认题 3 道 · 实验任务 |
| 5 | `5_surrogate_tree.html` | 模仿最优模型的树 | 讲解型 · 确认题 4 道 |
| 6 | `6_quote_app.html` | 标准即报价：医疗费报价应用 | 整理型 · 确认题 4 道 · 指南 |

首页 `index.html` · 教师用答案 `answers.html`（#a1 … #a6）· 确认题共 22 道

## 文件夹

```
├── index.html · 1_… ~ 6_….html · answers.html · 404.html
├── assets/                   식구 그림(인슈어테크_01·02 와 같은 파일) · hero.webp(키 비주얼) · s{n}.webp(편 끝 장면 1440×800) · c{n}.webp(지도 카드, 장면 가운데 720×660)
├── code/                     정식 코드: common.py(1부·2부 같은 파일), f1.py ~ f6.py
│   └── easy/                 초보용 코드: e1.py ~ e6.py (def·for·if·lambda·들여쓰기 없음)
├── data/                     insurance.csv · split.csv · surrogate_tree.json
├── prompts/                  AI 튜터 프롬프트 ai_prompt_1.md ~ ai_prompt_6.md
├── README.md · LICENSE.md · .nojekyll
```

## 数据

- 原始来源：https://raw.githubusercontent.com/fintech-data/Revolution/main/data/insurance.csv
- `data/insurance.csv` 是上述文件的**原样复制**。md5 `d5364d06246fb4bfa4cc7d1ee89ebd0d`（与原文件相同）。1,338行 × 7列（age, sex, bmi, children, smoker, region, charges）。
- 代码（`common.load_raw`）按仓库内文件 → 仓库 raw 地址 → 原始来源地址的顺序读取。也可以通过环境变量 `INS_DATA` 指定路径。
- 清洗规则（`common.clean`）：只删除完全相同的一行（行号581）→ 1,337行。要预测的金额（charges）不做截断或修改。IQR之外的charges 139行、bmi 9行保持原样。无缺失值。
- **不做虚拟数据生成，也不做数据增强（合成行、行复制、给答案加噪声）。**
- 第1部划分：按 charges 十分位分层 80:20，`random_state=42` → 训练 1,069 / 测试 268（`data/split.csv`）。第2部验证：同样按十分位分层的 `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`。
- 基线（对所有人都预测训练均值 $13,250）：第1部测试 MAE $9,151 · R² −0.0001 · 高额前10% MAE $28,371。
- 复现：`cd code && python f1.py` …（在仓库根目录运行 `python code/f1.py` 也可以）

## 注意

本系列为教学说明，不构成投保、保费、理赔审核、投资或医疗方面的建议。数据为公开学习数据的原件，不代表任何真实保险公司当前的保费计算或审核标准。健康信息（吸烟、BMI）仅用于说明，不是医疗建议。在实际保费计算中，使用性别、地区、年龄等特征可能被监管规定禁止或限制。

---

<a id="ja"></a>

**[Korean](#ko)** · **English** · 中文 · 日本語 · O'zbekcha · Русский (translation planned)

---
<a id="ko"></a>
# AI(人工知能) x ビジネス #1 インシュアテック_03_回帰モデル

健康保険加入者1,337人の年齢・性別・BMI・子ども数・喫煙の有無・地域から1年の医療費(請求額)を当てる回帰モデルを作るインタラクティブ教材です。ボタンを押すだけでついて来られ、同じコードをGoogle Colabでそのまま実行できます。平均の落とし穴 → テールを守るデータ整理 → モデル5つの曲線 → 余裕分と費用 → 最良のモデルを規則表へ移す代理モデル → 見積もりアプリまでの6編です。前のシリーズ：インシュアテック_01 分類モデル · 02 分類モデル_実践。

- 文：文 · アン・サンソン ((株)M-Robo 代表)
- ライセンス：CC BY-NC 4.0(文・コード・図)。データは元の出典の条件に従います。
- 公開URL: https://adminmrobo.github.io/ai-biz-insurtech-03/ (リポジトリ名 `adminmrobo/ai-biz-insurtech-03` は仮称です。変更する場合は build/kit.py の CFG と code/common.py の REPO_URL を直してから、ビルドし直してください)
- 第2部 実戦編: https://adminmrobo.github.io/ai-biz-insurtech-04/

## 言語

| 言語 | フォルダ | 状態 |
|---|---|---|
| 한국어 | `/` | 原文 |
| English · 中文 · 日本語 · O'zbekcha · Русский | `en/` `zh/` `ja/` `uz/` `ru/` | 翻訳予定 |

ページ右上の言語ボックスで選びます。選択はブラウザに記憶され(`it3_lang`)、アドレスに `?lang=xx` を付けても切り替えられます。

## 編の一覧

| 編 | ファイル | タイトル | 種類 |
|---|---|---|---|
| 1 | `1_charges_question.html` | みんなに平均だけ: 平均の罠 | 解説型 · 確認問題 4 |
| 2 | `2_data_cleaning.html` | 捨てずに守る: 重複 · 外れ値 · 対数 | 方法型 · 確認問題 3 |
| 3 | `3_five_models.html` | モデル五つ、曲線五本 | アニメーション型 · 確認問題 4 · ガイドライン |
| 4 | `4_margin_lab.html` | 余裕分と費用ラボ | 実験室型 · 確認問題 3 · 実験課題 |
| 5 | `5_surrogate_tree.html` | 最強モデルをまねる木 | 解説型 · 確認問題 4 |
| 6 | `6_quote_app.html` | 基準書がそのまま見積もり: 医療費見積もりアプリ | 整理型 · 確認問題 4 · ガイドライン |

トップ画面 `index.html` · 教員用の解答 `answers.html` (#a1 … #a6) · 確認問題は全部で22問

## フォルダ

```
├── index.html · 1_… ~ 6_….html · answers.html · 404.html
├── assets/                   식구 그림(인슈어테크_01·02 와 같은 파일) · hero.webp(키 비주얼) · s{n}.webp(편 끝 장면 1440×800) · c{n}.webp(지도 카드, 장면 가운데 720×660)
├── code/                     정식 코드: common.py(1부·2부 같은 파일), f1.py ~ f6.py
│   └── easy/                 초보용 코드: e1.py ~ e6.py (def·for·if·lambda·들여쓰기 없음)
├── data/                     insurance.csv · split.csv · surrogate_tree.json
├── prompts/                  AI 튜터 프롬프트 ai_prompt_1.md ~ ai_prompt_6.md
├── README.md · LICENSE.md · .nojekyll
```

## データ

- 原典: https://raw.githubusercontent.com/fintech-data/Revolution/main/data/insurance.csv
- `data/insurance.csv` は上記ファイルを**そのままコピー**したものです。md5 `d5364d06246fb4bfa4cc7d1ee89ebd0d` (原典と同じ)。1,338行 × 7列(age, sex, bmi, children, smoker, region, charges)。
- コード(`common.load_raw`)は、リポジトリ内のファイル → リポジトリの raw アドレス → 原典アドレス の順に読みます。環境変数 `INS_DATA` でパスを指定することもできます。
- 整理規則(`common.clean`): 完全に同じ行1件(行番号581)だけを除く → 1,337行。予測する金額(charges)は切ったり直したりしない。IQR の外側にある charges 139行・bmi 9行はそのまま残す。欠損なし。
- **仮想データの生成・データ拡張(合成行・行の複製・正解へのノイズ付加)は行いません。**
- 第1部の分割: charges の10分位で層化した 80:20、`random_state=42` → 学習 1,069 / 検証 268 (`data/split.csv`)。第2部の検証: 同じ10分位で層化した `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`。
- 基準線(全員に学習平均 $13,250): 第1部の検証 MAE $9,151 · R² −0.0001 · 高額上位10% MAE $28,371。
- 再現: `cd code && python f1.py` … (リポジトリのルートで `python code/f1.py` でも可)

## 注意

このシリーズは教育用の説明です。保険への加入・保険料・保険金の審査・投資・医療について助言するものではありません。データは公開されている学習用データの原典で、実際の保険会社の現在の保険料算定や審査基準を示すものではありません。健康情報(喫煙・BMI)は説明用であり、医療上の助言ではありません。実際の保険料算定で性別・地域・年齢などの特性を使うことは、監督規定により禁止または制限されている場合があります。

---

<a id="uz"></a>

**[Koreyscha](#ko)** · English · 中文 · 日本語 · O'zbekcha · Русский (tarjima kutilmoqda)

---
<a id="ko"></a>
# AI(sun‘iy intellekt) x biznes #1 Insurtech_03_regressiya modeli

1 337 nafar sog‘liqni sug‘urtalash mijozining yoshi, jinsi, BMI, bolalar soni, chekish holati va hududi bo‘yicha 1 yillik tibbiy xarajatni (da’vo summasi) bashorat qiluvchi regressiya modelini yaratish bo‘yicha interaktiv qo‘llanma. Tugmalar bilan kuzatib boring; bir xil kodni Google Colab’da to‘g‘ridan-to‘g‘ri ishga tushiring. O‘rtacha qiymat tuzog‘i → quyruqni saqlaydigan ma’lumotlarni tozalash → beshta modelning egri chiziqlari → zaxira va xarajat → eng yaxshi modelni qoidalar jadvaliga ko‘chiruvchi surrogat model → narx hisoblash ilovasi — jami olti qism. Oldingi seriya: insurtech_01 tasniflash modeli · 02 tasniflash modeli_amaliyot.

- Matn: Ahn Sangsun (M-Robo kompaniyasi rahbari)
- Litsenziya: CC BY-NC 4.0 (matn · kod · rasm). Maʼlumot asl manba shartlariga bo‘ysunadi.
- Ommaviy manzil: https://adminmrobo.github.io/ai-biz-insurtech-03/ (`adminmrobo/ai-biz-insurtech-03` ombor nomi vaqtinchalik — oʻzgartirish uchun build/kit.py dagi CFG va code/common.py dagi REPO_URL ni tahrirlab, qayta yigʻing)
- 2-qism amaliy: https://adminmrobo.github.io/ai-biz-insurtech-04/

## Til

| Til | Papka | Holat |
|---|---|---|
| 한국어 | `/` | Asl |
| English · 中文 · 日本語 · O'zbekcha · Русский | `en/` `zh/` `ja/` `uz/` `ru/` | Tarjima rejalashtirilgan |

Sahifaning oʻng yuqori burchagidagi til oynasidan tanlanadi. Tanlov brauzerda saqlanadi (`it3_lang`), manzilga `?lang=xx` qoʻshsa ham boʻladi.

## Qismlar roʻyxati

| Qism | Fayllar | Sarlavha | Turi |
|---|---|---|---|
| 1 | `1_charges_question.html` | Hammaga faqat oʻrtacha qiymat: oʻrtacha qiymat tuzogi | Izohli tur · tekshiruv savollari 4 ta |
| 2 | `2_data_cleaning.html` | Oʻchirmay saqlang: takrorlar · chetga chiqqanlar · log | Usul turi · tekshiruv savollari 3 ta |
| 3 | `3_five_models.html` | Besh model, besh egri | Animatsiyali tur · tekshiruv savollari 4 ta · qoʻllanma |
| 4 | `4_margin_lab.html` | Zaxira va xarajat laboratoriyasi | Laboratoriya turi · tekshiruv savollari 3 ta · amaliy topshiriq |
| 5 | `5_surrogate_tree.html` | Eng yaxshi modelga taqlid qiluvchi daraxt | Izohli tur · tekshiruv savollari 4 ta |
| 6 | `6_quote_app.html` | Qogʻoz qoida narxlash: tibbiy xarajat narxlash ilovasi | Xulosa turi · tekshiruv savollari 4 ta · qoʻllanma |

Boshlangʻich sahifa `index.html` · oʻqituvchi uchun javoblar `answers.html` (#a1 … #a6) · tekshiruv savollari jami 22 ta

## Papka

```
├── index.html · 1_… ~ 6_….html · answers.html · 404.html
├── assets/                   식구 그림(인슈어테크_01·02 와 같은 파일) · hero.webp(키 비주얼) · s{n}.webp(편 끝 장면 1440×800) · c{n}.webp(지도 카드, 장면 가운데 720×660)
├── code/                     정식 코드: common.py(1부·2부 같은 파일), f1.py ~ f6.py
│   └── easy/                 초보용 코드: e1.py ~ e6.py (def·for·if·lambda·들여쓰기 없음)
├── data/                     insurance.csv · split.csv · surrogate_tree.json
├── prompts/                  AI 튜터 프롬프트 ai_prompt_1.md ~ ai_prompt_6.md
├── README.md · LICENSE.md · .nojekyll
```

## Maʼlumot

- Asl manba: https://raw.githubusercontent.com/fintech-data/Revolution/main/data/insurance.csv
- `data/insurance.csv` yuqoridagi faylning **aynan nusxasi**. md5 `d5364d06246fb4bfa4cc7d1ee89ebd0d` (asl nusxa bilan bir xil). 1 338 qator × 7 ustun (age, sex, bmi, children, smoker, region, charges).
- Kod (`common.load_raw`) avval ombordagi fayl, keyin ombor raw manzili, soʻngra asl manba manzilidan oʻqiydi. Yoʻlni `INS_DATA` muhit oʻzgaruvchisi orqali ham berish mumkin.
- Tozalash qoidasi (`common.clean`): faqat bitta to‘liq bir xil qator (qator raqami 581) olib tashlanadi → 1 337 qator. Maqsadli summa (charges) kesilmaydi va o‘zgartirilmaydi. IQR tashqarisidagi charges 139 qator va bmi 9 qator o‘z holicha qoldiriladi. Bo‘sh qiymatlar yo‘q.
- **Sun’iy maʼlumot yaratilmaydi · maʼlumot kengaytirilmaydi (sintetik qatorlar, qatorlarni takrorlash, javobga shovqin qoʻshish yoʻq).**
- 1-qism ajratish: charges boʻyicha 10 ta kvantil boʻyicha qatlamlangan 80:20, `random_state=42` → oʻquv 1 069 / sinov 268 (`data/split.csv`). 2-qism tekshiruv: xuddi shu 10 kvantil boʻyicha qatlamlangan `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`.
- Asosiy taqqoslash (hammaga oʻquv oʻrtachasi $13 250): 1-qism sinov MAE $9 151 · R² −0,0001 · yuqori 10% xarajat MAE $28 371.
- Qayta ishlab chiqarish: `cd code && python f1.py` … (ombor ildizidan `python code/f1.py` ham ishlaydi)

## Ogohlantirish

Bu seriya taʼlim uchun tushuntirishdir. Sugʻurtaga yozilish, sugʻurta toʻlovi, toʻlov hisoblash, sarmoya yoki tibbiyot boʻyicha maslahat emas. Maʼlumot ochiq oʻquv maʼlumotining asl nusxasi boʻlib, sugʻurta kompaniyasining hozirgi toʻlov yoki koʻrib chiqish mezonlarini bildirmaydi. Sogʻliq maʼlumoti (chekish, BMI) faqat tushuntirish uchun, tibbiy maslahat emas. Haqiqiy sugʻurta toʻlovini hisoblashda jins, hudud, yosh kabi xususiyatlardan foydalanish nazorat qoidalariga koʻra taqiqlangan yoki cheklangan boʻlishi mumkin.

---

<a id="ru"></a>

**[Korean](#ko)** · **English** · 中文 · 日本語 · O'zbekcha · Русский (translation planned)

---
<a id="ko"></a>
# AI (искусственный интеллект) x Бизнес #1 Страхование_03_регрессия

Интерактивный учебник по созданию регрессионной модели, которая предсказывает годовые медицинские расходы (сумму выставленных счетов) по возрасту, полу, ИМТ, числу детей, статусу курения и региону 1,337 держателей health-страховки. Достаточно нажимать кнопки, а тот же код можно запустить в Google Colab без изменений. Шесть выпусков: ловушка среднего → очистка данных, сохраняющая хвост → кривые пяти моделей → запас и затраты → суррогатная модель, переносящая лучшую модель в таблицу правил → приложение для оценки. Предыдущие серии: Инсуртех_01 Классификационная модель · 02 Классификационная модель_практика.

- Текст: Ан Сансун (генеральный директор M-Robo)
- Лицензия: CC BY-NC 4.0 (текст, код, рисунки). Данные соответствуют условиям исходного источника.
- Публичный адрес: https://adminmrobo.github.io/ai-biz-insurtech-03/ (имя репозитория `adminmrobo/ai-biz-insurtech-03` — рабочее; чтобы поменять, исправьте CFG в build/kit.py и REPO_URL в code/common.py и пересоберите)
- Часть 2, практическая: https://adminmrobo.github.io/ai-biz-insurtech-04/

## Язык

| Язык | Папка | Статус |
|---|---|---|
| 한국어 | `/` | Оригинал |
| English · 中文 · 日本語 · O'zbekcha · Русский | `en/` `zh/` `ja/` `uz/` `ru/` | Перевод запланирован |

Язык выбирается в поле в правом верхнем углу страницы. Выбор запоминается в браузере (`it3_lang`), а также можно добавить к адресу `?lang=xx`.

## Список выпусков

| Выпуск | Файлы | Название | Тип |
|---|---|---|---|
| 1 | `1_charges_question.html` | Среднее для всех: ловушка среднего | Объяснение · 4 проверочных вопроса |
| 2 | `2_data_cleaning.html` | Не удалять, а сохранить: дубликаты · выбросы · логарифм | Метод · 3 проверочных вопроса |
| 3 | `3_five_models.html` | Пять моделей, пять кривых | Анимация · 4 проверочных вопроса · рекомендации |
| 4 | `4_margin_lab.html` | Лаборатория запаса и стоимости | Лабораторная · 3 проверочных вопроса · задание |
| 5 | `5_surrogate_tree.html` | Дерево, которое подражает лучшей модели | Объяснение · 4 проверочных вопроса |
| 6 | `6_quote_app.html` | Стандарт — это и есть смета: приложение оценки медрасходов | Обзор · 4 проверочных вопроса · рекомендации |

Стартовая страница `index.html` · ответы для преподавателя `answers.html` (#a1 … #a6) · всего 22 проверочных вопроса

## Папка

```
├── index.html · 1_… ~ 6_….html · answers.html · 404.html
├── assets/                   식구 그림(인슈어테크_01·02 와 같은 파일) · hero.webp(키 비주얼) · s{n}.webp(편 끝 장면 1440×800) · c{n}.webp(지도 카드, 장면 가운데 720×660)
├── code/                     정식 코드: common.py(1부·2부 같은 파일), f1.py ~ f6.py
│   └── easy/                 초보용 코드: e1.py ~ e6.py (def·for·if·lambda·들여쓰기 없음)
├── data/                     insurance.csv · split.csv · surrogate_tree.json
├── prompts/                  AI 튜터 프롬프트 ai_prompt_1.md ~ ai_prompt_6.md
├── README.md · LICENSE.md · .nojekyll
```

## данные

- Первоисточник: https://raw.githubusercontent.com/fintech-data/Revolution/main/data/insurance.csv
- `data/insurance.csv` — **точная копия** указанного файла. md5 `d5364d06246fb4bfa4cc7d1ee89ebd0d` (совпадает с оригиналом). 1 338 строк × 7 столбцов (age, sex, bmi, children, smoker, region, charges).
- Код (`common.load_raw`) читает файл в таком порядке: файл в репозитории → raw-адрес репозитория → адрес первоисточника. Путь можно задать переменной окружения `INS_DATA`.
- Правило очистки (`common.clean`): удаляется одна полностью совпадающая строка (номер строки 581) → 1 337 строк. Целевое значение (charges) не обрезается и не исправляется. 139 строк charges и 9 строк bmi вне IQR оставляются как есть. Пропусков нет.
- **Синтетические данные, аугментацию (искусственные строки, копирование строк, шум в ответах) мы не делаем.**
- Часть 1, разбиение: стратифицированное 80:20 по 10 децилям charges, `random_state=42` → обучение 1 069 / проверка 268 (`data/split.csv`). Часть 2, валидация: `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` по тем же децилям.
- Базовая линия (всем — среднее обучающей выборки, $13 250): в части 1 на проверке MAE $9 151 · R² −0,0001 · MAE для верхних 10% дорогих случаев $28 371.
- Воспроизведение: `cd code && python f1.py` … (можно и из корня репозитория: `python code/f1.py`)

## Важно

Эта серия — учебные объяснения. Это не совет по страхованию, страховым премиям, рассмотрению страховых выплат, инвестициям или медицине. Данные — открытый учебный набор и не отражают действующие тарифы или правила андеррайтинга какой-либо страховой компании. Данные о здоровье (курение, ИМТ) приведены для объяснения и не являются медицинской рекомендацией. При реальном расчёте страховых премий использование таких признаков, как пол, регион или возраст, может быть запрещено или ограничено нормами регулятора.

---

<a id="vi"></a>

**[Tiếng Hàn](#ko)** · English · 中文 · 日本語 · O'zbekcha · Русский (sẽ dịch) · **Tiếng Việt**

---
<a id="ko"></a>
# AI (Trí tuệ nhân tạo) x Kinh doanh #1 Insurtech_03_Mô hình hồi quy

Sách tương tác xây mô hình hồi quy dự đoán chi phí y tế 1 năm (số tiền yêu cầu bồi thường) từ tuổi, giới tính, BMI, số con, hút thuốc và khu vực của 1.337 người có bảo hiểm y tế. Có thể bấm nút để làm theo, và chạy cùng mã trên Google Colab. Gồm sáu tập: cái bẫy của trung bình → xử lý dữ liệu giữ lại phần đuôi → đường cong của năm mô hình → phần dự phòng và chi phí → mô hình thay thế chuyển mô hình tốt nhất thành bảng quy tắc → ứng dụng báo giá. Chuỗi trước: Insurtech_01 mô hình phân loại · 02 phân loại thực hành.

- Bài viết: Ahn Sangsun (Giám đốc điều hành M-Robo)
- Giấy phép: CC BY-NC 4.0 (bài viết, mã, hình). Dữ liệu tuân theo điều kiện của nguồn gốc.
- Địa chỉ công khai: https://adminmrobo.github.io/ai-biz-insurtech-03/ (tên kho `adminmrobo/ai-biz-insurtech-03` chỉ là tạm — muốn đổi thì sửa CFG trong build/kit.py và REPO_URL trong code/common.py, rồi build lại)
- Phần 2 bản thực hành: https://adminmrobo.github.io/ai-biz-insurtech-04/

## Ngôn ngữ

| Ngôn ngữ | Thư mục | Trạng thái |
|---|---|---|
| 한국어 | `/` | Bản gốc |
| English · 中文 · 日本語 · O'zbekcha · Русский | `en/` `zh/` `ja/` `uz/` `ru/` | Dự kiến dịch |

Chọn ở ô ngôn ngữ phía trên bên phải trang. Lựa chọn được ghi nhớ trên trình duyệt (`it3_lang`), hoặc có thể thêm `?lang=xx` vào địa chỉ.

## Danh sách chương

| Chương | Tệp | Tiêu đề | Loại |
|---|---|---|---|
| 1 | `1_charges_question.html` | Chỉ trung bình cho mọi người: Cạm bẫy của trung bình | Giải thích · 4 câu kiểm tra |
| 2 | `2_data_cleaning.html` | Đừng xóa, hãy giữ: trùng lặp · ngoại lệ · log | Thực hành · 3 câu kiểm tra |
| 3 | `3_five_models.html` | Năm mô hình, năm đường cong | Dạng hoạt hình · 4 câu kiểm tra · hướng dẫn |
| 4 | `4_margin_lab.html` | Phòng thí nghiệm dự phòng và chi phí | Dạng phòng thí nghiệm · 3 câu kiểm tra · bài thí nghiệm |
| 5 | `5_surrogate_tree.html` | Cây bắt chước mô hình tốt nhất | Giải thích · 4 câu kiểm tra |
| 6 | `6_quote_app.html` | Bảng tiêu chuẩn chính là báo giá: ứng dụng báo giá chi phí y tế | Dạng tổng kết · 4 câu kiểm tra · hướng dẫn |

Trang đầu `index.html` · đáp án cho giảng viên `answers.html` (#a1 … #a6) · tổng cộng 22 câu kiểm tra.

## Thư mục

```
├── index.html · 1_… ~ 6_….html · answers.html · 404.html
├── assets/                   식구 그림(인슈어테크_01·02 와 같은 파일) · hero.webp(키 비주얼) · s{n}.webp(편 끝 장면 1440×800) · c{n}.webp(지도 카드, 장면 가운데 720×660)
├── code/                     정식 코드: common.py(1부·2부 같은 파일), f1.py ~ f6.py
│   └── easy/                 초보용 코드: e1.py ~ e6.py (def·for·if·lambda·들여쓰기 없음)
├── data/                     insurance.csv · split.csv · surrogate_tree.json
├── prompts/                  AI 튜터 프롬프트 ai_prompt_1.md ~ ai_prompt_6.md
├── README.md · LICENSE.md · .nojekyll
```

## Dữ liệu

- Nguồn gốc: https://raw.githubusercontent.com/fintech-data/Revolution/main/data/insurance.csv
- `data/insurance.csv` là bản **sao y nguyên** của tệp trên. md5 `d5364d06246fb4bfa4cc7d1ee89ebd0d` (giống bản gốc). 1.338 dòng × 7 cột (age, sex, bmi, children, smoker, region, charges).
- Mã (`common.load_raw`) đọc theo thứ tự: tệp trong kho → địa chỉ raw của kho → địa chỉ nguồn gốc. Cũng có thể truyền đường dẫn qua biến môi trường `INS_DATA`.
- Quy tắc làm sạch (`common.clean`): chỉ bỏ 1 dòng trùng hoàn toàn (số dòng 581) → còn 1.337 dòng. Số tiền cần dự đoán (charges) không bị cắt hay sửa. 139 dòng charges và 9 dòng bmi nằm ngoài IQR được giữ nguyên. Không có giá trị thiếu.
- **Không tạo dữ liệu giả · không tăng cường dữ liệu (dòng tổng hợp · nhân đôi dòng · thêm nhiễu vào đáp án).**
- Phần 1, chia: chia tầng theo thập phân vị charges 80:20, `random_state=42` → học 1,069 / kiểm tra 268 (`data/split.csv`). Phần 2, kiểm định: `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` chia tầng theo cùng thập phân vị.
- Đường cơ sở (mức trung bình học $13,250 cho tất cả mọi người): Phần 1, MAE kiểm tra $9,151 · R² −0.0001 · MAE top 10% chi phí cao $28,371.
- Tái lập: `cd code && python f1.py` … (cũng có thể chạy `python code/f1.py` từ thư mục gốc của kho).

## Lưu ý

Chuỗi bài này là phần giải thích phục vụ học tập. Không phải tư vấn mua bảo hiểm, phí bảo hiểm, thẩm định bồi thường, đầu tư hay y tế. Dữ liệu là bản gốc của bộ dữ liệu học tập công khai, không phản ánh biểu phí hay tiêu chuẩn thẩm định hiện hành của bất kỳ công ty bảo hiểm thực tế nào. Thông tin sức khỏe (hút thuốc · BMI) chỉ dùng để minh họa, không phải tư vấn y tế. Trong định phí bảo hiểm thực tế, việc sử dụng các đặc điểm như giới tính, khu vực, tuổi có thể bị cấm hoặc hạn chế theo quy định giám sát.

---

<a id="zh"></a>

**[한국어](#ko) · [English](#en) · [中文](#zh) · [日本語](#ja) · [Oʻzbekcha](#uz) · [Русский](#ru) · [Tiếng Việt](#vi)**

---

<a id="ko"></a>

**[한국어](#ko)** · English · 中文 · 日本語 · O'zbekcha · Русский (翻译待定)

---
<a id="ko"></a>
# AI（人工智能）x 商业 #1 保险科技_03_回归模型

这是一本交互式教材，用1,337名参保人的年龄、性别、BMI、子女数、是否吸烟和地区来预测一年医疗费用（理赔金额）的回归模型。只需点按钮即可跟着做，同样的代码也可以直接在Google Colab中运行。共六篇：平均值的陷阱 → 保留尾部的数据清洗 → 五个模型的曲线 → 余量与成本 → 把最优模型转为规则表的代理模型 → 报价应用。前一系列：InsurTech_01 分类模型 · 02 分类模型_实战。

- 文章：文章 · 安相善（(株)M-Robo 代表）
- 许可：CC BY-NC 4.0（文章、代码、图画）。数据遵循原出处的条件。
- 公开地址：https://adminmrobo.github.io/ai-biz-insurtech-03/（仓库名 `adminmrobo/ai-biz-insurtech-03` 为暂定 — 如需更改，请修改 build/kit.py 中的 CFG 和 code/common.py 中的 REPO_URL，然后重新构建）
- 第2部实战篇：https://adminmrobo.github.io/ai-biz-insurtech-04/

## 语言

| 语言 | 文件夹 | 状态 |
|---|---|---|
| 한국어 | `/` | 原文 |
| English · 中文 · 日本語 · O'zbekcha · Русский | `en/` `zh/` `ja/` `uz/` `ru/` | 待翻译 |

在页面右上角的语言框中选择。选择会记录在浏览器中（`it3_lang`），也可以在地址后加上 `?lang=xx`。

## 章节列表

| 章 | 文件 | 标题 | 类型 |
|---|---|---|---|
| 1 | `1_charges_question.html` | 对所有人都只给平均值：平均值的陷阱 | 讲解型 · 确认题 4 道 |
| 2 | `2_data_cleaning.html` | 不删除，要守住：重复 · 异常值 · 对数 | 方法型 · 确认题 3 道 |
| 3 | `3_five_models.html` | 五个模型，五条曲线 | 动画型 · 确认题 4 道 · 指南 |
| 4 | `4_margin_lab.html` | 余量与成本实验室 | 实验室型 · 确认题 3 道 · 实验任务 |
| 5 | `5_surrogate_tree.html` | 模仿最优模型的树 | 讲解型 · 确认题 4 道 |
| 6 | `6_quote_app.html` | 标准即报价：医疗费报价应用 | 整理型 · 确认题 4 道 · 指南 |

首页 `index.html` · 教师用答案 `answers.html`（#a1 … #a6）· 确认题共 22 道

## 文件夹

```
├── index.html · 1_… ~ 6_….html · answers.html · 404.html
├── assets/                   식구 그림(인슈어테크_01·02 와 같은 파일) · hero.webp(키 비주얼) · s{n}.webp(편 끝 장면 1440×800) · c{n}.webp(지도 카드, 장면 가운데 720×660)
├── code/                     정식 코드: common.py(1부·2부 같은 파일), f1.py ~ f6.py
│   └── easy/                 초보용 코드: e1.py ~ e6.py (def·for·if·lambda·들여쓰기 없음)
├── data/                     insurance.csv · split.csv · surrogate_tree.json
├── prompts/                  AI 튜터 프롬프트 ai_prompt_1.md ~ ai_prompt_6.md
├── README.md · LICENSE.md · .nojekyll
```

## 数据

- 原始来源：https://raw.githubusercontent.com/fintech-data/Revolution/main/data/insurance.csv
- `data/insurance.csv` 是上述文件的**原样复制**。md5 `d5364d06246fb4bfa4cc7d1ee89ebd0d`（与原文件相同）。1,338行 × 7列（age, sex, bmi, children, smoker, region, charges）。
- 代码（`common.load_raw`）按仓库内文件 → 仓库 raw 地址 → 原始来源地址的顺序读取。也可以通过环境变量 `INS_DATA` 指定路径。
- 清洗规则（`common.clean`）：只删除完全相同的一行（行号581）→ 1,337行。要预测的金额（charges）不做截断或修改。IQR之外的charges 139行、bmi 9行保持原样。无缺失值。
- **不做虚拟数据生成，也不做数据增强（合成行、行复制、给答案加噪声）。**
- 第1部划分：按 charges 十分位分层 80:20，`random_state=42` → 训练 1,069 / 测试 268（`data/split.csv`）。第2部验证：同样按十分位分层的 `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`。
- 基线（对所有人都预测训练均值 $13,250）：第1部测试 MAE $9,151 · R² −0.0001 · 高额前10% MAE $28,371。
- 复现：`cd code && python f1.py` …（在仓库根目录运行 `python code/f1.py` 也可以）

## 注意

本系列为教学说明，不构成投保、保费、理赔审核、投资或医疗方面的建议。数据为公开学习数据的原件，不代表任何真实保险公司当前的保费计算或审核标准。健康信息（吸烟、BMI）仅用于说明，不是医疗建议。在实际保费计算中，使用性别、地区、年龄等特征可能被监管规定禁止或限制。

---

<a id="en"></a>

**[Korean](#ko)** · **English** · 中文 · 日本語 · O'zbekcha · Русский (translation planned)

---
<a id="ko"></a>
# AI (artificial intelligence) x Business #1 InsurTech_03_Regression model

This is an interactive course that builds a regression model predicting one-year medical costs (claim amounts) from the age, sex, BMI, number of children, smoking status, and region of 1,337 health insurance subscribers. Just press the buttons to follow along, and the same code can be run as is in Google Colab. It has six parts: the averages trap → data cleaning that protects the tail → curves of five models → safety margin and cost → a surrogate model that moves the best model into a rule table → an estimate app. Previous series: Insurtech_01 classification model · 02 classification model in practice.

- Article: Ahn Sangsun (CEO, M-Robo Inc.)
- License: CC BY-NC 4.0 (text, code, figures). Data follows the terms of its original source.
- Public address: https://adminmrobo.github.io/ai-biz-insurtech-03/ (the repo name `adminmrobo/ai-biz-insurtech-03` is a placeholder — to change it, edit CFG in build/kit.py and REPO_URL in code/common.py, then rebuild)
- Part 2, hands-on: https://adminmrobo.github.io/ai-biz-insurtech-04/

## Language

| Language | Folder | Status |
|---|---|---|
| 한국어 | `/` | Source |
| English · 中文 · 日本語 · O'zbekcha · Русский | `en/` `zh/` `ja/` `uz/` `ru/` | Translation pending |

Choose from the language box at the top right of the page. Your choice is remembered in the browser (`it3_lang`), and you can also add `?lang=xx` to the address.

## Chapter list

| Chapter | Files | Title | Type |
|---|---|---|---|
| 1 | `1_charges_question.html` | Average for everyone: the mean trap | Explainer · 4 check questions |
| 2 | `2_data_cleaning.html` | Keep, don't cut: duplicates · outliers · log | How-to · 3 check questions |
| 3 | `3_five_models.html` | Five models, five curves | Animation · 4 check questions · guidelines |
| 4 | `4_margin_lab.html` | Margin and cost lab | Lab · 3 check questions · lab tasks |
| 5 | `5_surrogate_tree.html` | A tree that imitates the best model | Explainer · 4 check questions |
| 6 | `6_quote_app.html` | The standard is the quote: a medical cost estimator app | Summary · 4 check questions · guidelines |

Start page `index.html` · answer key for educators `answers.html` (#a1 … #a6) · 22 check questions in total

## Folder

```
├── index.html · 1_… ~ 6_….html · answers.html · 404.html
├── assets/                   식구 그림(인슈어테크_01·02 와 같은 파일) · hero.webp(키 비주얼) · s{n}.webp(편 끝 장면 1440×800) · c{n}.webp(지도 카드, 장면 가운데 720×660)
├── code/                     정식 코드: common.py(1부·2부 같은 파일), f1.py ~ f6.py
│   └── easy/                 초보용 코드: e1.py ~ e6.py (def·for·if·lambda·들여쓰기 없음)
├── data/                     insurance.csv · split.csv · surrogate_tree.json
├── prompts/                  AI 튜터 프롬프트 ai_prompt_1.md ~ ai_prompt_6.md
├── README.md · LICENSE.md · .nojekyll
```

## Data

- Original source: https://raw.githubusercontent.com/fintech-data/Revolution/main/data/insurance.csv
- `data/insurance.csv` is an **exact copy** of the file above. md5 `d5364d06246fb4bfa4cc7d1ee89ebd0d` (same as the original). 1,338 rows × 7 columns (age, sex, bmi, children, smoker, region, charges).
- The code (`common.load_raw`) reads from the file in the repo first, then from the repo's raw URL, then from the original source URL. You can also set the path with the environment variable `INS_DATA`.
- Cleaning rule (`common.clean`): only remove one completely identical row (row number 581) → 1,337 rows. The target amount (charges) is neither trimmed nor altered. The 139 charges rows and 9 bmi rows outside the IQR are kept as is. No missing values.
- **We do not generate synthetic data or augment the data (no synthetic rows, no row duplication, no added noise to the answers).**
- Part 1 split: stratified 80:20 by 10 charges deciles, `random_state=42` → training 1,069 / test 268 (`data/split.csv`). Part 2 validation: `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` stratified on the same deciles.
- Baseline (predict the training mean $13,250 for everyone): Part 1 test MAE $9,151 · R² −0.0001 · MAE for the top 10% of costs $28,371.
- To reproduce: `cd code && python f1.py` … (you can also run `python code/f1.py` from the repo root)

## Note

This series is educational. It is not advice about buying insurance, insurance premiums, insurance claim decisions, investing, or medical matters. The data is the original public learning dataset and does not represent any insurer's current premium-setting or underwriting rules. Health information (smoking, BMI) is for illustration only and is not medical advice. In real premium pricing, using characteristics such as sex, region, or age may be prohibited or restricted under regulatory rules.

---

<a id="zh"></a>

**[한국어](#ko)** · English · 中文 · 日本語 · O'zbekcha · Русский (翻译待定)

---
<a id="ko"></a>
# AI（人工智能）x 商业 #1 保险科技_03_回归模型

这是一本交互式教材，用1,337名参保人的年龄、性别、BMI、子女数、是否吸烟和地区来预测一年医疗费用（理赔金额）的回归模型。只需点按钮即可跟着做，同样的代码也可以直接在Google Colab中运行。共六篇：平均值的陷阱 → 保留尾部的数据清洗 → 五个模型的曲线 → 余量与成本 → 把最优模型转为规则表的代理模型 → 报价应用。前一系列：InsurTech_01 分类模型 · 02 分类模型_实战。

- 文章：文章 · 安相善（(株)M-Robo 代表）
- 许可：CC BY-NC 4.0（文章、代码、图画）。数据遵循原出处的条件。
- 公开地址：https://adminmrobo.github.io/ai-biz-insurtech-03/（仓库名 `adminmrobo/ai-biz-insurtech-03` 为暂定 — 如需更改，请修改 build/kit.py 中的 CFG 和 code/common.py 中的 REPO_URL，然后重新构建）
- 第2部实战篇：https://adminmrobo.github.io/ai-biz-insurtech-04/

## 语言

| 语言 | 文件夹 | 状态 |
|---|---|---|
| 한국어 | `/` | 原文 |
| English · 中文 · 日本語 · O'zbekcha · Русский | `en/` `zh/` `ja/` `uz/` `ru/` | 待翻译 |

在页面右上角的语言框中选择。选择会记录在浏览器中（`it3_lang`），也可以在地址后加上 `?lang=xx`。

## 章节列表

| 章 | 文件 | 标题 | 类型 |
|---|---|---|---|
| 1 | `1_charges_question.html` | 对所有人都只给平均值：平均值的陷阱 | 讲解型 · 确认题 4 道 |
| 2 | `2_data_cleaning.html` | 不删除，要守住：重复 · 异常值 · 对数 | 方法型 · 确认题 3 道 |
| 3 | `3_five_models.html` | 五个模型，五条曲线 | 动画型 · 确认题 4 道 · 指南 |
| 4 | `4_margin_lab.html` | 余量与成本实验室 | 实验室型 · 确认题 3 道 · 实验任务 |
| 5 | `5_surrogate_tree.html` | 模仿最优模型的树 | 讲解型 · 确认题 4 道 |
| 6 | `6_quote_app.html` | 标准即报价：医疗费报价应用 | 整理型 · 确认题 4 道 · 指南 |

首页 `index.html` · 教师用答案 `answers.html`（#a1 … #a6）· 确认题共 22 道

## 文件夹

```
├── index.html · 1_… ~ 6_….html · answers.html · 404.html
├── assets/                   식구 그림(인슈어테크_01·02 와 같은 파일) · hero.webp(키 비주얼) · s{n}.webp(편 끝 장면 1440×800) · c{n}.webp(지도 카드, 장면 가운데 720×660)
├── code/                     정식 코드: common.py(1부·2부 같은 파일), f1.py ~ f6.py
│   └── easy/                 초보용 코드: e1.py ~ e6.py (def·for·if·lambda·들여쓰기 없음)
├── data/                     insurance.csv · split.csv · surrogate_tree.json
├── prompts/                  AI 튜터 프롬프트 ai_prompt_1.md ~ ai_prompt_6.md
├── README.md · LICENSE.md · .nojekyll
```

## 数据

- 原始来源：https://raw.githubusercontent.com/fintech-data/Revolution/main/data/insurance.csv
- `data/insurance.csv` 是上述文件的**原样复制**。md5 `d5364d06246fb4bfa4cc7d1ee89ebd0d`（与原文件相同）。1,338行 × 7列（age, sex, bmi, children, smoker, region, charges）。
- 代码（`common.load_raw`）按仓库内文件 → 仓库 raw 地址 → 原始来源地址的顺序读取。也可以通过环境变量 `INS_DATA` 指定路径。
- 清洗规则（`common.clean`）：只删除完全相同的一行（行号581）→ 1,337行。要预测的金额（charges）不做截断或修改。IQR之外的charges 139行、bmi 9行保持原样。无缺失值。
- **不做虚拟数据生成，也不做数据增强（合成行、行复制、给答案加噪声）。**
- 第1部划分：按 charges 十分位分层 80:20，`random_state=42` → 训练 1,069 / 测试 268（`data/split.csv`）。第2部验证：同样按十分位分层的 `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`。
- 基线（对所有人都预测训练均值 $13,250）：第1部测试 MAE $9,151 · R² −0.0001 · 高额前10% MAE $28,371。
- 复现：`cd code && python f1.py` …（在仓库根目录运行 `python code/f1.py` 也可以）

## 注意

本系列为教学说明，不构成投保、保费、理赔审核、投资或医疗方面的建议。数据为公开学习数据的原件，不代表任何真实保险公司当前的保费计算或审核标准。健康信息（吸烟、BMI）仅用于说明，不是医疗建议。在实际保费计算中，使用性别、地区、年龄等特征可能被监管规定禁止或限制。

---

<a id="ja"></a>

**[한국어](#ko)** · English · 中文 · 日本語 · O'zbekcha · Русский (翻译待定)

---
<a id="ko"></a>
# AI(人工知能) x ビジネス #1 インシュアテック_03_回帰モデル

健康保険加入者1,337人の年齢・性別・BMI・子ども数・喫煙の有無・地域から1年の医療費(請求額)を当てる回帰モデルを作るインタラクティブ教材です。ボタンを押すだけでついて来られ、同じコードをGoogle Colabでそのまま実行できます。平均の落とし穴 → テールを守るデータ整理 → モデル5つの曲線 → 余裕分と費用 → 最良のモデルを規則表へ移す代理モデル → 見積もりアプリまでの6編です。前のシリーズ：インシュアテック_01 分類モデル · 02 分類モデル_実践。

- 文：文 · アン・サンソン ((株)M-Robo 代表)
- ライセンス：CC BY-NC 4.0(文・コード・図)。データは元の出典の条件に従います。
- 公開URL: https://adminmrobo.github.io/ai-biz-insurtech-03/ (リポジトリ名 `adminmrobo/ai-biz-insurtech-03` は仮称です。変更する場合は build/kit.py の CFG と code/common.py の REPO_URL を直してから、ビルドし直してください)
- 第2部 実戦編: https://adminmrobo.github.io/ai-biz-insurtech-04/

## 言語

| 言語 | フォルダ | 状態 |
|---|---|---|
| 한국어 | `/` | 原文 |
| English · 中文 · 日本語 · O'zbekcha · Русский | `en/` `zh/` `ja/` `uz/` `ru/` | 翻訳予定 |

ページ右上の言語ボックスで選びます。選択はブラウザに記憶され(`it3_lang`)、アドレスに `?lang=xx` を付けても切り替えられます。

## 編の一覧

| 編 | ファイル | タイトル | 種類 |
|---|---|---|---|
| 1 | `1_charges_question.html` | みんなに平均だけ: 平均の罠 | 解説型 · 確認問題 4 |
| 2 | `2_data_cleaning.html` | 捨てずに守る: 重複 · 外れ値 · 対数 | 方法型 · 確認問題 3 |
| 3 | `3_five_models.html` | モデル五つ、曲線五本 | アニメーション型 · 確認問題 4 · ガイドライン |
| 4 | `4_margin_lab.html` | 余裕分と費用ラボ | 実験室型 · 確認問題 3 · 実験課題 |
| 5 | `5_surrogate_tree.html` | 最強モデルをまねる木 | 解説型 · 確認問題 4 |
| 6 | `6_quote_app.html` | 基準書がそのまま見積もり: 医療費見積もりアプリ | 整理型 · 確認問題 4 · ガイドライン |

トップ画面 `index.html` · 教員用の解答 `answers.html` (#a1 … #a6) · 確認問題は全部で22問

## フォルダ

```
├── index.html · 1_… ~ 6_….html · answers.html · 404.html
├── assets/                   식구 그림(인슈어테크_01·02 와 같은 파일) · hero.webp(키 비주얼) · s{n}.webp(편 끝 장면 1440×800) · c{n}.webp(지도 카드, 장면 가운데 720×660)
├── code/                     정식 코드: common.py(1부·2부 같은 파일), f1.py ~ f6.py
│   └── easy/                 초보용 코드: e1.py ~ e6.py (def·for·if·lambda·들여쓰기 없음)
├── data/                     insurance.csv · split.csv · surrogate_tree.json
├── prompts/                  AI 튜터 프롬프트 ai_prompt_1.md ~ ai_prompt_6.md
├── README.md · LICENSE.md · .nojekyll
```

## データ

- 原典: https://raw.githubusercontent.com/fintech-data/Revolution/main/data/insurance.csv
- `data/insurance.csv` は上記ファイルを**そのままコピー**したものです。md5 `d5364d06246fb4bfa4cc7d1ee89ebd0d` (原典と同じ)。1,338行 × 7列(age, sex, bmi, children, smoker, region, charges)。
- コード(`common.load_raw`)は、リポジトリ内のファイル → リポジトリの raw アドレス → 原典アドレス の順に読みます。環境変数 `INS_DATA` でパスを指定することもできます。
- 整理規則(`common.clean`): 完全に同じ行1件(行番号581)だけを除く → 1,337行。予測する金額(charges)は切ったり直したりしない。IQR の外側にある charges 139行・bmi 9行はそのまま残す。欠損なし。
- **仮想データの生成・データ拡張(合成行・行の複製・正解へのノイズ付加)は行いません。**
- 第1部の分割: charges の10分位で層化した 80:20、`random_state=42` → 学習 1,069 / 検証 268 (`data/split.csv`)。第2部の検証: 同じ10分位で層化した `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`。
- 基準線(全員に学習平均 $13,250): 第1部の検証 MAE $9,151 · R² −0.0001 · 高額上位10% MAE $28,371。
- 再現: `cd code && python f1.py` … (リポジトリのルートで `python code/f1.py` でも可)

## 注意

このシリーズは教育用の説明です。保険への加入・保険料・保険金の審査・投資・医療について助言するものではありません。データは公開されている学習用データの原典で、実際の保険会社の現在の保険料算定や審査基準を示すものではありません。健康情報(喫煙・BMI)は説明用であり、医療上の助言ではありません。実際の保険料算定で性別・地域・年齢などの特性を使うことは、監督規定により禁止または制限されている場合があります。

---

<a id="uz"></a>

**[Koreyscha](#ko)** · English · 中文 · 日本語 · O'zbekcha · Русский (tarjima kutilmoqda)

---
<a id="ko"></a>
# AI(sun‘iy intellekt) x biznes #1 Insurtech_03_regressiya modeli

1 337 nafar sog‘liqni sug‘urtalash mijozining yoshi, jinsi, BMI, bolalar soni, chekish holati va hududi bo‘yicha 1 yillik tibbiy xarajatni (da’vo summasi) bashorat qiluvchi regressiya modelini yaratish bo‘yicha interaktiv qo‘llanma. Tugmalar bilan kuzatib boring; bir xil kodni Google Colab’da to‘g‘ridan-to‘g‘ri ishga tushiring. O‘rtacha qiymat tuzog‘i → quyruqni saqlaydigan ma’lumotlarni tozalash → beshta modelning egri chiziqlari → zaxira va xarajat → eng yaxshi modelni qoidalar jadvaliga ko‘chiruvchi surrogat model → narx hisoblash ilovasi — jami olti qism. Oldingi seriya: insurtech_01 tasniflash modeli · 02 tasniflash modeli_amaliyot.

- Matn: Ahn Sangsun (M-Robo kompaniyasi rahbari)
- Litsenziya: CC BY-NC 4.0 (matn · kod · rasm). Maʼlumot asl manba shartlariga bo‘ysunadi.
- Ommaviy manzil: https://adminmrobo.github.io/ai-biz-insurtech-03/ (`adminmrobo/ai-biz-insurtech-03` ombor nomi vaqtinchalik — oʻzgartirish uchun build/kit.py dagi CFG va code/common.py dagi REPO_URL ni tahrirlab, qayta yigʻing)
- 2-qism amaliy: https://adminmrobo.github.io/ai-biz-insurtech-04/

## Til

| Til | Papka | Holat |
|---|---|---|
| 한국어 | `/` | Asl |
| English · 中文 · 日本語 · O'zbekcha · Русский | `en/` `zh/` `ja/` `uz/` `ru/` | Tarjima rejalashtirilgan |

Sahifaning oʻng yuqori burchagidagi til oynasidan tanlanadi. Tanlov brauzerda saqlanadi (`it3_lang`), manzilga `?lang=xx` qoʻshsa ham boʻladi.

## Qismlar roʻyxati

| Qism | Fayllar | Sarlavha | Turi |
|---|---|---|---|
| 1 | `1_charges_question.html` | Hammaga faqat oʻrtacha qiymat: oʻrtacha qiymat tuzogi | Izohli tur · tekshiruv savollari 4 ta |
| 2 | `2_data_cleaning.html` | Oʻchirmay saqlang: takrorlar · chetga chiqqanlar · log | Usul turi · tekshiruv savollari 3 ta |
| 3 | `3_five_models.html` | Besh model, besh egri | Animatsiyali tur · tekshiruv savollari 4 ta · qoʻllanma |
| 4 | `4_margin_lab.html` | Zaxira va xarajat laboratoriyasi | Laboratoriya turi · tekshiruv savollari 3 ta · amaliy topshiriq |
| 5 | `5_surrogate_tree.html` | Eng yaxshi modelga taqlid qiluvchi daraxt | Izohli tur · tekshiruv savollari 4 ta |
| 6 | `6_quote_app.html` | Qogʻoz qoida narxlash: tibbiy xarajat narxlash ilovasi | Xulosa turi · tekshiruv savollari 4 ta · qoʻllanma |

Boshlangʻich sahifa `index.html` · oʻqituvchi uchun javoblar `answers.html` (#a1 … #a6) · tekshiruv savollari jami 22 ta

## Papka

```
├── index.html · 1_… ~ 6_….html · answers.html · 404.html
├── assets/                   식구 그림(인슈어테크_01·02 와 같은 파일) · hero.webp(키 비주얼) · s{n}.webp(편 끝 장면 1440×800) · c{n}.webp(지도 카드, 장면 가운데 720×660)
├── code/                     정식 코드: common.py(1부·2부 같은 파일), f1.py ~ f6.py
│   └── easy/                 초보용 코드: e1.py ~ e6.py (def·for·if·lambda·들여쓰기 없음)
├── data/                     insurance.csv · split.csv · surrogate_tree.json
├── prompts/                  AI 튜터 프롬프트 ai_prompt_1.md ~ ai_prompt_6.md
├── README.md · LICENSE.md · .nojekyll
```

## Maʼlumot

- Asl manba: https://raw.githubusercontent.com/fintech-data/Revolution/main/data/insurance.csv
- `data/insurance.csv` yuqoridagi faylning **aynan nusxasi**. md5 `d5364d06246fb4bfa4cc7d1ee89ebd0d` (asl nusxa bilan bir xil). 1 338 qator × 7 ustun (age, sex, bmi, children, smoker, region, charges).
- Kod (`common.load_raw`) avval ombordagi fayl, keyin ombor raw manzili, soʻngra asl manba manzilidan oʻqiydi. Yoʻlni `INS_DATA` muhit oʻzgaruvchisi orqali ham berish mumkin.
- Tozalash qoidasi (`common.clean`): faqat bitta to‘liq bir xil qator (qator raqami 581) olib tashlanadi → 1 337 qator. Maqsadli summa (charges) kesilmaydi va o‘zgartirilmaydi. IQR tashqarisidagi charges 139 qator va bmi 9 qator o‘z holicha qoldiriladi. Bo‘sh qiymatlar yo‘q.
- **Sun’iy maʼlumot yaratilmaydi · maʼlumot kengaytirilmaydi (sintetik qatorlar, qatorlarni takrorlash, javobga shovqin qoʻshish yoʻq).**
- 1-qism ajratish: charges boʻyicha 10 ta kvantil boʻyicha qatlamlangan 80:20, `random_state=42` → oʻquv 1 069 / sinov 268 (`data/split.csv`). 2-qism tekshiruv: xuddi shu 10 kvantil boʻyicha qatlamlangan `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`.
- Asosiy taqqoslash (hammaga oʻquv oʻrtachasi $13 250): 1-qism sinov MAE $9 151 · R² −0,0001 · yuqori 10% xarajat MAE $28 371.
- Qayta ishlab chiqarish: `cd code && python f1.py` … (ombor ildizidan `python code/f1.py` ham ishlaydi)

## Ogohlantirish

Bu seriya taʼlim uchun tushuntirishdir. Sugʻurtaga yozilish, sugʻurta toʻlovi, toʻlov hisoblash, sarmoya yoki tibbiyot boʻyicha maslahat emas. Maʼlumot ochiq oʻquv maʼlumotining asl nusxasi boʻlib, sugʻurta kompaniyasining hozirgi toʻlov yoki koʻrib chiqish mezonlarini bildirmaydi. Sogʻliq maʼlumoti (chekish, BMI) faqat tushuntirish uchun, tibbiy maslahat emas. Haqiqiy sugʻurta toʻlovini hisoblashda jins, hudud, yosh kabi xususiyatlardan foydalanish nazorat qoidalariga koʻra taqiqlangan yoki cheklangan boʻlishi mumkin.

---

<a id="ru"></a>

**[한국어](#ko)** · English · 中文 · 日本語 · O'zbekcha · Русский (翻译待定)

---
<a id="ko"></a>
# AI (искусственный интеллект) x Бизнес #1 Страхование_03_регрессия

Интерактивный учебник по созданию регрессионной модели, которая предсказывает годовые медицинские расходы (сумму выставленных счетов) по возрасту, полу, ИМТ, числу детей, статусу курения и региону 1,337 держателей health-страховки. Достаточно нажимать кнопки, а тот же код можно запустить в Google Colab без изменений. Шесть выпусков: ловушка среднего → очистка данных, сохраняющая хвост → кривые пяти моделей → запас и затраты → суррогатная модель, переносящая лучшую модель в таблицу правил → приложение для оценки. Предыдущие серии: Инсуртех_01 Классификационная модель · 02 Классификационная модель_практика.

- Текст: Ан Сансун (генеральный директор M-Robo)
- Лицензия: CC BY-NC 4.0 (текст, код, рисунки). Данные соответствуют условиям исходного источника.
- Публичный адрес: https://adminmrobo.github.io/ai-biz-insurtech-03/ (имя репозитория `adminmrobo/ai-biz-insurtech-03` — рабочее; чтобы поменять, исправьте CFG в build/kit.py и REPO_URL в code/common.py и пересоберите)
- Часть 2, практическая: https://adminmrobo.github.io/ai-biz-insurtech-04/

## Язык

| Язык | Папка | Статус |
|---|---|---|
| 한국어 | `/` | Оригинал |
| English · 中文 · 日本語 · O'zbekcha · Русский | `en/` `zh/` `ja/` `uz/` `ru/` | Перевод запланирован |

Язык выбирается в поле в правом верхнем углу страницы. Выбор запоминается в браузере (`it3_lang`), а также можно добавить к адресу `?lang=xx`.

## Список выпусков

| Выпуск | Файлы | Название | Тип |
|---|---|---|---|
| 1 | `1_charges_question.html` | Среднее для всех: ловушка среднего | Объяснение · 4 проверочных вопроса |
| 2 | `2_data_cleaning.html` | Не удалять, а сохранить: дубликаты · выбросы · логарифм | Метод · 3 проверочных вопроса |
| 3 | `3_five_models.html` | Пять моделей, пять кривых | Анимация · 4 проверочных вопроса · рекомендации |
| 4 | `4_margin_lab.html` | Лаборатория запаса и стоимости | Лабораторная · 3 проверочных вопроса · задание |
| 5 | `5_surrogate_tree.html` | Дерево, которое подражает лучшей модели | Объяснение · 4 проверочных вопроса |
| 6 | `6_quote_app.html` | Стандарт — это и есть смета: приложение оценки медрасходов | Обзор · 4 проверочных вопроса · рекомендации |

Стартовая страница `index.html` · ответы для преподавателя `answers.html` (#a1 … #a6) · всего 22 проверочных вопроса

## Папка

```
├── index.html · 1_… ~ 6_….html · answers.html · 404.html
├── assets/                   식구 그림(인슈어테크_01·02 와 같은 파일) · hero.webp(키 비주얼) · s{n}.webp(편 끝 장면 1440×800) · c{n}.webp(지도 카드, 장면 가운데 720×660)
├── code/                     정식 코드: common.py(1부·2부 같은 파일), f1.py ~ f6.py
│   └── easy/                 초보용 코드: e1.py ~ e6.py (def·for·if·lambda·들여쓰기 없음)
├── data/                     insurance.csv · split.csv · surrogate_tree.json
├── prompts/                  AI 튜터 프롬프트 ai_prompt_1.md ~ ai_prompt_6.md
├── README.md · LICENSE.md · .nojekyll
```

## данные

- Первоисточник: https://raw.githubusercontent.com/fintech-data/Revolution/main/data/insurance.csv
- `data/insurance.csv` — **точная копия** указанного файла. md5 `d5364d06246fb4bfa4cc7d1ee89ebd0d` (совпадает с оригиналом). 1 338 строк × 7 столбцов (age, sex, bmi, children, smoker, region, charges).
- Код (`common.load_raw`) читает файл в таком порядке: файл в репозитории → raw-адрес репозитория → адрес первоисточника. Путь можно задать переменной окружения `INS_DATA`.
- Правило очистки (`common.clean`): удаляется одна полностью совпадающая строка (номер строки 581) → 1 337 строк. Целевое значение (charges) не обрезается и не исправляется. 139 строк charges и 9 строк bmi вне IQR оставляются как есть. Пропусков нет.
- **Синтетические данные, аугментацию (искусственные строки, копирование строк, шум в ответах) мы не делаем.**
- Часть 1, разбиение: стратифицированное 80:20 по 10 децилям charges, `random_state=42` → обучение 1 069 / проверка 268 (`data/split.csv`). Часть 2, валидация: `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` по тем же децилям.
- Базовая линия (всем — среднее обучающей выборки, $13 250): в части 1 на проверке MAE $9 151 · R² −0,0001 · MAE для верхних 10% дорогих случаев $28 371.
- Воспроизведение: `cd code && python f1.py` … (можно и из корня репозитория: `python code/f1.py`)

## Важно

Эта серия — учебные объяснения. Это не совет по страхованию, страховым премиям, рассмотрению страховых выплат, инвестициям или медицине. Данные — открытый учебный набор и не отражают действующие тарифы или правила андеррайтинга какой-либо страховой компании. Данные о здоровье (курение, ИМТ) приведены для объяснения и не являются медицинской рекомендацией. При реальном расчёте страховых премий использование таких признаков, как пол, регион или возраст, может быть запрещено или ограничено нормами регулятора.

---

<a id="vi"></a>

**[Tiếng Hàn](#ko)** · English · 中文 · 日本語 · O'zbekcha · Русский (sẽ dịch) · **Tiếng Việt**

---
<a id="ko"></a>
# AI (Trí tuệ nhân tạo) x Kinh doanh #1 Insurtech_03_Mô hình hồi quy

Sách tương tác xây mô hình hồi quy dự đoán chi phí y tế 1 năm (số tiền yêu cầu bồi thường) từ tuổi, giới tính, BMI, số con, hút thuốc và khu vực của 1.337 người có bảo hiểm y tế. Có thể bấm nút để làm theo, và chạy cùng mã trên Google Colab. Gồm sáu tập: cái bẫy của trung bình → xử lý dữ liệu giữ lại phần đuôi → đường cong của năm mô hình → phần dự phòng và chi phí → mô hình thay thế chuyển mô hình tốt nhất thành bảng quy tắc → ứng dụng báo giá. Chuỗi trước: Insurtech_01 mô hình phân loại · 02 phân loại thực hành.

- Bài viết: Ahn Sangsun (Giám đốc điều hành M-Robo)
- Giấy phép: CC BY-NC 4.0 (bài viết, mã, hình). Dữ liệu tuân theo điều kiện của nguồn gốc.
- Địa chỉ công khai: https://adminmrobo.github.io/ai-biz-insurtech-03/ (tên kho `adminmrobo/ai-biz-insurtech-03` chỉ là tạm — muốn đổi thì sửa CFG trong build/kit.py và REPO_URL trong code/common.py, rồi build lại)
- Phần 2 bản thực hành: https://adminmrobo.github.io/ai-biz-insurtech-04/

## Ngôn ngữ

| Ngôn ngữ | Thư mục | Trạng thái |
|---|---|---|
| 한국어 | `/` | Bản gốc |
| English · 中文 · 日本語 · O'zbekcha · Русский | `en/` `zh/` `ja/` `uz/` `ru/` | Dự kiến dịch |

Chọn ở ô ngôn ngữ phía trên bên phải trang. Lựa chọn được ghi nhớ trên trình duyệt (`it3_lang`), hoặc có thể thêm `?lang=xx` vào địa chỉ.

## Danh sách chương

| Chương | Tệp | Tiêu đề | Loại |
|---|---|---|---|
| 1 | `1_charges_question.html` | Chỉ trung bình cho mọi người: Cạm bẫy của trung bình | Giải thích · 4 câu kiểm tra |
| 2 | `2_data_cleaning.html` | Đừng xóa, hãy giữ: trùng lặp · ngoại lệ · log | Thực hành · 3 câu kiểm tra |
| 3 | `3_five_models.html` | Năm mô hình, năm đường cong | Dạng hoạt hình · 4 câu kiểm tra · hướng dẫn |
| 4 | `4_margin_lab.html` | Phòng thí nghiệm dự phòng và chi phí | Dạng phòng thí nghiệm · 3 câu kiểm tra · bài thí nghiệm |
| 5 | `5_surrogate_tree.html` | Cây bắt chước mô hình tốt nhất | Giải thích · 4 câu kiểm tra |
| 6 | `6_quote_app.html` | Bảng tiêu chuẩn chính là báo giá: ứng dụng báo giá chi phí y tế | Dạng tổng kết · 4 câu kiểm tra · hướng dẫn |

Trang đầu `index.html` · đáp án cho giảng viên `answers.html` (#a1 … #a6) · tổng cộng 22 câu kiểm tra.

## Thư mục

```
├── index.html · 1_… ~ 6_….html · answers.html · 404.html
├── assets/                   식구 그림(인슈어테크_01·02 와 같은 파일) · hero.webp(키 비주얼) · s{n}.webp(편 끝 장면 1440×800) · c{n}.webp(지도 카드, 장면 가운데 720×660)
├── code/                     정식 코드: common.py(1부·2부 같은 파일), f1.py ~ f6.py
│   └── easy/                 초보용 코드: e1.py ~ e6.py (def·for·if·lambda·들여쓰기 없음)
├── data/                     insurance.csv · split.csv · surrogate_tree.json
├── prompts/                  AI 튜터 프롬프트 ai_prompt_1.md ~ ai_prompt_6.md
├── README.md · LICENSE.md · .nojekyll
```

## Dữ liệu

- Nguồn gốc: https://raw.githubusercontent.com/fintech-data/Revolution/main/data/insurance.csv
- `data/insurance.csv` là bản **sao y nguyên** của tệp trên. md5 `d5364d06246fb4bfa4cc7d1ee89ebd0d` (giống bản gốc). 1.338 dòng × 7 cột (age, sex, bmi, children, smoker, region, charges).
- Mã (`common.load_raw`) đọc theo thứ tự: tệp trong kho → địa chỉ raw của kho → địa chỉ nguồn gốc. Cũng có thể truyền đường dẫn qua biến môi trường `INS_DATA`.
- Quy tắc làm sạch (`common.clean`): chỉ bỏ 1 dòng trùng hoàn toàn (số dòng 581) → còn 1.337 dòng. Số tiền cần dự đoán (charges) không bị cắt hay sửa. 139 dòng charges và 9 dòng bmi nằm ngoài IQR được giữ nguyên. Không có giá trị thiếu.
- **Không tạo dữ liệu giả · không tăng cường dữ liệu (dòng tổng hợp · nhân đôi dòng · thêm nhiễu vào đáp án).**
- Phần 1, chia: chia tầng theo thập phân vị charges 80:20, `random_state=42` → học 1,069 / kiểm tra 268 (`data/split.csv`). Phần 2, kiểm định: `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` chia tầng theo cùng thập phân vị.
- Đường cơ sở (mức trung bình học $13,250 cho tất cả mọi người): Phần 1, MAE kiểm tra $9,151 · R² −0.0001 · MAE top 10% chi phí cao $28,371.
- Tái lập: `cd code && python f1.py` … (cũng có thể chạy `python code/f1.py` từ thư mục gốc của kho).

## Lưu ý

Chuỗi bài này là phần giải thích phục vụ học tập. Không phải tư vấn mua bảo hiểm, phí bảo hiểm, thẩm định bồi thường, đầu tư hay y tế. Dữ liệu là bản gốc của bộ dữ liệu học tập công khai, không phản ánh biểu phí hay tiêu chuẩn thẩm định hiện hành của bất kỳ công ty bảo hiểm thực tế nào. Thông tin sức khỏe (hút thuốc · BMI) chỉ dùng để minh họa, không phải tư vấn y tế. Trong định phí bảo hiểm thực tế, việc sử dụng các đặc điểm như giới tính, khu vực, tuổi có thể bị cấm hoặc hạn chế theo quy định giám sát.

---

<a id="ja"></a>

**[한국어](#ko) · [English](#en) · [中文](#zh) · [日本語](#ja) · [Oʻzbekcha](#uz) · [Русский](#ru) · [Tiếng Việt](#vi)**

---

<a id="ko"></a>

**[한국어](#ko)** · English · 中文 · 日本語 · O'zbekcha · Русский (翻訳予定)

---
<a id="ko"></a>
# AI(人工知能) x ビジネス #1 インシュアテック_03_回帰モデル

健康保険加入者1,337人の年齢・性別・BMI・子ども数・喫煙の有無・地域から1年の医療費(請求額)を当てる回帰モデルを作るインタラクティブ教材です。ボタンを押すだけでついて来られ、同じコードをGoogle Colabでそのまま実行できます。平均の落とし穴 → テールを守るデータ整理 → モデル5つの曲線 → 余裕分と費用 → 最良のモデルを規則表へ移す代理モデル → 見積もりアプリまでの6編です。前のシリーズ：インシュアテック_01 分類モデル · 02 分類モデル_実践。

- 文：文 · アン・サンソン ((株)M-Robo 代表)
- ライセンス：CC BY-NC 4.0(文・コード・図)。データは元の出典の条件に従います。
- 公開URL: https://adminmrobo.github.io/ai-biz-insurtech-03/ (リポジトリ名 `adminmrobo/ai-biz-insurtech-03` は仮称です。変更する場合は build/kit.py の CFG と code/common.py の REPO_URL を直してから、ビルドし直してください)
- 第2部 実戦編: https://adminmrobo.github.io/ai-biz-insurtech-04/

## 言語

| 言語 | フォルダ | 状態 |
|---|---|---|
| 한국어 | `/` | 原文 |
| English · 中文 · 日本語 · O'zbekcha · Русский | `en/` `zh/` `ja/` `uz/` `ru/` | 翻訳予定 |

ページ右上の言語ボックスで選びます。選択はブラウザに記憶され(`it3_lang`)、アドレスに `?lang=xx` を付けても切り替えられます。

## 編の一覧

| 編 | ファイル | タイトル | 種類 |
|---|---|---|---|
| 1 | `1_charges_question.html` | みんなに平均だけ: 平均の罠 | 解説型 · 確認問題 4 |
| 2 | `2_data_cleaning.html` | 捨てずに守る: 重複 · 外れ値 · 対数 | 方法型 · 確認問題 3 |
| 3 | `3_five_models.html` | モデル五つ、曲線五本 | アニメーション型 · 確認問題 4 · ガイドライン |
| 4 | `4_margin_lab.html` | 余裕分と費用ラボ | 実験室型 · 確認問題 3 · 実験課題 |
| 5 | `5_surrogate_tree.html` | 最強モデルをまねる木 | 解説型 · 確認問題 4 |
| 6 | `6_quote_app.html` | 基準書がそのまま見積もり: 医療費見積もりアプリ | 整理型 · 確認問題 4 · ガイドライン |

トップ画面 `index.html` · 教員用の解答 `answers.html` (#a1 … #a6) · 確認問題は全部で22問

## フォルダ

```
├── index.html · 1_… ~ 6_….html · answers.html · 404.html
├── assets/                   식구 그림(인슈어테크_01·02 와 같은 파일) · hero.webp(키 비주얼) · s{n}.webp(편 끝 장면 1440×800) · c{n}.webp(지도 카드, 장면 가운데 720×660)
├── code/                     정식 코드: common.py(1부·2부 같은 파일), f1.py ~ f6.py
│   └── easy/                 초보용 코드: e1.py ~ e6.py (def·for·if·lambda·들여쓰기 없음)
├── data/                     insurance.csv · split.csv · surrogate_tree.json
├── prompts/                  AI 튜터 프롬프트 ai_prompt_1.md ~ ai_prompt_6.md
├── README.md · LICENSE.md · .nojekyll
```

## データ

- 原典: https://raw.githubusercontent.com/fintech-data/Revolution/main/data/insurance.csv
- `data/insurance.csv` は上記ファイルを**そのままコピー**したものです。md5 `d5364d06246fb4bfa4cc7d1ee89ebd0d` (原典と同じ)。1,338行 × 7列(age, sex, bmi, children, smoker, region, charges)。
- コード(`common.load_raw`)は、リポジトリ内のファイル → リポジトリの raw アドレス → 原典アドレス の順に読みます。環境変数 `INS_DATA` でパスを指定することもできます。
- 整理規則(`common.clean`): 完全に同じ行1件(行番号581)だけを除く → 1,337行。予測する金額(charges)は切ったり直したりしない。IQR の外側にある charges 139行・bmi 9行はそのまま残す。欠損なし。
- **仮想データの生成・データ拡張(合成行・行の複製・正解へのノイズ付加)は行いません。**
- 第1部の分割: charges の10分位で層化した 80:20、`random_state=42` → 学習 1,069 / 検証 268 (`data/split.csv`)。第2部の検証: 同じ10分位で層化した `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`。
- 基準線(全員に学習平均 $13,250): 第1部の検証 MAE $9,151 · R² −0.0001 · 高額上位10% MAE $28,371。
- 再現: `cd code && python f1.py` … (リポジトリのルートで `python code/f1.py` でも可)

## 注意

このシリーズは教育用の説明です。保険への加入・保険料・保険金の審査・投資・医療について助言するものではありません。データは公開されている学習用データの原典で、実際の保険会社の現在の保険料算定や審査基準を示すものではありません。健康情報(喫煙・BMI)は説明用であり、医療上の助言ではありません。実際の保険料算定で性別・地域・年齢などの特性を使うことは、監督規定により禁止または制限されている場合があります。

---

<a id="en"></a>

**[Korean](#ko)** · **English** · 中文 · 日本語 · O'zbekcha · Русский (translation planned)

---
<a id="ko"></a>
# AI (artificial intelligence) x Business #1 InsurTech_03_Regression model

This is an interactive course that builds a regression model predicting one-year medical costs (claim amounts) from the age, sex, BMI, number of children, smoking status, and region of 1,337 health insurance subscribers. Just press the buttons to follow along, and the same code can be run as is in Google Colab. It has six parts: the averages trap → data cleaning that protects the tail → curves of five models → safety margin and cost → a surrogate model that moves the best model into a rule table → an estimate app. Previous series: Insurtech_01 classification model · 02 classification model in practice.

- Article: Ahn Sangsun (CEO, M-Robo Inc.)
- License: CC BY-NC 4.0 (text, code, figures). Data follows the terms of its original source.
- Public address: https://adminmrobo.github.io/ai-biz-insurtech-03/ (the repo name `adminmrobo/ai-biz-insurtech-03` is a placeholder — to change it, edit CFG in build/kit.py and REPO_URL in code/common.py, then rebuild)
- Part 2, hands-on: https://adminmrobo.github.io/ai-biz-insurtech-04/

## Language

| Language | Folder | Status |
|---|---|---|
| 한국어 | `/` | Source |
| English · 中文 · 日本語 · O'zbekcha · Русский | `en/` `zh/` `ja/` `uz/` `ru/` | Translation pending |

Choose from the language box at the top right of the page. Your choice is remembered in the browser (`it3_lang`), and you can also add `?lang=xx` to the address.

## Chapter list

| Chapter | Files | Title | Type |
|---|---|---|---|
| 1 | `1_charges_question.html` | Average for everyone: the mean trap | Explainer · 4 check questions |
| 2 | `2_data_cleaning.html` | Keep, don't cut: duplicates · outliers · log | How-to · 3 check questions |
| 3 | `3_five_models.html` | Five models, five curves | Animation · 4 check questions · guidelines |
| 4 | `4_margin_lab.html` | Margin and cost lab | Lab · 3 check questions · lab tasks |
| 5 | `5_surrogate_tree.html` | A tree that imitates the best model | Explainer · 4 check questions |
| 6 | `6_quote_app.html` | The standard is the quote: a medical cost estimator app | Summary · 4 check questions · guidelines |

Start page `index.html` · answer key for educators `answers.html` (#a1 … #a6) · 22 check questions in total

## Folder

```
├── index.html · 1_… ~ 6_….html · answers.html · 404.html
├── assets/                   식구 그림(인슈어테크_01·02 와 같은 파일) · hero.webp(키 비주얼) · s{n}.webp(편 끝 장면 1440×800) · c{n}.webp(지도 카드, 장면 가운데 720×660)
├── code/                     정식 코드: common.py(1부·2부 같은 파일), f1.py ~ f6.py
│   └── easy/                 초보용 코드: e1.py ~ e6.py (def·for·if·lambda·들여쓰기 없음)
├── data/                     insurance.csv · split.csv · surrogate_tree.json
├── prompts/                  AI 튜터 프롬프트 ai_prompt_1.md ~ ai_prompt_6.md
├── README.md · LICENSE.md · .nojekyll
```

## Data

- Original source: https://raw.githubusercontent.com/fintech-data/Revolution/main/data/insurance.csv
- `data/insurance.csv` is an **exact copy** of the file above. md5 `d5364d06246fb4bfa4cc7d1ee89ebd0d` (same as the original). 1,338 rows × 7 columns (age, sex, bmi, children, smoker, region, charges).
- The code (`common.load_raw`) reads from the file in the repo first, then from the repo's raw URL, then from the original source URL. You can also set the path with the environment variable `INS_DATA`.
- Cleaning rule (`common.clean`): only remove one completely identical row (row number 581) → 1,337 rows. The target amount (charges) is neither trimmed nor altered. The 139 charges rows and 9 bmi rows outside the IQR are kept as is. No missing values.
- **We do not generate synthetic data or augment the data (no synthetic rows, no row duplication, no added noise to the answers).**
- Part 1 split: stratified 80:20 by 10 charges deciles, `random_state=42` → training 1,069 / test 268 (`data/split.csv`). Part 2 validation: `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` stratified on the same deciles.
- Baseline (predict the training mean $13,250 for everyone): Part 1 test MAE $9,151 · R² −0.0001 · MAE for the top 10% of costs $28,371.
- To reproduce: `cd code && python f1.py` … (you can also run `python code/f1.py` from the repo root)

## Note

This series is educational. It is not advice about buying insurance, insurance premiums, insurance claim decisions, investing, or medical matters. The data is the original public learning dataset and does not represent any insurer's current premium-setting or underwriting rules. Health information (smoking, BMI) is for illustration only and is not medical advice. In real premium pricing, using characteristics such as sex, region, or age may be prohibited or restricted under regulatory rules.

---

<a id="zh"></a>

**[한국어](#ko)** · English · 中文 · 日本語 · O'zbekcha · Русский (翻訳予定)

---
<a id="ko"></a>
# AI（人工智能）x 商业 #1 保险科技_03_回归模型

这是一本交互式教材，用1,337名参保人的年龄、性别、BMI、子女数、是否吸烟和地区来预测一年医疗费用（理赔金额）的回归模型。只需点按钮即可跟着做，同样的代码也可以直接在Google Colab中运行。共六篇：平均值的陷阱 → 保留尾部的数据清洗 → 五个模型的曲线 → 余量与成本 → 把最优模型转为规则表的代理模型 → 报价应用。前一系列：InsurTech_01 分类模型 · 02 分类模型_实战。

- 文章：文章 · 安相善（(株)M-Robo 代表）
- 许可：CC BY-NC 4.0（文章、代码、图画）。数据遵循原出处的条件。
- 公开地址：https://adminmrobo.github.io/ai-biz-insurtech-03/（仓库名 `adminmrobo/ai-biz-insurtech-03` 为暂定 — 如需更改，请修改 build/kit.py 中的 CFG 和 code/common.py 中的 REPO_URL，然后重新构建）
- 第2部实战篇：https://adminmrobo.github.io/ai-biz-insurtech-04/

## 语言

| 语言 | 文件夹 | 状态 |
|---|---|---|
| 한국어 | `/` | 原文 |
| English · 中文 · 日本語 · O'zbekcha · Русский | `en/` `zh/` `ja/` `uz/` `ru/` | 待翻译 |

在页面右上角的语言框中选择。选择会记录在浏览器中（`it3_lang`），也可以在地址后加上 `?lang=xx`。

## 章节列表

| 章 | 文件 | 标题 | 类型 |
|---|---|---|---|
| 1 | `1_charges_question.html` | 对所有人都只给平均值：平均值的陷阱 | 讲解型 · 确认题 4 道 |
| 2 | `2_data_cleaning.html` | 不删除，要守住：重复 · 异常值 · 对数 | 方法型 · 确认题 3 道 |
| 3 | `3_five_models.html` | 五个模型，五条曲线 | 动画型 · 确认题 4 道 · 指南 |
| 4 | `4_margin_lab.html` | 余量与成本实验室 | 实验室型 · 确认题 3 道 · 实验任务 |
| 5 | `5_surrogate_tree.html` | 模仿最优模型的树 | 讲解型 · 确认题 4 道 |
| 6 | `6_quote_app.html` | 标准即报价：医疗费报价应用 | 整理型 · 确认题 4 道 · 指南 |

首页 `index.html` · 教师用答案 `answers.html`（#a1 … #a6）· 确认题共 22 道

## 文件夹

```
├── index.html · 1_… ~ 6_….html · answers.html · 404.html
├── assets/                   식구 그림(인슈어테크_01·02 와 같은 파일) · hero.webp(키 비주얼) · s{n}.webp(편 끝 장면 1440×800) · c{n}.webp(지도 카드, 장면 가운데 720×660)
├── code/                     정식 코드: common.py(1부·2부 같은 파일), f1.py ~ f6.py
│   └── easy/                 초보용 코드: e1.py ~ e6.py (def·for·if·lambda·들여쓰기 없음)
├── data/                     insurance.csv · split.csv · surrogate_tree.json
├── prompts/                  AI 튜터 프롬프트 ai_prompt_1.md ~ ai_prompt_6.md
├── README.md · LICENSE.md · .nojekyll
```

## 数据

- 原始来源：https://raw.githubusercontent.com/fintech-data/Revolution/main/data/insurance.csv
- `data/insurance.csv` 是上述文件的**原样复制**。md5 `d5364d06246fb4bfa4cc7d1ee89ebd0d`（与原文件相同）。1,338行 × 7列（age, sex, bmi, children, smoker, region, charges）。
- 代码（`common.load_raw`）按仓库内文件 → 仓库 raw 地址 → 原始来源地址的顺序读取。也可以通过环境变量 `INS_DATA` 指定路径。
- 清洗规则（`common.clean`）：只删除完全相同的一行（行号581）→ 1,337行。要预测的金额（charges）不做截断或修改。IQR之外的charges 139行、bmi 9行保持原样。无缺失值。
- **不做虚拟数据生成，也不做数据增强（合成行、行复制、给答案加噪声）。**
- 第1部划分：按 charges 十分位分层 80:20，`random_state=42` → 训练 1,069 / 测试 268（`data/split.csv`）。第2部验证：同样按十分位分层的 `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`。
- 基线（对所有人都预测训练均值 $13,250）：第1部测试 MAE $9,151 · R² −0.0001 · 高额前10% MAE $28,371。
- 复现：`cd code && python f1.py` …（在仓库根目录运行 `python code/f1.py` 也可以）

## 注意

本系列为教学说明，不构成投保、保费、理赔审核、投资或医疗方面的建议。数据为公开学习数据的原件，不代表任何真实保险公司当前的保费计算或审核标准。健康信息（吸烟、BMI）仅用于说明，不是医疗建议。在实际保费计算中，使用性别、地区、年龄等特征可能被监管规定禁止或限制。

---

<a id="ja"></a>

**[한국어](#ko)** · English · 中文 · 日本語 · O'zbekcha · Русский (翻訳予定)

---
<a id="ko"></a>
# AI(人工知能) x ビジネス #1 インシュアテック_03_回帰モデル

健康保険加入者1,337人の年齢・性別・BMI・子ども数・喫煙の有無・地域から1年の医療費(請求額)を当てる回帰モデルを作るインタラクティブ教材です。ボタンを押すだけでついて来られ、同じコードをGoogle Colabでそのまま実行できます。平均の落とし穴 → テールを守るデータ整理 → モデル5つの曲線 → 余裕分と費用 → 最良のモデルを規則表へ移す代理モデル → 見積もりアプリまでの6編です。前のシリーズ：インシュアテック_01 分類モデル · 02 分類モデル_実践。

- 文：文 · アン・サンソン ((株)M-Robo 代表)
- ライセンス：CC BY-NC 4.0(文・コード・図)。データは元の出典の条件に従います。
- 公開URL: https://adminmrobo.github.io/ai-biz-insurtech-03/ (リポジトリ名 `adminmrobo/ai-biz-insurtech-03` は仮称です。変更する場合は build/kit.py の CFG と code/common.py の REPO_URL を直してから、ビルドし直してください)
- 第2部 実戦編: https://adminmrobo.github.io/ai-biz-insurtech-04/

## 言語

| 言語 | フォルダ | 状態 |
|---|---|---|
| 한국어 | `/` | 原文 |
| English · 中文 · 日本語 · O'zbekcha · Русский | `en/` `zh/` `ja/` `uz/` `ru/` | 翻訳予定 |

ページ右上の言語ボックスで選びます。選択はブラウザに記憶され(`it3_lang`)、アドレスに `?lang=xx` を付けても切り替えられます。

## 編の一覧

| 編 | ファイル | タイトル | 種類 |
|---|---|---|---|
| 1 | `1_charges_question.html` | みんなに平均だけ: 平均の罠 | 解説型 · 確認問題 4 |
| 2 | `2_data_cleaning.html` | 捨てずに守る: 重複 · 外れ値 · 対数 | 方法型 · 確認問題 3 |
| 3 | `3_five_models.html` | モデル五つ、曲線五本 | アニメーション型 · 確認問題 4 · ガイドライン |
| 4 | `4_margin_lab.html` | 余裕分と費用ラボ | 実験室型 · 確認問題 3 · 実験課題 |
| 5 | `5_surrogate_tree.html` | 最強モデルをまねる木 | 解説型 · 確認問題 4 |
| 6 | `6_quote_app.html` | 基準書がそのまま見積もり: 医療費見積もりアプリ | 整理型 · 確認問題 4 · ガイドライン |

トップ画面 `index.html` · 教員用の解答 `answers.html` (#a1 … #a6) · 確認問題は全部で22問

## フォルダ

```
├── index.html · 1_… ~ 6_….html · answers.html · 404.html
├── assets/                   식구 그림(인슈어테크_01·02 와 같은 파일) · hero.webp(키 비주얼) · s{n}.webp(편 끝 장면 1440×800) · c{n}.webp(지도 카드, 장면 가운데 720×660)
├── code/                     정식 코드: common.py(1부·2부 같은 파일), f1.py ~ f6.py
│   └── easy/                 초보용 코드: e1.py ~ e6.py (def·for·if·lambda·들여쓰기 없음)
├── data/                     insurance.csv · split.csv · surrogate_tree.json
├── prompts/                  AI 튜터 프롬프트 ai_prompt_1.md ~ ai_prompt_6.md
├── README.md · LICENSE.md · .nojekyll
```

## データ

- 原典: https://raw.githubusercontent.com/fintech-data/Revolution/main/data/insurance.csv
- `data/insurance.csv` は上記ファイルを**そのままコピー**したものです。md5 `d5364d06246fb4bfa4cc7d1ee89ebd0d` (原典と同じ)。1,338行 × 7列(age, sex, bmi, children, smoker, region, charges)。
- コード(`common.load_raw`)は、リポジトリ内のファイル → リポジトリの raw アドレス → 原典アドレス の順に読みます。環境変数 `INS_DATA` でパスを指定することもできます。
- 整理規則(`common.clean`): 完全に同じ行1件(行番号581)だけを除く → 1,337行。予測する金額(charges)は切ったり直したりしない。IQR の外側にある charges 139行・bmi 9行はそのまま残す。欠損なし。
- **仮想データの生成・データ拡張(合成行・行の複製・正解へのノイズ付加)は行いません。**
- 第1部の分割: charges の10分位で層化した 80:20、`random_state=42` → 学習 1,069 / 検証 268 (`data/split.csv`)。第2部の検証: 同じ10分位で層化した `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`。
- 基準線(全員に学習平均 $13,250): 第1部の検証 MAE $9,151 · R² −0.0001 · 高額上位10% MAE $28,371。
- 再現: `cd code && python f1.py` … (リポジトリのルートで `python code/f1.py` でも可)

## 注意

このシリーズは教育用の説明です。保険への加入・保険料・保険金の審査・投資・医療について助言するものではありません。データは公開されている学習用データの原典で、実際の保険会社の現在の保険料算定や審査基準を示すものではありません。健康情報(喫煙・BMI)は説明用であり、医療上の助言ではありません。実際の保険料算定で性別・地域・年齢などの特性を使うことは、監督規定により禁止または制限されている場合があります。

---

<a id="uz"></a>

**[Koreyscha](#ko)** · English · 中文 · 日本語 · O'zbekcha · Русский (tarjima kutilmoqda)

---
<a id="ko"></a>
# AI(sun‘iy intellekt) x biznes #1 Insurtech_03_regressiya modeli

1 337 nafar sog‘liqni sug‘urtalash mijozining yoshi, jinsi, BMI, bolalar soni, chekish holati va hududi bo‘yicha 1 yillik tibbiy xarajatni (da’vo summasi) bashorat qiluvchi regressiya modelini yaratish bo‘yicha interaktiv qo‘llanma. Tugmalar bilan kuzatib boring; bir xil kodni Google Colab’da to‘g‘ridan-to‘g‘ri ishga tushiring. O‘rtacha qiymat tuzog‘i → quyruqni saqlaydigan ma’lumotlarni tozalash → beshta modelning egri chiziqlari → zaxira va xarajat → eng yaxshi modelni qoidalar jadvaliga ko‘chiruvchi surrogat model → narx hisoblash ilovasi — jami olti qism. Oldingi seriya: insurtech_01 tasniflash modeli · 02 tasniflash modeli_amaliyot.

- Matn: Ahn Sangsun (M-Robo kompaniyasi rahbari)
- Litsenziya: CC BY-NC 4.0 (matn · kod · rasm). Maʼlumot asl manba shartlariga bo‘ysunadi.
- Ommaviy manzil: https://adminmrobo.github.io/ai-biz-insurtech-03/ (`adminmrobo/ai-biz-insurtech-03` ombor nomi vaqtinchalik — oʻzgartirish uchun build/kit.py dagi CFG va code/common.py dagi REPO_URL ni tahrirlab, qayta yigʻing)
- 2-qism amaliy: https://adminmrobo.github.io/ai-biz-insurtech-04/

## Til

| Til | Papka | Holat |
|---|---|---|
| 한국어 | `/` | Asl |
| English · 中文 · 日本語 · O'zbekcha · Русский | `en/` `zh/` `ja/` `uz/` `ru/` | Tarjima rejalashtirilgan |

Sahifaning oʻng yuqori burchagidagi til oynasidan tanlanadi. Tanlov brauzerda saqlanadi (`it3_lang`), manzilga `?lang=xx` qoʻshsa ham boʻladi.

## Qismlar roʻyxati

| Qism | Fayllar | Sarlavha | Turi |
|---|---|---|---|
| 1 | `1_charges_question.html` | Hammaga faqat oʻrtacha qiymat: oʻrtacha qiymat tuzogi | Izohli tur · tekshiruv savollari 4 ta |
| 2 | `2_data_cleaning.html` | Oʻchirmay saqlang: takrorlar · chetga chiqqanlar · log | Usul turi · tekshiruv savollari 3 ta |
| 3 | `3_five_models.html` | Besh model, besh egri | Animatsiyali tur · tekshiruv savollari 4 ta · qoʻllanma |
| 4 | `4_margin_lab.html` | Zaxira va xarajat laboratoriyasi | Laboratoriya turi · tekshiruv savollari 3 ta · amaliy topshiriq |
| 5 | `5_surrogate_tree.html` | Eng yaxshi modelga taqlid qiluvchi daraxt | Izohli tur · tekshiruv savollari 4 ta |
| 6 | `6_quote_app.html` | Qogʻoz qoida narxlash: tibbiy xarajat narxlash ilovasi | Xulosa turi · tekshiruv savollari 4 ta · qoʻllanma |

Boshlangʻich sahifa `index.html` · oʻqituvchi uchun javoblar `answers.html` (#a1 … #a6) · tekshiruv savollari jami 22 ta

## Papka

```
├── index.html · 1_… ~ 6_….html · answers.html · 404.html
├── assets/                   식구 그림(인슈어테크_01·02 와 같은 파일) · hero.webp(키 비주얼) · s{n}.webp(편 끝 장면 1440×800) · c{n}.webp(지도 카드, 장면 가운데 720×660)
├── code/                     정식 코드: common.py(1부·2부 같은 파일), f1.py ~ f6.py
│   └── easy/                 초보용 코드: e1.py ~ e6.py (def·for·if·lambda·들여쓰기 없음)
├── data/                     insurance.csv · split.csv · surrogate_tree.json
├── prompts/                  AI 튜터 프롬프트 ai_prompt_1.md ~ ai_prompt_6.md
├── README.md · LICENSE.md · .nojekyll
```

## Maʼlumot

- Asl manba: https://raw.githubusercontent.com/fintech-data/Revolution/main/data/insurance.csv
- `data/insurance.csv` yuqoridagi faylning **aynan nusxasi**. md5 `d5364d06246fb4bfa4cc7d1ee89ebd0d` (asl nusxa bilan bir xil). 1 338 qator × 7 ustun (age, sex, bmi, children, smoker, region, charges).
- Kod (`common.load_raw`) avval ombordagi fayl, keyin ombor raw manzili, soʻngra asl manba manzilidan oʻqiydi. Yoʻlni `INS_DATA` muhit oʻzgaruvchisi orqali ham berish mumkin.
- Tozalash qoidasi (`common.clean`): faqat bitta to‘liq bir xil qator (qator raqami 581) olib tashlanadi → 1 337 qator. Maqsadli summa (charges) kesilmaydi va o‘zgartirilmaydi. IQR tashqarisidagi charges 139 qator va bmi 9 qator o‘z holicha qoldiriladi. Bo‘sh qiymatlar yo‘q.
- **Sun’iy maʼlumot yaratilmaydi · maʼlumot kengaytirilmaydi (sintetik qatorlar, qatorlarni takrorlash, javobga shovqin qoʻshish yoʻq).**
- 1-qism ajratish: charges boʻyicha 10 ta kvantil boʻyicha qatlamlangan 80:20, `random_state=42` → oʻquv 1 069 / sinov 268 (`data/split.csv`). 2-qism tekshiruv: xuddi shu 10 kvantil boʻyicha qatlamlangan `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`.
- Asosiy taqqoslash (hammaga oʻquv oʻrtachasi $13 250): 1-qism sinov MAE $9 151 · R² −0,0001 · yuqori 10% xarajat MAE $28 371.
- Qayta ishlab chiqarish: `cd code && python f1.py` … (ombor ildizidan `python code/f1.py` ham ishlaydi)

## Ogohlantirish

Bu seriya taʼlim uchun tushuntirishdir. Sugʻurtaga yozilish, sugʻurta toʻlovi, toʻlov hisoblash, sarmoya yoki tibbiyot boʻyicha maslahat emas. Maʼlumot ochiq oʻquv maʼlumotining asl nusxasi boʻlib, sugʻurta kompaniyasining hozirgi toʻlov yoki koʻrib chiqish mezonlarini bildirmaydi. Sogʻliq maʼlumoti (chekish, BMI) faqat tushuntirish uchun, tibbiy maslahat emas. Haqiqiy sugʻurta toʻlovini hisoblashda jins, hudud, yosh kabi xususiyatlardan foydalanish nazorat qoidalariga koʻra taqiqlangan yoki cheklangan boʻlishi mumkin.

---

<a id="ru"></a>

**[한국어](#ko)** · English · 中文 · 日本語 · O'zbekcha · Русский (翻訳予定)

---
<a id="ko"></a>
# AI (искусственный интеллект) x Бизнес #1 Страхование_03_регрессия

Интерактивный учебник по созданию регрессионной модели, которая предсказывает годовые медицинские расходы (сумму выставленных счетов) по возрасту, полу, ИМТ, числу детей, статусу курения и региону 1,337 держателей health-страховки. Достаточно нажимать кнопки, а тот же код можно запустить в Google Colab без изменений. Шесть выпусков: ловушка среднего → очистка данных, сохраняющая хвост → кривые пяти моделей → запас и затраты → суррогатная модель, переносящая лучшую модель в таблицу правил → приложение для оценки. Предыдущие серии: Инсуртех_01 Классификационная модель · 02 Классификационная модель_практика.

- Текст: Ан Сансун (генеральный директор M-Robo)
- Лицензия: CC BY-NC 4.0 (текст, код, рисунки). Данные соответствуют условиям исходного источника.
- Публичный адрес: https://adminmrobo.github.io/ai-biz-insurtech-03/ (имя репозитория `adminmrobo/ai-biz-insurtech-03` — рабочее; чтобы поменять, исправьте CFG в build/kit.py и REPO_URL в code/common.py и пересоберите)
- Часть 2, практическая: https://adminmrobo.github.io/ai-biz-insurtech-04/

## Язык

| Язык | Папка | Статус |
|---|---|---|
| 한국어 | `/` | Оригинал |
| English · 中文 · 日本語 · O'zbekcha · Русский | `en/` `zh/` `ja/` `uz/` `ru/` | Перевод запланирован |

Язык выбирается в поле в правом верхнем углу страницы. Выбор запоминается в браузере (`it3_lang`), а также можно добавить к адресу `?lang=xx`.

## Список выпусков

| Выпуск | Файлы | Название | Тип |
|---|---|---|---|
| 1 | `1_charges_question.html` | Среднее для всех: ловушка среднего | Объяснение · 4 проверочных вопроса |
| 2 | `2_data_cleaning.html` | Не удалять, а сохранить: дубликаты · выбросы · логарифм | Метод · 3 проверочных вопроса |
| 3 | `3_five_models.html` | Пять моделей, пять кривых | Анимация · 4 проверочных вопроса · рекомендации |
| 4 | `4_margin_lab.html` | Лаборатория запаса и стоимости | Лабораторная · 3 проверочных вопроса · задание |
| 5 | `5_surrogate_tree.html` | Дерево, которое подражает лучшей модели | Объяснение · 4 проверочных вопроса |
| 6 | `6_quote_app.html` | Стандарт — это и есть смета: приложение оценки медрасходов | Обзор · 4 проверочных вопроса · рекомендации |

Стартовая страница `index.html` · ответы для преподавателя `answers.html` (#a1 … #a6) · всего 22 проверочных вопроса

## Папка

```
├── index.html · 1_… ~ 6_….html · answers.html · 404.html
├── assets/                   식구 그림(인슈어테크_01·02 와 같은 파일) · hero.webp(키 비주얼) · s{n}.webp(편 끝 장면 1440×800) · c{n}.webp(지도 카드, 장면 가운데 720×660)
├── code/                     정식 코드: common.py(1부·2부 같은 파일), f1.py ~ f6.py
│   └── easy/                 초보용 코드: e1.py ~ e6.py (def·for·if·lambda·들여쓰기 없음)
├── data/                     insurance.csv · split.csv · surrogate_tree.json
├── prompts/                  AI 튜터 프롬프트 ai_prompt_1.md ~ ai_prompt_6.md
├── README.md · LICENSE.md · .nojekyll
```

## данные

- Первоисточник: https://raw.githubusercontent.com/fintech-data/Revolution/main/data/insurance.csv
- `data/insurance.csv` — **точная копия** указанного файла. md5 `d5364d06246fb4bfa4cc7d1ee89ebd0d` (совпадает с оригиналом). 1 338 строк × 7 столбцов (age, sex, bmi, children, smoker, region, charges).
- Код (`common.load_raw`) читает файл в таком порядке: файл в репозитории → raw-адрес репозитория → адрес первоисточника. Путь можно задать переменной окружения `INS_DATA`.
- Правило очистки (`common.clean`): удаляется одна полностью совпадающая строка (номер строки 581) → 1 337 строк. Целевое значение (charges) не обрезается и не исправляется. 139 строк charges и 9 строк bmi вне IQR оставляются как есть. Пропусков нет.
- **Синтетические данные, аугментацию (искусственные строки, копирование строк, шум в ответах) мы не делаем.**
- Часть 1, разбиение: стратифицированное 80:20 по 10 децилям charges, `random_state=42` → обучение 1 069 / проверка 268 (`data/split.csv`). Часть 2, валидация: `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` по тем же децилям.
- Базовая линия (всем — среднее обучающей выборки, $13 250): в части 1 на проверке MAE $9 151 · R² −0,0001 · MAE для верхних 10% дорогих случаев $28 371.
- Воспроизведение: `cd code && python f1.py` … (можно и из корня репозитория: `python code/f1.py`)

## Важно

Эта серия — учебные объяснения. Это не совет по страхованию, страховым премиям, рассмотрению страховых выплат, инвестициям или медицине. Данные — открытый учебный набор и не отражают действующие тарифы или правила андеррайтинга какой-либо страховой компании. Данные о здоровье (курение, ИМТ) приведены для объяснения и не являются медицинской рекомендацией. При реальном расчёте страховых премий использование таких признаков, как пол, регион или возраст, может быть запрещено или ограничено нормами регулятора.

---

<a id="vi"></a>

**[Tiếng Hàn](#ko)** · English · 中文 · 日本語 · O'zbekcha · Русский (sẽ dịch) · **Tiếng Việt**

---
<a id="ko"></a>
# AI (Trí tuệ nhân tạo) x Kinh doanh #1 Insurtech_03_Mô hình hồi quy

Sách tương tác xây mô hình hồi quy dự đoán chi phí y tế 1 năm (số tiền yêu cầu bồi thường) từ tuổi, giới tính, BMI, số con, hút thuốc và khu vực của 1.337 người có bảo hiểm y tế. Có thể bấm nút để làm theo, và chạy cùng mã trên Google Colab. Gồm sáu tập: cái bẫy của trung bình → xử lý dữ liệu giữ lại phần đuôi → đường cong của năm mô hình → phần dự phòng và chi phí → mô hình thay thế chuyển mô hình tốt nhất thành bảng quy tắc → ứng dụng báo giá. Chuỗi trước: Insurtech_01 mô hình phân loại · 02 phân loại thực hành.

- Bài viết: Ahn Sangsun (Giám đốc điều hành M-Robo)
- Giấy phép: CC BY-NC 4.0 (bài viết, mã, hình). Dữ liệu tuân theo điều kiện của nguồn gốc.
- Địa chỉ công khai: https://adminmrobo.github.io/ai-biz-insurtech-03/ (tên kho `adminmrobo/ai-biz-insurtech-03` chỉ là tạm — muốn đổi thì sửa CFG trong build/kit.py và REPO_URL trong code/common.py, rồi build lại)
- Phần 2 bản thực hành: https://adminmrobo.github.io/ai-biz-insurtech-04/

## Ngôn ngữ

| Ngôn ngữ | Thư mục | Trạng thái |
|---|---|---|
| 한국어 | `/` | Bản gốc |
| English · 中文 · 日本語 · O'zbekcha · Русский | `en/` `zh/` `ja/` `uz/` `ru/` | Dự kiến dịch |

Chọn ở ô ngôn ngữ phía trên bên phải trang. Lựa chọn được ghi nhớ trên trình duyệt (`it3_lang`), hoặc có thể thêm `?lang=xx` vào địa chỉ.

## Danh sách chương

| Chương | Tệp | Tiêu đề | Loại |
|---|---|---|---|
| 1 | `1_charges_question.html` | Chỉ trung bình cho mọi người: Cạm bẫy của trung bình | Giải thích · 4 câu kiểm tra |
| 2 | `2_data_cleaning.html` | Đừng xóa, hãy giữ: trùng lặp · ngoại lệ · log | Thực hành · 3 câu kiểm tra |
| 3 | `3_five_models.html` | Năm mô hình, năm đường cong | Dạng hoạt hình · 4 câu kiểm tra · hướng dẫn |
| 4 | `4_margin_lab.html` | Phòng thí nghiệm dự phòng và chi phí | Dạng phòng thí nghiệm · 3 câu kiểm tra · bài thí nghiệm |
| 5 | `5_surrogate_tree.html` | Cây bắt chước mô hình tốt nhất | Giải thích · 4 câu kiểm tra |
| 6 | `6_quote_app.html` | Bảng tiêu chuẩn chính là báo giá: ứng dụng báo giá chi phí y tế | Dạng tổng kết · 4 câu kiểm tra · hướng dẫn |

Trang đầu `index.html` · đáp án cho giảng viên `answers.html` (#a1 … #a6) · tổng cộng 22 câu kiểm tra.

## Thư mục

```
├── index.html · 1_… ~ 6_….html · answers.html · 404.html
├── assets/                   식구 그림(인슈어테크_01·02 와 같은 파일) · hero.webp(키 비주얼) · s{n}.webp(편 끝 장면 1440×800) · c{n}.webp(지도 카드, 장면 가운데 720×660)
├── code/                     정식 코드: common.py(1부·2부 같은 파일), f1.py ~ f6.py
│   └── easy/                 초보용 코드: e1.py ~ e6.py (def·for·if·lambda·들여쓰기 없음)
├── data/                     insurance.csv · split.csv · surrogate_tree.json
├── prompts/                  AI 튜터 프롬프트 ai_prompt_1.md ~ ai_prompt_6.md
├── README.md · LICENSE.md · .nojekyll
```

## Dữ liệu

- Nguồn gốc: https://raw.githubusercontent.com/fintech-data/Revolution/main/data/insurance.csv
- `data/insurance.csv` là bản **sao y nguyên** của tệp trên. md5 `d5364d06246fb4bfa4cc7d1ee89ebd0d` (giống bản gốc). 1.338 dòng × 7 cột (age, sex, bmi, children, smoker, region, charges).
- Mã (`common.load_raw`) đọc theo thứ tự: tệp trong kho → địa chỉ raw của kho → địa chỉ nguồn gốc. Cũng có thể truyền đường dẫn qua biến môi trường `INS_DATA`.
- Quy tắc làm sạch (`common.clean`): chỉ bỏ 1 dòng trùng hoàn toàn (số dòng 581) → còn 1.337 dòng. Số tiền cần dự đoán (charges) không bị cắt hay sửa. 139 dòng charges và 9 dòng bmi nằm ngoài IQR được giữ nguyên. Không có giá trị thiếu.
- **Không tạo dữ liệu giả · không tăng cường dữ liệu (dòng tổng hợp · nhân đôi dòng · thêm nhiễu vào đáp án).**
- Phần 1, chia: chia tầng theo thập phân vị charges 80:20, `random_state=42` → học 1,069 / kiểm tra 268 (`data/split.csv`). Phần 2, kiểm định: `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` chia tầng theo cùng thập phân vị.
- Đường cơ sở (mức trung bình học $13,250 cho tất cả mọi người): Phần 1, MAE kiểm tra $9,151 · R² −0.0001 · MAE top 10% chi phí cao $28,371.
- Tái lập: `cd code && python f1.py` … (cũng có thể chạy `python code/f1.py` từ thư mục gốc của kho).

## Lưu ý

Chuỗi bài này là phần giải thích phục vụ học tập. Không phải tư vấn mua bảo hiểm, phí bảo hiểm, thẩm định bồi thường, đầu tư hay y tế. Dữ liệu là bản gốc của bộ dữ liệu học tập công khai, không phản ánh biểu phí hay tiêu chuẩn thẩm định hiện hành của bất kỳ công ty bảo hiểm thực tế nào. Thông tin sức khỏe (hút thuốc · BMI) chỉ dùng để minh họa, không phải tư vấn y tế. Trong định phí bảo hiểm thực tế, việc sử dụng các đặc điểm như giới tính, khu vực, tuổi có thể bị cấm hoặc hạn chế theo quy định giám sát.

---

<a id="uz"></a>

**[한국어](#ko) · [English](#en) · [中文](#zh) · [日本語](#ja) · [Oʻzbekcha](#uz) · [Русский](#ru) · [Tiếng Việt](#vi)**

---

<a id="ko"></a>

**[Koreyscha](#ko)** · English · 中文 · 日本語 · O'zbekcha · Русский (tarjima kutilmoqda)

---
<a id="ko"></a>
# AI(sun‘iy intellekt) x biznes #1 Insurtech_03_regressiya modeli

1 337 nafar sog‘liqni sug‘urtalash mijozining yoshi, jinsi, BMI, bolalar soni, chekish holati va hududi bo‘yicha 1 yillik tibbiy xarajatni (da’vo summasi) bashorat qiluvchi regressiya modelini yaratish bo‘yicha interaktiv qo‘llanma. Tugmalar bilan kuzatib boring; bir xil kodni Google Colab’da to‘g‘ridan-to‘g‘ri ishga tushiring. O‘rtacha qiymat tuzog‘i → quyruqni saqlaydigan ma’lumotlarni tozalash → beshta modelning egri chiziqlari → zaxira va xarajat → eng yaxshi modelni qoidalar jadvaliga ko‘chiruvchi surrogat model → narx hisoblash ilovasi — jami olti qism. Oldingi seriya: insurtech_01 tasniflash modeli · 02 tasniflash modeli_amaliyot.

- Matn: Ahn Sangsun (M-Robo kompaniyasi rahbari)
- Litsenziya: CC BY-NC 4.0 (matn · kod · rasm). Maʼlumot asl manba shartlariga bo‘ysunadi.
- Ommaviy manzil: https://adminmrobo.github.io/ai-biz-insurtech-03/ (`adminmrobo/ai-biz-insurtech-03` ombor nomi vaqtinchalik — oʻzgartirish uchun build/kit.py dagi CFG va code/common.py dagi REPO_URL ni tahrirlab, qayta yigʻing)
- 2-qism amaliy: https://adminmrobo.github.io/ai-biz-insurtech-04/

## Til

| Til | Papka | Holat |
|---|---|---|
| 한국어 | `/` | Asl |
| English · 中文 · 日本語 · O'zbekcha · Русский | `en/` `zh/` `ja/` `uz/` `ru/` | Tarjima rejalashtirilgan |

Sahifaning oʻng yuqori burchagidagi til oynasidan tanlanadi. Tanlov brauzerda saqlanadi (`it3_lang`), manzilga `?lang=xx` qoʻshsa ham boʻladi.

## Qismlar roʻyxati

| Qism | Fayllar | Sarlavha | Turi |
|---|---|---|---|
| 1 | `1_charges_question.html` | Hammaga faqat oʻrtacha qiymat: oʻrtacha qiymat tuzogi | Izohli tur · tekshiruv savollari 4 ta |
| 2 | `2_data_cleaning.html` | Oʻchirmay saqlang: takrorlar · chetga chiqqanlar · log | Usul turi · tekshiruv savollari 3 ta |
| 3 | `3_five_models.html` | Besh model, besh egri | Animatsiyali tur · tekshiruv savollari 4 ta · qoʻllanma |
| 4 | `4_margin_lab.html` | Zaxira va xarajat laboratoriyasi | Laboratoriya turi · tekshiruv savollari 3 ta · amaliy topshiriq |
| 5 | `5_surrogate_tree.html` | Eng yaxshi modelga taqlid qiluvchi daraxt | Izohli tur · tekshiruv savollari 4 ta |
| 6 | `6_quote_app.html` | Qogʻoz qoida narxlash: tibbiy xarajat narxlash ilovasi | Xulosa turi · tekshiruv savollari 4 ta · qoʻllanma |

Boshlangʻich sahifa `index.html` · oʻqituvchi uchun javoblar `answers.html` (#a1 … #a6) · tekshiruv savollari jami 22 ta

## Papka

```
├── index.html · 1_… ~ 6_….html · answers.html · 404.html
├── assets/                   식구 그림(인슈어테크_01·02 와 같은 파일) · hero.webp(키 비주얼) · s{n}.webp(편 끝 장면 1440×800) · c{n}.webp(지도 카드, 장면 가운데 720×660)
├── code/                     정식 코드: common.py(1부·2부 같은 파일), f1.py ~ f6.py
│   └── easy/                 초보용 코드: e1.py ~ e6.py (def·for·if·lambda·들여쓰기 없음)
├── data/                     insurance.csv · split.csv · surrogate_tree.json
├── prompts/                  AI 튜터 프롬프트 ai_prompt_1.md ~ ai_prompt_6.md
├── README.md · LICENSE.md · .nojekyll
```

## Maʼlumot

- Asl manba: https://raw.githubusercontent.com/fintech-data/Revolution/main/data/insurance.csv
- `data/insurance.csv` yuqoridagi faylning **aynan nusxasi**. md5 `d5364d06246fb4bfa4cc7d1ee89ebd0d` (asl nusxa bilan bir xil). 1 338 qator × 7 ustun (age, sex, bmi, children, smoker, region, charges).
- Kod (`common.load_raw`) avval ombordagi fayl, keyin ombor raw manzili, soʻngra asl manba manzilidan oʻqiydi. Yoʻlni `INS_DATA` muhit oʻzgaruvchisi orqali ham berish mumkin.
- Tozalash qoidasi (`common.clean`): faqat bitta to‘liq bir xil qator (qator raqami 581) olib tashlanadi → 1 337 qator. Maqsadli summa (charges) kesilmaydi va o‘zgartirilmaydi. IQR tashqarisidagi charges 139 qator va bmi 9 qator o‘z holicha qoldiriladi. Bo‘sh qiymatlar yo‘q.
- **Sun’iy maʼlumot yaratilmaydi · maʼlumot kengaytirilmaydi (sintetik qatorlar, qatorlarni takrorlash, javobga shovqin qoʻshish yoʻq).**
- 1-qism ajratish: charges boʻyicha 10 ta kvantil boʻyicha qatlamlangan 80:20, `random_state=42` → oʻquv 1 069 / sinov 268 (`data/split.csv`). 2-qism tekshiruv: xuddi shu 10 kvantil boʻyicha qatlamlangan `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`.
- Asosiy taqqoslash (hammaga oʻquv oʻrtachasi $13 250): 1-qism sinov MAE $9 151 · R² −0,0001 · yuqori 10% xarajat MAE $28 371.
- Qayta ishlab chiqarish: `cd code && python f1.py` … (ombor ildizidan `python code/f1.py` ham ishlaydi)

## Ogohlantirish

Bu seriya taʼlim uchun tushuntirishdir. Sugʻurtaga yozilish, sugʻurta toʻlovi, toʻlov hisoblash, sarmoya yoki tibbiyot boʻyicha maslahat emas. Maʼlumot ochiq oʻquv maʼlumotining asl nusxasi boʻlib, sugʻurta kompaniyasining hozirgi toʻlov yoki koʻrib chiqish mezonlarini bildirmaydi. Sogʻliq maʼlumoti (chekish, BMI) faqat tushuntirish uchun, tibbiy maslahat emas. Haqiqiy sugʻurta toʻlovini hisoblashda jins, hudud, yosh kabi xususiyatlardan foydalanish nazorat qoidalariga koʻra taqiqlangan yoki cheklangan boʻlishi mumkin.

---

<a id="en"></a>

**[Korean](#ko)** · **English** · 中文 · 日本語 · O'zbekcha · Русский (translation planned)

---
<a id="ko"></a>
# AI (artificial intelligence) x Business #1 InsurTech_03_Regression model

This is an interactive course that builds a regression model predicting one-year medical costs (claim amounts) from the age, sex, BMI, number of children, smoking status, and region of 1,337 health insurance subscribers. Just press the buttons to follow along, and the same code can be run as is in Google Colab. It has six parts: the averages trap → data cleaning that protects the tail → curves of five models → safety margin and cost → a surrogate model that moves the best model into a rule table → an estimate app. Previous series: Insurtech_01 classification model · 02 classification model in practice.

- Article: Ahn Sangsun (CEO, M-Robo Inc.)
- License: CC BY-NC 4.0 (text, code, figures). Data follows the terms of its original source.
- Public address: https://adminmrobo.github.io/ai-biz-insurtech-03/ (the repo name `adminmrobo/ai-biz-insurtech-03` is a placeholder — to change it, edit CFG in build/kit.py and REPO_URL in code/common.py, then rebuild)
- Part 2, hands-on: https://adminmrobo.github.io/ai-biz-insurtech-04/

## Language

| Language | Folder | Status |
|---|---|---|
| 한국어 | `/` | Source |
| English · 中文 · 日本語 · O'zbekcha · Русский | `en/` `zh/` `ja/` `uz/` `ru/` | Translation pending |

Choose from the language box at the top right of the page. Your choice is remembered in the browser (`it3_lang`), and you can also add `?lang=xx` to the address.

## Chapter list

| Chapter | Files | Title | Type |
|---|---|---|---|
| 1 | `1_charges_question.html` | Average for everyone: the mean trap | Explainer · 4 check questions |
| 2 | `2_data_cleaning.html` | Keep, don't cut: duplicates · outliers · log | How-to · 3 check questions |
| 3 | `3_five_models.html` | Five models, five curves | Animation · 4 check questions · guidelines |
| 4 | `4_margin_lab.html` | Margin and cost lab | Lab · 3 check questions · lab tasks |
| 5 | `5_surrogate_tree.html` | A tree that imitates the best model | Explainer · 4 check questions |
| 6 | `6_quote_app.html` | The standard is the quote: a medical cost estimator app | Summary · 4 check questions · guidelines |

Start page `index.html` · answer key for educators `answers.html` (#a1 … #a6) · 22 check questions in total

## Folder

```
├── index.html · 1_… ~ 6_….html · answers.html · 404.html
├── assets/                   식구 그림(인슈어테크_01·02 와 같은 파일) · hero.webp(키 비주얼) · s{n}.webp(편 끝 장면 1440×800) · c{n}.webp(지도 카드, 장면 가운데 720×660)
├── code/                     정식 코드: common.py(1부·2부 같은 파일), f1.py ~ f6.py
│   └── easy/                 초보용 코드: e1.py ~ e6.py (def·for·if·lambda·들여쓰기 없음)
├── data/                     insurance.csv · split.csv · surrogate_tree.json
├── prompts/                  AI 튜터 프롬프트 ai_prompt_1.md ~ ai_prompt_6.md
├── README.md · LICENSE.md · .nojekyll
```

## Data

- Original source: https://raw.githubusercontent.com/fintech-data/Revolution/main/data/insurance.csv
- `data/insurance.csv` is an **exact copy** of the file above. md5 `d5364d06246fb4bfa4cc7d1ee89ebd0d` (same as the original). 1,338 rows × 7 columns (age, sex, bmi, children, smoker, region, charges).
- The code (`common.load_raw`) reads from the file in the repo first, then from the repo's raw URL, then from the original source URL. You can also set the path with the environment variable `INS_DATA`.
- Cleaning rule (`common.clean`): only remove one completely identical row (row number 581) → 1,337 rows. The target amount (charges) is neither trimmed nor altered. The 139 charges rows and 9 bmi rows outside the IQR are kept as is. No missing values.
- **We do not generate synthetic data or augment the data (no synthetic rows, no row duplication, no added noise to the answers).**
- Part 1 split: stratified 80:20 by 10 charges deciles, `random_state=42` → training 1,069 / test 268 (`data/split.csv`). Part 2 validation: `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` stratified on the same deciles.
- Baseline (predict the training mean $13,250 for everyone): Part 1 test MAE $9,151 · R² −0.0001 · MAE for the top 10% of costs $28,371.
- To reproduce: `cd code && python f1.py` … (you can also run `python code/f1.py` from the repo root)

## Note

This series is educational. It is not advice about buying insurance, insurance premiums, insurance claim decisions, investing, or medical matters. The data is the original public learning dataset and does not represent any insurer's current premium-setting or underwriting rules. Health information (smoking, BMI) is for illustration only and is not medical advice. In real premium pricing, using characteristics such as sex, region, or age may be prohibited or restricted under regulatory rules.

---

<a id="zh"></a>

**[Koreyscha](#ko)** · English · 中文 · 日本語 · O'zbekcha · Русский (tarjima kutilmoqda)

---
<a id="ko"></a>
# AI（人工智能）x 商业 #1 保险科技_03_回归模型

这是一本交互式教材，用1,337名参保人的年龄、性别、BMI、子女数、是否吸烟和地区来预测一年医疗费用（理赔金额）的回归模型。只需点按钮即可跟着做，同样的代码也可以直接在Google Colab中运行。共六篇：平均值的陷阱 → 保留尾部的数据清洗 → 五个模型的曲线 → 余量与成本 → 把最优模型转为规则表的代理模型 → 报价应用。前一系列：InsurTech_01 分类模型 · 02 分类模型_实战。

- 文章：文章 · 安相善（(株)M-Robo 代表）
- 许可：CC BY-NC 4.0（文章、代码、图画）。数据遵循原出处的条件。
- 公开地址：https://adminmrobo.github.io/ai-biz-insurtech-03/（仓库名 `adminmrobo/ai-biz-insurtech-03` 为暂定 — 如需更改，请修改 build/kit.py 中的 CFG 和 code/common.py 中的 REPO_URL，然后重新构建）
- 第2部实战篇：https://adminmrobo.github.io/ai-biz-insurtech-04/

## 语言

| 语言 | 文件夹 | 状态 |
|---|---|---|
| 한국어 | `/` | 原文 |
| English · 中文 · 日本語 · O'zbekcha · Русский | `en/` `zh/` `ja/` `uz/` `ru/` | 待翻译 |

在页面右上角的语言框中选择。选择会记录在浏览器中（`it3_lang`），也可以在地址后加上 `?lang=xx`。

## 章节列表

| 章 | 文件 | 标题 | 类型 |
|---|---|---|---|
| 1 | `1_charges_question.html` | 对所有人都只给平均值：平均值的陷阱 | 讲解型 · 确认题 4 道 |
| 2 | `2_data_cleaning.html` | 不删除，要守住：重复 · 异常值 · 对数 | 方法型 · 确认题 3 道 |
| 3 | `3_five_models.html` | 五个模型，五条曲线 | 动画型 · 确认题 4 道 · 指南 |
| 4 | `4_margin_lab.html` | 余量与成本实验室 | 实验室型 · 确认题 3 道 · 实验任务 |
| 5 | `5_surrogate_tree.html` | 模仿最优模型的树 | 讲解型 · 确认题 4 道 |
| 6 | `6_quote_app.html` | 标准即报价：医疗费报价应用 | 整理型 · 确认题 4 道 · 指南 |

首页 `index.html` · 教师用答案 `answers.html`（#a1 … #a6）· 确认题共 22 道

## 文件夹

```
├── index.html · 1_… ~ 6_….html · answers.html · 404.html
├── assets/                   식구 그림(인슈어테크_01·02 와 같은 파일) · hero.webp(키 비주얼) · s{n}.webp(편 끝 장면 1440×800) · c{n}.webp(지도 카드, 장면 가운데 720×660)
├── code/                     정식 코드: common.py(1부·2부 같은 파일), f1.py ~ f6.py
│   └── easy/                 초보용 코드: e1.py ~ e6.py (def·for·if·lambda·들여쓰기 없음)
├── data/                     insurance.csv · split.csv · surrogate_tree.json
├── prompts/                  AI 튜터 프롬프트 ai_prompt_1.md ~ ai_prompt_6.md
├── README.md · LICENSE.md · .nojekyll
```

## 数据

- 原始来源：https://raw.githubusercontent.com/fintech-data/Revolution/main/data/insurance.csv
- `data/insurance.csv` 是上述文件的**原样复制**。md5 `d5364d06246fb4bfa4cc7d1ee89ebd0d`（与原文件相同）。1,338行 × 7列（age, sex, bmi, children, smoker, region, charges）。
- 代码（`common.load_raw`）按仓库内文件 → 仓库 raw 地址 → 原始来源地址的顺序读取。也可以通过环境变量 `INS_DATA` 指定路径。
- 清洗规则（`common.clean`）：只删除完全相同的一行（行号581）→ 1,337行。要预测的金额（charges）不做截断或修改。IQR之外的charges 139行、bmi 9行保持原样。无缺失值。
- **不做虚拟数据生成，也不做数据增强（合成行、行复制、给答案加噪声）。**
- 第1部划分：按 charges 十分位分层 80:20，`random_state=42` → 训练 1,069 / 测试 268（`data/split.csv`）。第2部验证：同样按十分位分层的 `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`。
- 基线（对所有人都预测训练均值 $13,250）：第1部测试 MAE $9,151 · R² −0.0001 · 高额前10% MAE $28,371。
- 复现：`cd code && python f1.py` …（在仓库根目录运行 `python code/f1.py` 也可以）

## 注意

本系列为教学说明，不构成投保、保费、理赔审核、投资或医疗方面的建议。数据为公开学习数据的原件，不代表任何真实保险公司当前的保费计算或审核标准。健康信息（吸烟、BMI）仅用于说明，不是医疗建议。在实际保费计算中，使用性别、地区、年龄等特征可能被监管规定禁止或限制。

---

<a id="ja"></a>

**[Koreyscha](#ko)** · English · 中文 · 日本語 · O'zbekcha · Русский (tarjima kutilmoqda)

---
<a id="ko"></a>
# AI(人工知能) x ビジネス #1 インシュアテック_03_回帰モデル

健康保険加入者1,337人の年齢・性別・BMI・子ども数・喫煙の有無・地域から1年の医療費(請求額)を当てる回帰モデルを作るインタラクティブ教材です。ボタンを押すだけでついて来られ、同じコードをGoogle Colabでそのまま実行できます。平均の落とし穴 → テールを守るデータ整理 → モデル5つの曲線 → 余裕分と費用 → 最良のモデルを規則表へ移す代理モデル → 見積もりアプリまでの6編です。前のシリーズ：インシュアテック_01 分類モデル · 02 分類モデル_実践。

- 文：文 · アン・サンソン ((株)M-Robo 代表)
- ライセンス：CC BY-NC 4.0(文・コード・図)。データは元の出典の条件に従います。
- 公開URL: https://adminmrobo.github.io/ai-biz-insurtech-03/ (リポジトリ名 `adminmrobo/ai-biz-insurtech-03` は仮称です。変更する場合は build/kit.py の CFG と code/common.py の REPO_URL を直してから、ビルドし直してください)
- 第2部 実戦編: https://adminmrobo.github.io/ai-biz-insurtech-04/

## 言語

| 言語 | フォルダ | 状態 |
|---|---|---|
| 한국어 | `/` | 原文 |
| English · 中文 · 日本語 · O'zbekcha · Русский | `en/` `zh/` `ja/` `uz/` `ru/` | 翻訳予定 |

ページ右上の言語ボックスで選びます。選択はブラウザに記憶され(`it3_lang`)、アドレスに `?lang=xx` を付けても切り替えられます。

## 編の一覧

| 編 | ファイル | タイトル | 種類 |
|---|---|---|---|
| 1 | `1_charges_question.html` | みんなに平均だけ: 平均の罠 | 解説型 · 確認問題 4 |
| 2 | `2_data_cleaning.html` | 捨てずに守る: 重複 · 外れ値 · 対数 | 方法型 · 確認問題 3 |
| 3 | `3_five_models.html` | モデル五つ、曲線五本 | アニメーション型 · 確認問題 4 · ガイドライン |
| 4 | `4_margin_lab.html` | 余裕分と費用ラボ | 実験室型 · 確認問題 3 · 実験課題 |
| 5 | `5_surrogate_tree.html` | 最強モデルをまねる木 | 解説型 · 確認問題 4 |
| 6 | `6_quote_app.html` | 基準書がそのまま見積もり: 医療費見積もりアプリ | 整理型 · 確認問題 4 · ガイドライン |

トップ画面 `index.html` · 教員用の解答 `answers.html` (#a1 … #a6) · 確認問題は全部で22問

## フォルダ

```
├── index.html · 1_… ~ 6_….html · answers.html · 404.html
├── assets/                   식구 그림(인슈어테크_01·02 와 같은 파일) · hero.webp(키 비주얼) · s{n}.webp(편 끝 장면 1440×800) · c{n}.webp(지도 카드, 장면 가운데 720×660)
├── code/                     정식 코드: common.py(1부·2부 같은 파일), f1.py ~ f6.py
│   └── easy/                 초보용 코드: e1.py ~ e6.py (def·for·if·lambda·들여쓰기 없음)
├── data/                     insurance.csv · split.csv · surrogate_tree.json
├── prompts/                  AI 튜터 프롬프트 ai_prompt_1.md ~ ai_prompt_6.md
├── README.md · LICENSE.md · .nojekyll
```

## データ

- 原典: https://raw.githubusercontent.com/fintech-data/Revolution/main/data/insurance.csv
- `data/insurance.csv` は上記ファイルを**そのままコピー**したものです。md5 `d5364d06246fb4bfa4cc7d1ee89ebd0d` (原典と同じ)。1,338行 × 7列(age, sex, bmi, children, smoker, region, charges)。
- コード(`common.load_raw`)は、リポジトリ内のファイル → リポジトリの raw アドレス → 原典アドレス の順に読みます。環境変数 `INS_DATA` でパスを指定することもできます。
- 整理規則(`common.clean`): 完全に同じ行1件(行番号581)だけを除く → 1,337行。予測する金額(charges)は切ったり直したりしない。IQR の外側にある charges 139行・bmi 9行はそのまま残す。欠損なし。
- **仮想データの生成・データ拡張(合成行・行の複製・正解へのノイズ付加)は行いません。**
- 第1部の分割: charges の10分位で層化した 80:20、`random_state=42` → 学習 1,069 / 検証 268 (`data/split.csv`)。第2部の検証: 同じ10分位で層化した `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`。
- 基準線(全員に学習平均 $13,250): 第1部の検証 MAE $9,151 · R² −0.0001 · 高額上位10% MAE $28,371。
- 再現: `cd code && python f1.py` … (リポジトリのルートで `python code/f1.py` でも可)

## 注意

このシリーズは教育用の説明です。保険への加入・保険料・保険金の審査・投資・医療について助言するものではありません。データは公開されている学習用データの原典で、実際の保険会社の現在の保険料算定や審査基準を示すものではありません。健康情報(喫煙・BMI)は説明用であり、医療上の助言ではありません。実際の保険料算定で性別・地域・年齢などの特性を使うことは、監督規定により禁止または制限されている場合があります。

---

<a id="uz"></a>

**[Koreyscha](#ko)** · English · 中文 · 日本語 · O'zbekcha · Русский (tarjima kutilmoqda)

---
<a id="ko"></a>
# AI(sun‘iy intellekt) x biznes #1 Insurtech_03_regressiya modeli

1 337 nafar sog‘liqni sug‘urtalash mijozining yoshi, jinsi, BMI, bolalar soni, chekish holati va hududi bo‘yicha 1 yillik tibbiy xarajatni (da’vo summasi) bashorat qiluvchi regressiya modelini yaratish bo‘yicha interaktiv qo‘llanma. Tugmalar bilan kuzatib boring; bir xil kodni Google Colab’da to‘g‘ridan-to‘g‘ri ishga tushiring. O‘rtacha qiymat tuzog‘i → quyruqni saqlaydigan ma’lumotlarni tozalash → beshta modelning egri chiziqlari → zaxira va xarajat → eng yaxshi modelni qoidalar jadvaliga ko‘chiruvchi surrogat model → narx hisoblash ilovasi — jami olti qism. Oldingi seriya: insurtech_01 tasniflash modeli · 02 tasniflash modeli_amaliyot.

- Matn: Ahn Sangsun (M-Robo kompaniyasi rahbari)
- Litsenziya: CC BY-NC 4.0 (matn · kod · rasm). Maʼlumot asl manba shartlariga bo‘ysunadi.
- Ommaviy manzil: https://adminmrobo.github.io/ai-biz-insurtech-03/ (`adminmrobo/ai-biz-insurtech-03` ombor nomi vaqtinchalik — oʻzgartirish uchun build/kit.py dagi CFG va code/common.py dagi REPO_URL ni tahrirlab, qayta yigʻing)
- 2-qism amaliy: https://adminmrobo.github.io/ai-biz-insurtech-04/

## Til

| Til | Papka | Holat |
|---|---|---|
| 한국어 | `/` | Asl |
| English · 中文 · 日本語 · O'zbekcha · Русский | `en/` `zh/` `ja/` `uz/` `ru/` | Tarjima rejalashtirilgan |

Sahifaning oʻng yuqori burchagidagi til oynasidan tanlanadi. Tanlov brauzerda saqlanadi (`it3_lang`), manzilga `?lang=xx` qoʻshsa ham boʻladi.

## Qismlar roʻyxati

| Qism | Fayllar | Sarlavha | Turi |
|---|---|---|---|
| 1 | `1_charges_question.html` | Hammaga faqat oʻrtacha qiymat: oʻrtacha qiymat tuzogi | Izohli tur · tekshiruv savollari 4 ta |
| 2 | `2_data_cleaning.html` | Oʻchirmay saqlang: takrorlar · chetga chiqqanlar · log | Usul turi · tekshiruv savollari 3 ta |
| 3 | `3_five_models.html` | Besh model, besh egri | Animatsiyali tur · tekshiruv savollari 4 ta · qoʻllanma |
| 4 | `4_margin_lab.html` | Zaxira va xarajat laboratoriyasi | Laboratoriya turi · tekshiruv savollari 3 ta · amaliy topshiriq |
| 5 | `5_surrogate_tree.html` | Eng yaxshi modelga taqlid qiluvchi daraxt | Izohli tur · tekshiruv savollari 4 ta |
| 6 | `6_quote_app.html` | Qogʻoz qoida narxlash: tibbiy xarajat narxlash ilovasi | Xulosa turi · tekshiruv savollari 4 ta · qoʻllanma |

Boshlangʻich sahifa `index.html` · oʻqituvchi uchun javoblar `answers.html` (#a1 … #a6) · tekshiruv savollari jami 22 ta

## Papka

```
├── index.html · 1_… ~ 6_….html · answers.html · 404.html
├── assets/                   식구 그림(인슈어테크_01·02 와 같은 파일) · hero.webp(키 비주얼) · s{n}.webp(편 끝 장면 1440×800) · c{n}.webp(지도 카드, 장면 가운데 720×660)
├── code/                     정식 코드: common.py(1부·2부 같은 파일), f1.py ~ f6.py
│   └── easy/                 초보용 코드: e1.py ~ e6.py (def·for·if·lambda·들여쓰기 없음)
├── data/                     insurance.csv · split.csv · surrogate_tree.json
├── prompts/                  AI 튜터 프롬프트 ai_prompt_1.md ~ ai_prompt_6.md
├── README.md · LICENSE.md · .nojekyll
```

## Maʼlumot

- Asl manba: https://raw.githubusercontent.com/fintech-data/Revolution/main/data/insurance.csv
- `data/insurance.csv` yuqoridagi faylning **aynan nusxasi**. md5 `d5364d06246fb4bfa4cc7d1ee89ebd0d` (asl nusxa bilan bir xil). 1 338 qator × 7 ustun (age, sex, bmi, children, smoker, region, charges).
- Kod (`common.load_raw`) avval ombordagi fayl, keyin ombor raw manzili, soʻngra asl manba manzilidan oʻqiydi. Yoʻlni `INS_DATA` muhit oʻzgaruvchisi orqali ham berish mumkin.
- Tozalash qoidasi (`common.clean`): faqat bitta to‘liq bir xil qator (qator raqami 581) olib tashlanadi → 1 337 qator. Maqsadli summa (charges) kesilmaydi va o‘zgartirilmaydi. IQR tashqarisidagi charges 139 qator va bmi 9 qator o‘z holicha qoldiriladi. Bo‘sh qiymatlar yo‘q.
- **Sun’iy maʼlumot yaratilmaydi · maʼlumot kengaytirilmaydi (sintetik qatorlar, qatorlarni takrorlash, javobga shovqin qoʻshish yoʻq).**
- 1-qism ajratish: charges boʻyicha 10 ta kvantil boʻyicha qatlamlangan 80:20, `random_state=42` → oʻquv 1 069 / sinov 268 (`data/split.csv`). 2-qism tekshiruv: xuddi shu 10 kvantil boʻyicha qatlamlangan `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`.
- Asosiy taqqoslash (hammaga oʻquv oʻrtachasi $13 250): 1-qism sinov MAE $9 151 · R² −0,0001 · yuqori 10% xarajat MAE $28 371.
- Qayta ishlab chiqarish: `cd code && python f1.py` … (ombor ildizidan `python code/f1.py` ham ishlaydi)

## Ogohlantirish

Bu seriya taʼlim uchun tushuntirishdir. Sugʻurtaga yozilish, sugʻurta toʻlovi, toʻlov hisoblash, sarmoya yoki tibbiyot boʻyicha maslahat emas. Maʼlumot ochiq oʻquv maʼlumotining asl nusxasi boʻlib, sugʻurta kompaniyasining hozirgi toʻlov yoki koʻrib chiqish mezonlarini bildirmaydi. Sogʻliq maʼlumoti (chekish, BMI) faqat tushuntirish uchun, tibbiy maslahat emas. Haqiqiy sugʻurta toʻlovini hisoblashda jins, hudud, yosh kabi xususiyatlardan foydalanish nazorat qoidalariga koʻra taqiqlangan yoki cheklangan boʻlishi mumkin.

---

<a id="ru"></a>

**[Koreyscha](#ko)** · English · 中文 · 日本語 · O'zbekcha · Русский (tarjima kutilmoqda)

---
<a id="ko"></a>
# AI (искусственный интеллект) x Бизнес #1 Страхование_03_регрессия

Интерактивный учебник по созданию регрессионной модели, которая предсказывает годовые медицинские расходы (сумму выставленных счетов) по возрасту, полу, ИМТ, числу детей, статусу курения и региону 1,337 держателей health-страховки. Достаточно нажимать кнопки, а тот же код можно запустить в Google Colab без изменений. Шесть выпусков: ловушка среднего → очистка данных, сохраняющая хвост → кривые пяти моделей → запас и затраты → суррогатная модель, переносящая лучшую модель в таблицу правил → приложение для оценки. Предыдущие серии: Инсуртех_01 Классификационная модель · 02 Классификационная модель_практика.

- Текст: Ан Сансун (генеральный директор M-Robo)
- Лицензия: CC BY-NC 4.0 (текст, код, рисунки). Данные соответствуют условиям исходного источника.
- Публичный адрес: https://adminmrobo.github.io/ai-biz-insurtech-03/ (имя репозитория `adminmrobo/ai-biz-insurtech-03` — рабочее; чтобы поменять, исправьте CFG в build/kit.py и REPO_URL в code/common.py и пересоберите)
- Часть 2, практическая: https://adminmrobo.github.io/ai-biz-insurtech-04/

## Язык

| Язык | Папка | Статус |
|---|---|---|
| 한국어 | `/` | Оригинал |
| English · 中文 · 日本語 · O'zbekcha · Русский | `en/` `zh/` `ja/` `uz/` `ru/` | Перевод запланирован |

Язык выбирается в поле в правом верхнем углу страницы. Выбор запоминается в браузере (`it3_lang`), а также можно добавить к адресу `?lang=xx`.

## Список выпусков

| Выпуск | Файлы | Название | Тип |
|---|---|---|---|
| 1 | `1_charges_question.html` | Среднее для всех: ловушка среднего | Объяснение · 4 проверочных вопроса |
| 2 | `2_data_cleaning.html` | Не удалять, а сохранить: дубликаты · выбросы · логарифм | Метод · 3 проверочных вопроса |
| 3 | `3_five_models.html` | Пять моделей, пять кривых | Анимация · 4 проверочных вопроса · рекомендации |
| 4 | `4_margin_lab.html` | Лаборатория запаса и стоимости | Лабораторная · 3 проверочных вопроса · задание |
| 5 | `5_surrogate_tree.html` | Дерево, которое подражает лучшей модели | Объяснение · 4 проверочных вопроса |
| 6 | `6_quote_app.html` | Стандарт — это и есть смета: приложение оценки медрасходов | Обзор · 4 проверочных вопроса · рекомендации |

Стартовая страница `index.html` · ответы для преподавателя `answers.html` (#a1 … #a6) · всего 22 проверочных вопроса

## Папка

```
├── index.html · 1_… ~ 6_….html · answers.html · 404.html
├── assets/                   식구 그림(인슈어테크_01·02 와 같은 파일) · hero.webp(키 비주얼) · s{n}.webp(편 끝 장면 1440×800) · c{n}.webp(지도 카드, 장면 가운데 720×660)
├── code/                     정식 코드: common.py(1부·2부 같은 파일), f1.py ~ f6.py
│   └── easy/                 초보용 코드: e1.py ~ e6.py (def·for·if·lambda·들여쓰기 없음)
├── data/                     insurance.csv · split.csv · surrogate_tree.json
├── prompts/                  AI 튜터 프롬프트 ai_prompt_1.md ~ ai_prompt_6.md
├── README.md · LICENSE.md · .nojekyll
```

## данные

- Первоисточник: https://raw.githubusercontent.com/fintech-data/Revolution/main/data/insurance.csv
- `data/insurance.csv` — **точная копия** указанного файла. md5 `d5364d06246fb4bfa4cc7d1ee89ebd0d` (совпадает с оригиналом). 1 338 строк × 7 столбцов (age, sex, bmi, children, smoker, region, charges).
- Код (`common.load_raw`) читает файл в таком порядке: файл в репозитории → raw-адрес репозитория → адрес первоисточника. Путь можно задать переменной окружения `INS_DATA`.
- Правило очистки (`common.clean`): удаляется одна полностью совпадающая строка (номер строки 581) → 1 337 строк. Целевое значение (charges) не обрезается и не исправляется. 139 строк charges и 9 строк bmi вне IQR оставляются как есть. Пропусков нет.
- **Синтетические данные, аугментацию (искусственные строки, копирование строк, шум в ответах) мы не делаем.**
- Часть 1, разбиение: стратифицированное 80:20 по 10 децилям charges, `random_state=42` → обучение 1 069 / проверка 268 (`data/split.csv`). Часть 2, валидация: `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` по тем же децилям.
- Базовая линия (всем — среднее обучающей выборки, $13 250): в части 1 на проверке MAE $9 151 · R² −0,0001 · MAE для верхних 10% дорогих случаев $28 371.
- Воспроизведение: `cd code && python f1.py` … (можно и из корня репозитория: `python code/f1.py`)

## Важно

Эта серия — учебные объяснения. Это не совет по страхованию, страховым премиям, рассмотрению страховых выплат, инвестициям или медицине. Данные — открытый учебный набор и не отражают действующие тарифы или правила андеррайтинга какой-либо страховой компании. Данные о здоровье (курение, ИМТ) приведены для объяснения и не являются медицинской рекомендацией. При реальном расчёте страховых премий использование таких признаков, как пол, регион или возраст, может быть запрещено или ограничено нормами регулятора.

---

<a id="vi"></a>

**[Tiếng Hàn](#ko)** · English · 中文 · 日本語 · O'zbekcha · Русский (sẽ dịch) · **Tiếng Việt**

---
<a id="ko"></a>
# AI (Trí tuệ nhân tạo) x Kinh doanh #1 Insurtech_03_Mô hình hồi quy

Sách tương tác xây mô hình hồi quy dự đoán chi phí y tế 1 năm (số tiền yêu cầu bồi thường) từ tuổi, giới tính, BMI, số con, hút thuốc và khu vực của 1.337 người có bảo hiểm y tế. Có thể bấm nút để làm theo, và chạy cùng mã trên Google Colab. Gồm sáu tập: cái bẫy của trung bình → xử lý dữ liệu giữ lại phần đuôi → đường cong của năm mô hình → phần dự phòng và chi phí → mô hình thay thế chuyển mô hình tốt nhất thành bảng quy tắc → ứng dụng báo giá. Chuỗi trước: Insurtech_01 mô hình phân loại · 02 phân loại thực hành.

- Bài viết: Ahn Sangsun (Giám đốc điều hành M-Robo)
- Giấy phép: CC BY-NC 4.0 (bài viết, mã, hình). Dữ liệu tuân theo điều kiện của nguồn gốc.
- Địa chỉ công khai: https://adminmrobo.github.io/ai-biz-insurtech-03/ (tên kho `adminmrobo/ai-biz-insurtech-03` chỉ là tạm — muốn đổi thì sửa CFG trong build/kit.py và REPO_URL trong code/common.py, rồi build lại)
- Phần 2 bản thực hành: https://adminmrobo.github.io/ai-biz-insurtech-04/

## Ngôn ngữ

| Ngôn ngữ | Thư mục | Trạng thái |
|---|---|---|
| 한국어 | `/` | Bản gốc |
| English · 中文 · 日本語 · O'zbekcha · Русский | `en/` `zh/` `ja/` `uz/` `ru/` | Dự kiến dịch |

Chọn ở ô ngôn ngữ phía trên bên phải trang. Lựa chọn được ghi nhớ trên trình duyệt (`it3_lang`), hoặc có thể thêm `?lang=xx` vào địa chỉ.

## Danh sách chương

| Chương | Tệp | Tiêu đề | Loại |
|---|---|---|---|
| 1 | `1_charges_question.html` | Chỉ trung bình cho mọi người: Cạm bẫy của trung bình | Giải thích · 4 câu kiểm tra |
| 2 | `2_data_cleaning.html` | Đừng xóa, hãy giữ: trùng lặp · ngoại lệ · log | Thực hành · 3 câu kiểm tra |
| 3 | `3_five_models.html` | Năm mô hình, năm đường cong | Dạng hoạt hình · 4 câu kiểm tra · hướng dẫn |
| 4 | `4_margin_lab.html` | Phòng thí nghiệm dự phòng và chi phí | Dạng phòng thí nghiệm · 3 câu kiểm tra · bài thí nghiệm |
| 5 | `5_surrogate_tree.html` | Cây bắt chước mô hình tốt nhất | Giải thích · 4 câu kiểm tra |
| 6 | `6_quote_app.html` | Bảng tiêu chuẩn chính là báo giá: ứng dụng báo giá chi phí y tế | Dạng tổng kết · 4 câu kiểm tra · hướng dẫn |

Trang đầu `index.html` · đáp án cho giảng viên `answers.html` (#a1 … #a6) · tổng cộng 22 câu kiểm tra.

## Thư mục

```
├── index.html · 1_… ~ 6_….html · answers.html · 404.html
├── assets/                   식구 그림(인슈어테크_01·02 와 같은 파일) · hero.webp(키 비주얼) · s{n}.webp(편 끝 장면 1440×800) · c{n}.webp(지도 카드, 장면 가운데 720×660)
├── code/                     정식 코드: common.py(1부·2부 같은 파일), f1.py ~ f6.py
│   └── easy/                 초보용 코드: e1.py ~ e6.py (def·for·if·lambda·들여쓰기 없음)
├── data/                     insurance.csv · split.csv · surrogate_tree.json
├── prompts/                  AI 튜터 프롬프트 ai_prompt_1.md ~ ai_prompt_6.md
├── README.md · LICENSE.md · .nojekyll
```

## Dữ liệu

- Nguồn gốc: https://raw.githubusercontent.com/fintech-data/Revolution/main/data/insurance.csv
- `data/insurance.csv` là bản **sao y nguyên** của tệp trên. md5 `d5364d06246fb4bfa4cc7d1ee89ebd0d` (giống bản gốc). 1.338 dòng × 7 cột (age, sex, bmi, children, smoker, region, charges).
- Mã (`common.load_raw`) đọc theo thứ tự: tệp trong kho → địa chỉ raw của kho → địa chỉ nguồn gốc. Cũng có thể truyền đường dẫn qua biến môi trường `INS_DATA`.
- Quy tắc làm sạch (`common.clean`): chỉ bỏ 1 dòng trùng hoàn toàn (số dòng 581) → còn 1.337 dòng. Số tiền cần dự đoán (charges) không bị cắt hay sửa. 139 dòng charges và 9 dòng bmi nằm ngoài IQR được giữ nguyên. Không có giá trị thiếu.
- **Không tạo dữ liệu giả · không tăng cường dữ liệu (dòng tổng hợp · nhân đôi dòng · thêm nhiễu vào đáp án).**
- Phần 1, chia: chia tầng theo thập phân vị charges 80:20, `random_state=42` → học 1,069 / kiểm tra 268 (`data/split.csv`). Phần 2, kiểm định: `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` chia tầng theo cùng thập phân vị.
- Đường cơ sở (mức trung bình học $13,250 cho tất cả mọi người): Phần 1, MAE kiểm tra $9,151 · R² −0.0001 · MAE top 10% chi phí cao $28,371.
- Tái lập: `cd code && python f1.py` … (cũng có thể chạy `python code/f1.py` từ thư mục gốc của kho).

## Lưu ý

Chuỗi bài này là phần giải thích phục vụ học tập. Không phải tư vấn mua bảo hiểm, phí bảo hiểm, thẩm định bồi thường, đầu tư hay y tế. Dữ liệu là bản gốc của bộ dữ liệu học tập công khai, không phản ánh biểu phí hay tiêu chuẩn thẩm định hiện hành của bất kỳ công ty bảo hiểm thực tế nào. Thông tin sức khỏe (hút thuốc · BMI) chỉ dùng để minh họa, không phải tư vấn y tế. Trong định phí bảo hiểm thực tế, việc sử dụng các đặc điểm như giới tính, khu vực, tuổi có thể bị cấm hoặc hạn chế theo quy định giám sát.

---

<a id="ru"></a>

**[한국어](#ko) · [English](#en) · [中文](#zh) · [日本語](#ja) · [Oʻzbekcha](#uz) · [Русский](#ru) · [Tiếng Việt](#vi)**

---

<a id="ko"></a>

**[한국어](#ko)** · English · 中文 · 日本語 · O'zbekcha · Русский (перевод запланирован)

---
<a id="ko"></a>
# AI (искусственный интеллект) x Бизнес #1 Страхование_03_регрессия

Интерактивный учебник по созданию регрессионной модели, которая предсказывает годовые медицинские расходы (сумму выставленных счетов) по возрасту, полу, ИМТ, числу детей, статусу курения и региону 1,337 держателей health-страховки. Достаточно нажимать кнопки, а тот же код можно запустить в Google Colab без изменений. Шесть выпусков: ловушка среднего → очистка данных, сохраняющая хвост → кривые пяти моделей → запас и затраты → суррогатная модель, переносящая лучшую модель в таблицу правил → приложение для оценки. Предыдущие серии: Инсуртех_01 Классификационная модель · 02 Классификационная модель_практика.

- Текст: Ан Сансун (генеральный директор M-Robo)
- Лицензия: CC BY-NC 4.0 (текст, код, рисунки). Данные соответствуют условиям исходного источника.
- Публичный адрес: https://adminmrobo.github.io/ai-biz-insurtech-03/ (имя репозитория `adminmrobo/ai-biz-insurtech-03` — рабочее; чтобы поменять, исправьте CFG в build/kit.py и REPO_URL в code/common.py и пересоберите)
- Часть 2, практическая: https://adminmrobo.github.io/ai-biz-insurtech-04/

## Язык

| Язык | Папка | Статус |
|---|---|---|
| 한국어 | `/` | Оригинал |
| English · 中文 · 日本語 · O'zbekcha · Русский | `en/` `zh/` `ja/` `uz/` `ru/` | Перевод запланирован |

Язык выбирается в поле в правом верхнем углу страницы. Выбор запоминается в браузере (`it3_lang`), а также можно добавить к адресу `?lang=xx`.

## Список выпусков

| Выпуск | Файлы | Название | Тип |
|---|---|---|---|
| 1 | `1_charges_question.html` | Среднее для всех: ловушка среднего | Объяснение · 4 проверочных вопроса |
| 2 | `2_data_cleaning.html` | Не удалять, а сохранить: дубликаты · выбросы · логарифм | Метод · 3 проверочных вопроса |
| 3 | `3_five_models.html` | Пять моделей, пять кривых | Анимация · 4 проверочных вопроса · рекомендации |
| 4 | `4_margin_lab.html` | Лаборатория запаса и стоимости | Лабораторная · 3 проверочных вопроса · задание |
| 5 | `5_surrogate_tree.html` | Дерево, которое подражает лучшей модели | Объяснение · 4 проверочных вопроса |
| 6 | `6_quote_app.html` | Стандарт — это и есть смета: приложение оценки медрасходов | Обзор · 4 проверочных вопроса · рекомендации |

Стартовая страница `index.html` · ответы для преподавателя `answers.html` (#a1 … #a6) · всего 22 проверочных вопроса

## Папка

```
├── index.html · 1_… ~ 6_….html · answers.html · 404.html
├── assets/                   식구 그림(인슈어테크_01·02 와 같은 파일) · hero.webp(키 비주얼) · s{n}.webp(편 끝 장면 1440×800) · c{n}.webp(지도 카드, 장면 가운데 720×660)
├── code/                     정식 코드: common.py(1부·2부 같은 파일), f1.py ~ f6.py
│   └── easy/                 초보용 코드: e1.py ~ e6.py (def·for·if·lambda·들여쓰기 없음)
├── data/                     insurance.csv · split.csv · surrogate_tree.json
├── prompts/                  AI 튜터 프롬프트 ai_prompt_1.md ~ ai_prompt_6.md
├── README.md · LICENSE.md · .nojekyll
```

## данные

- Первоисточник: https://raw.githubusercontent.com/fintech-data/Revolution/main/data/insurance.csv
- `data/insurance.csv` — **точная копия** указанного файла. md5 `d5364d06246fb4bfa4cc7d1ee89ebd0d` (совпадает с оригиналом). 1 338 строк × 7 столбцов (age, sex, bmi, children, smoker, region, charges).
- Код (`common.load_raw`) читает файл в таком порядке: файл в репозитории → raw-адрес репозитория → адрес первоисточника. Путь можно задать переменной окружения `INS_DATA`.
- Правило очистки (`common.clean`): удаляется одна полностью совпадающая строка (номер строки 581) → 1 337 строк. Целевое значение (charges) не обрезается и не исправляется. 139 строк charges и 9 строк bmi вне IQR оставляются как есть. Пропусков нет.
- **Синтетические данные, аугментацию (искусственные строки, копирование строк, шум в ответах) мы не делаем.**
- Часть 1, разбиение: стратифицированное 80:20 по 10 децилям charges, `random_state=42` → обучение 1 069 / проверка 268 (`data/split.csv`). Часть 2, валидация: `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` по тем же децилям.
- Базовая линия (всем — среднее обучающей выборки, $13 250): в части 1 на проверке MAE $9 151 · R² −0,0001 · MAE для верхних 10% дорогих случаев $28 371.
- Воспроизведение: `cd code && python f1.py` … (можно и из корня репозитория: `python code/f1.py`)

## Важно

Эта серия — учебные объяснения. Это не совет по страхованию, страховым премиям, рассмотрению страховых выплат, инвестициям или медицине. Данные — открытый учебный набор и не отражают действующие тарифы или правила андеррайтинга какой-либо страховой компании. Данные о здоровье (курение, ИМТ) приведены для объяснения и не являются медицинской рекомендацией. При реальном расчёте страховых премий использование таких признаков, как пол, регион или возраст, может быть запрещено или ограничено нормами регулятора.

---

<a id="en"></a>

**[Korean](#ko)** · **English** · 中文 · 日本語 · O'zbekcha · Русский (translation planned)

---
<a id="ko"></a>
# AI (artificial intelligence) x Business #1 InsurTech_03_Regression model

This is an interactive course that builds a regression model predicting one-year medical costs (claim amounts) from the age, sex, BMI, number of children, smoking status, and region of 1,337 health insurance subscribers. Just press the buttons to follow along, and the same code can be run as is in Google Colab. It has six parts: the averages trap → data cleaning that protects the tail → curves of five models → safety margin and cost → a surrogate model that moves the best model into a rule table → an estimate app. Previous series: Insurtech_01 classification model · 02 classification model in practice.

- Article: Ahn Sangsun (CEO, M-Robo Inc.)
- License: CC BY-NC 4.0 (text, code, figures). Data follows the terms of its original source.
- Public address: https://adminmrobo.github.io/ai-biz-insurtech-03/ (the repo name `adminmrobo/ai-biz-insurtech-03` is a placeholder — to change it, edit CFG in build/kit.py and REPO_URL in code/common.py, then rebuild)
- Part 2, hands-on: https://adminmrobo.github.io/ai-biz-insurtech-04/

## Language

| Language | Folder | Status |
|---|---|---|
| 한국어 | `/` | Source |
| English · 中文 · 日本語 · O'zbekcha · Русский | `en/` `zh/` `ja/` `uz/` `ru/` | Translation pending |

Choose from the language box at the top right of the page. Your choice is remembered in the browser (`it3_lang`), and you can also add `?lang=xx` to the address.

## Chapter list

| Chapter | Files | Title | Type |
|---|---|---|---|
| 1 | `1_charges_question.html` | Average for everyone: the mean trap | Explainer · 4 check questions |
| 2 | `2_data_cleaning.html` | Keep, don't cut: duplicates · outliers · log | How-to · 3 check questions |
| 3 | `3_five_models.html` | Five models, five curves | Animation · 4 check questions · guidelines |
| 4 | `4_margin_lab.html` | Margin and cost lab | Lab · 3 check questions · lab tasks |
| 5 | `5_surrogate_tree.html` | A tree that imitates the best model | Explainer · 4 check questions |
| 6 | `6_quote_app.html` | The standard is the quote: a medical cost estimator app | Summary · 4 check questions · guidelines |

Start page `index.html` · answer key for educators `answers.html` (#a1 … #a6) · 22 check questions in total

## Folder

```
├── index.html · 1_… ~ 6_….html · answers.html · 404.html
├── assets/                   식구 그림(인슈어테크_01·02 와 같은 파일) · hero.webp(키 비주얼) · s{n}.webp(편 끝 장면 1440×800) · c{n}.webp(지도 카드, 장면 가운데 720×660)
├── code/                     정식 코드: common.py(1부·2부 같은 파일), f1.py ~ f6.py
│   └── easy/                 초보용 코드: e1.py ~ e6.py (def·for·if·lambda·들여쓰기 없음)
├── data/                     insurance.csv · split.csv · surrogate_tree.json
├── prompts/                  AI 튜터 프롬프트 ai_prompt_1.md ~ ai_prompt_6.md
├── README.md · LICENSE.md · .nojekyll
```

## Data

- Original source: https://raw.githubusercontent.com/fintech-data/Revolution/main/data/insurance.csv
- `data/insurance.csv` is an **exact copy** of the file above. md5 `d5364d06246fb4bfa4cc7d1ee89ebd0d` (same as the original). 1,338 rows × 7 columns (age, sex, bmi, children, smoker, region, charges).
- The code (`common.load_raw`) reads from the file in the repo first, then from the repo's raw URL, then from the original source URL. You can also set the path with the environment variable `INS_DATA`.
- Cleaning rule (`common.clean`): only remove one completely identical row (row number 581) → 1,337 rows. The target amount (charges) is neither trimmed nor altered. The 139 charges rows and 9 bmi rows outside the IQR are kept as is. No missing values.
- **We do not generate synthetic data or augment the data (no synthetic rows, no row duplication, no added noise to the answers).**
- Part 1 split: stratified 80:20 by 10 charges deciles, `random_state=42` → training 1,069 / test 268 (`data/split.csv`). Part 2 validation: `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` stratified on the same deciles.
- Baseline (predict the training mean $13,250 for everyone): Part 1 test MAE $9,151 · R² −0.0001 · MAE for the top 10% of costs $28,371.
- To reproduce: `cd code && python f1.py` … (you can also run `python code/f1.py` from the repo root)

## Note

This series is educational. It is not advice about buying insurance, insurance premiums, insurance claim decisions, investing, or medical matters. The data is the original public learning dataset and does not represent any insurer's current premium-setting or underwriting rules. Health information (smoking, BMI) is for illustration only and is not medical advice. In real premium pricing, using characteristics such as sex, region, or age may be prohibited or restricted under regulatory rules.

---

<a id="zh"></a>

**[한국어](#ko)** · English · 中文 · 日本語 · O'zbekcha · Русский (перевод запланирован)

---
<a id="ko"></a>
# AI（人工智能）x 商业 #1 保险科技_03_回归模型

这是一本交互式教材，用1,337名参保人的年龄、性别、BMI、子女数、是否吸烟和地区来预测一年医疗费用（理赔金额）的回归模型。只需点按钮即可跟着做，同样的代码也可以直接在Google Colab中运行。共六篇：平均值的陷阱 → 保留尾部的数据清洗 → 五个模型的曲线 → 余量与成本 → 把最优模型转为规则表的代理模型 → 报价应用。前一系列：InsurTech_01 分类模型 · 02 分类模型_实战。

- 文章：文章 · 安相善（(株)M-Robo 代表）
- 许可：CC BY-NC 4.0（文章、代码、图画）。数据遵循原出处的条件。
- 公开地址：https://adminmrobo.github.io/ai-biz-insurtech-03/（仓库名 `adminmrobo/ai-biz-insurtech-03` 为暂定 — 如需更改，请修改 build/kit.py 中的 CFG 和 code/common.py 中的 REPO_URL，然后重新构建）
- 第2部实战篇：https://adminmrobo.github.io/ai-biz-insurtech-04/

## 语言

| 语言 | 文件夹 | 状态 |
|---|---|---|
| 한국어 | `/` | 原文 |
| English · 中文 · 日本語 · O'zbekcha · Русский | `en/` `zh/` `ja/` `uz/` `ru/` | 待翻译 |

在页面右上角的语言框中选择。选择会记录在浏览器中（`it3_lang`），也可以在地址后加上 `?lang=xx`。

## 章节列表

| 章 | 文件 | 标题 | 类型 |
|---|---|---|---|
| 1 | `1_charges_question.html` | 对所有人都只给平均值：平均值的陷阱 | 讲解型 · 确认题 4 道 |
| 2 | `2_data_cleaning.html` | 不删除，要守住：重复 · 异常值 · 对数 | 方法型 · 确认题 3 道 |
| 3 | `3_five_models.html` | 五个模型，五条曲线 | 动画型 · 确认题 4 道 · 指南 |
| 4 | `4_margin_lab.html` | 余量与成本实验室 | 实验室型 · 确认题 3 道 · 实验任务 |
| 5 | `5_surrogate_tree.html` | 模仿最优模型的树 | 讲解型 · 确认题 4 道 |
| 6 | `6_quote_app.html` | 标准即报价：医疗费报价应用 | 整理型 · 确认题 4 道 · 指南 |

首页 `index.html` · 教师用答案 `answers.html`（#a1 … #a6）· 确认题共 22 道

## 文件夹

```
├── index.html · 1_… ~ 6_….html · answers.html · 404.html
├── assets/                   식구 그림(인슈어테크_01·02 와 같은 파일) · hero.webp(키 비주얼) · s{n}.webp(편 끝 장면 1440×800) · c{n}.webp(지도 카드, 장면 가운데 720×660)
├── code/                     정식 코드: common.py(1부·2부 같은 파일), f1.py ~ f6.py
│   └── easy/                 초보용 코드: e1.py ~ e6.py (def·for·if·lambda·들여쓰기 없음)
├── data/                     insurance.csv · split.csv · surrogate_tree.json
├── prompts/                  AI 튜터 프롬프트 ai_prompt_1.md ~ ai_prompt_6.md
├── README.md · LICENSE.md · .nojekyll
```

## 数据

- 原始来源：https://raw.githubusercontent.com/fintech-data/Revolution/main/data/insurance.csv
- `data/insurance.csv` 是上述文件的**原样复制**。md5 `d5364d06246fb4bfa4cc7d1ee89ebd0d`（与原文件相同）。1,338行 × 7列（age, sex, bmi, children, smoker, region, charges）。
- 代码（`common.load_raw`）按仓库内文件 → 仓库 raw 地址 → 原始来源地址的顺序读取。也可以通过环境变量 `INS_DATA` 指定路径。
- 清洗规则（`common.clean`）：只删除完全相同的一行（行号581）→ 1,337行。要预测的金额（charges）不做截断或修改。IQR之外的charges 139行、bmi 9行保持原样。无缺失值。
- **不做虚拟数据生成，也不做数据增强（合成行、行复制、给答案加噪声）。**
- 第1部划分：按 charges 十分位分层 80:20，`random_state=42` → 训练 1,069 / 测试 268（`data/split.csv`）。第2部验证：同样按十分位分层的 `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`。
- 基线（对所有人都预测训练均值 $13,250）：第1部测试 MAE $9,151 · R² −0.0001 · 高额前10% MAE $28,371。
- 复现：`cd code && python f1.py` …（在仓库根目录运行 `python code/f1.py` 也可以）

## 注意

本系列为教学说明，不构成投保、保费、理赔审核、投资或医疗方面的建议。数据为公开学习数据的原件，不代表任何真实保险公司当前的保费计算或审核标准。健康信息（吸烟、BMI）仅用于说明，不是医疗建议。在实际保费计算中，使用性别、地区、年龄等特征可能被监管规定禁止或限制。

---

<a id="ja"></a>

**[한국어](#ko)** · English · 中文 · 日本語 · O'zbekcha · Русский (перевод запланирован)

---
<a id="ko"></a>
# AI(人工知能) x ビジネス #1 インシュアテック_03_回帰モデル

健康保険加入者1,337人の年齢・性別・BMI・子ども数・喫煙の有無・地域から1年の医療費(請求額)を当てる回帰モデルを作るインタラクティブ教材です。ボタンを押すだけでついて来られ、同じコードをGoogle Colabでそのまま実行できます。平均の落とし穴 → テールを守るデータ整理 → モデル5つの曲線 → 余裕分と費用 → 最良のモデルを規則表へ移す代理モデル → 見積もりアプリまでの6編です。前のシリーズ：インシュアテック_01 分類モデル · 02 分類モデル_実践。

- 文：文 · アン・サンソン ((株)M-Robo 代表)
- ライセンス：CC BY-NC 4.0(文・コード・図)。データは元の出典の条件に従います。
- 公開URL: https://adminmrobo.github.io/ai-biz-insurtech-03/ (リポジトリ名 `adminmrobo/ai-biz-insurtech-03` は仮称です。変更する場合は build/kit.py の CFG と code/common.py の REPO_URL を直してから、ビルドし直してください)
- 第2部 実戦編: https://adminmrobo.github.io/ai-biz-insurtech-04/

## 言語

| 言語 | フォルダ | 状態 |
|---|---|---|
| 한국어 | `/` | 原文 |
| English · 中文 · 日本語 · O'zbekcha · Русский | `en/` `zh/` `ja/` `uz/` `ru/` | 翻訳予定 |

ページ右上の言語ボックスで選びます。選択はブラウザに記憶され(`it3_lang`)、アドレスに `?lang=xx` を付けても切り替えられます。

## 編の一覧

| 編 | ファイル | タイトル | 種類 |
|---|---|---|---|
| 1 | `1_charges_question.html` | みんなに平均だけ: 平均の罠 | 解説型 · 確認問題 4 |
| 2 | `2_data_cleaning.html` | 捨てずに守る: 重複 · 外れ値 · 対数 | 方法型 · 確認問題 3 |
| 3 | `3_five_models.html` | モデル五つ、曲線五本 | アニメーション型 · 確認問題 4 · ガイドライン |
| 4 | `4_margin_lab.html` | 余裕分と費用ラボ | 実験室型 · 確認問題 3 · 実験課題 |
| 5 | `5_surrogate_tree.html` | 最強モデルをまねる木 | 解説型 · 確認問題 4 |
| 6 | `6_quote_app.html` | 基準書がそのまま見積もり: 医療費見積もりアプリ | 整理型 · 確認問題 4 · ガイドライン |

トップ画面 `index.html` · 教員用の解答 `answers.html` (#a1 … #a6) · 確認問題は全部で22問

## フォルダ

```
├── index.html · 1_… ~ 6_….html · answers.html · 404.html
├── assets/                   식구 그림(인슈어테크_01·02 와 같은 파일) · hero.webp(키 비주얼) · s{n}.webp(편 끝 장면 1440×800) · c{n}.webp(지도 카드, 장면 가운데 720×660)
├── code/                     정식 코드: common.py(1부·2부 같은 파일), f1.py ~ f6.py
│   └── easy/                 초보용 코드: e1.py ~ e6.py (def·for·if·lambda·들여쓰기 없음)
├── data/                     insurance.csv · split.csv · surrogate_tree.json
├── prompts/                  AI 튜터 프롬프트 ai_prompt_1.md ~ ai_prompt_6.md
├── README.md · LICENSE.md · .nojekyll
```

## データ

- 原典: https://raw.githubusercontent.com/fintech-data/Revolution/main/data/insurance.csv
- `data/insurance.csv` は上記ファイルを**そのままコピー**したものです。md5 `d5364d06246fb4bfa4cc7d1ee89ebd0d` (原典と同じ)。1,338行 × 7列(age, sex, bmi, children, smoker, region, charges)。
- コード(`common.load_raw`)は、リポジトリ内のファイル → リポジトリの raw アドレス → 原典アドレス の順に読みます。環境変数 `INS_DATA` でパスを指定することもできます。
- 整理規則(`common.clean`): 完全に同じ行1件(行番号581)だけを除く → 1,337行。予測する金額(charges)は切ったり直したりしない。IQR の外側にある charges 139行・bmi 9行はそのまま残す。欠損なし。
- **仮想データの生成・データ拡張(合成行・行の複製・正解へのノイズ付加)は行いません。**
- 第1部の分割: charges の10分位で層化した 80:20、`random_state=42` → 学習 1,069 / 検証 268 (`data/split.csv`)。第2部の検証: 同じ10分位で層化した `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`。
- 基準線(全員に学習平均 $13,250): 第1部の検証 MAE $9,151 · R² −0.0001 · 高額上位10% MAE $28,371。
- 再現: `cd code && python f1.py` … (リポジトリのルートで `python code/f1.py` でも可)

## 注意

このシリーズは教育用の説明です。保険への加入・保険料・保険金の審査・投資・医療について助言するものではありません。データは公開されている学習用データの原典で、実際の保険会社の現在の保険料算定や審査基準を示すものではありません。健康情報(喫煙・BMI)は説明用であり、医療上の助言ではありません。実際の保険料算定で性別・地域・年齢などの特性を使うことは、監督規定により禁止または制限されている場合があります。

---

<a id="uz"></a>

**[Koreyscha](#ko)** · English · 中文 · 日本語 · O'zbekcha · Русский (tarjima kutilmoqda)

---
<a id="ko"></a>
# AI(sun‘iy intellekt) x biznes #1 Insurtech_03_regressiya modeli

1 337 nafar sog‘liqni sug‘urtalash mijozining yoshi, jinsi, BMI, bolalar soni, chekish holati va hududi bo‘yicha 1 yillik tibbiy xarajatni (da’vo summasi) bashorat qiluvchi regressiya modelini yaratish bo‘yicha interaktiv qo‘llanma. Tugmalar bilan kuzatib boring; bir xil kodni Google Colab’da to‘g‘ridan-to‘g‘ri ishga tushiring. O‘rtacha qiymat tuzog‘i → quyruqni saqlaydigan ma’lumotlarni tozalash → beshta modelning egri chiziqlari → zaxira va xarajat → eng yaxshi modelni qoidalar jadvaliga ko‘chiruvchi surrogat model → narx hisoblash ilovasi — jami olti qism. Oldingi seriya: insurtech_01 tasniflash modeli · 02 tasniflash modeli_amaliyot.

- Matn: Ahn Sangsun (M-Robo kompaniyasi rahbari)
- Litsenziya: CC BY-NC 4.0 (matn · kod · rasm). Maʼlumot asl manba shartlariga bo‘ysunadi.
- Ommaviy manzil: https://adminmrobo.github.io/ai-biz-insurtech-03/ (`adminmrobo/ai-biz-insurtech-03` ombor nomi vaqtinchalik — oʻzgartirish uchun build/kit.py dagi CFG va code/common.py dagi REPO_URL ni tahrirlab, qayta yigʻing)
- 2-qism amaliy: https://adminmrobo.github.io/ai-biz-insurtech-04/

## Til

| Til | Papka | Holat |
|---|---|---|
| 한국어 | `/` | Asl |
| English · 中文 · 日本語 · O'zbekcha · Русский | `en/` `zh/` `ja/` `uz/` `ru/` | Tarjima rejalashtirilgan |

Sahifaning oʻng yuqori burchagidagi til oynasidan tanlanadi. Tanlov brauzerda saqlanadi (`it3_lang`), manzilga `?lang=xx` qoʻshsa ham boʻladi.

## Qismlar roʻyxati

| Qism | Fayllar | Sarlavha | Turi |
|---|---|---|---|
| 1 | `1_charges_question.html` | Hammaga faqat oʻrtacha qiymat: oʻrtacha qiymat tuzogi | Izohli tur · tekshiruv savollari 4 ta |
| 2 | `2_data_cleaning.html` | Oʻchirmay saqlang: takrorlar · chetga chiqqanlar · log | Usul turi · tekshiruv savollari 3 ta |
| 3 | `3_five_models.html` | Besh model, besh egri | Animatsiyali tur · tekshiruv savollari 4 ta · qoʻllanma |
| 4 | `4_margin_lab.html` | Zaxira va xarajat laboratoriyasi | Laboratoriya turi · tekshiruv savollari 3 ta · amaliy topshiriq |
| 5 | `5_surrogate_tree.html` | Eng yaxshi modelga taqlid qiluvchi daraxt | Izohli tur · tekshiruv savollari 4 ta |
| 6 | `6_quote_app.html` | Qogʻoz qoida narxlash: tibbiy xarajat narxlash ilovasi | Xulosa turi · tekshiruv savollari 4 ta · qoʻllanma |

Boshlangʻich sahifa `index.html` · oʻqituvchi uchun javoblar `answers.html` (#a1 … #a6) · tekshiruv savollari jami 22 ta

## Papka

```
├── index.html · 1_… ~ 6_….html · answers.html · 404.html
├── assets/                   식구 그림(인슈어테크_01·02 와 같은 파일) · hero.webp(키 비주얼) · s{n}.webp(편 끝 장면 1440×800) · c{n}.webp(지도 카드, 장면 가운데 720×660)
├── code/                     정식 코드: common.py(1부·2부 같은 파일), f1.py ~ f6.py
│   └── easy/                 초보용 코드: e1.py ~ e6.py (def·for·if·lambda·들여쓰기 없음)
├── data/                     insurance.csv · split.csv · surrogate_tree.json
├── prompts/                  AI 튜터 프롬프트 ai_prompt_1.md ~ ai_prompt_6.md
├── README.md · LICENSE.md · .nojekyll
```

## Maʼlumot

- Asl manba: https://raw.githubusercontent.com/fintech-data/Revolution/main/data/insurance.csv
- `data/insurance.csv` yuqoridagi faylning **aynan nusxasi**. md5 `d5364d06246fb4bfa4cc7d1ee89ebd0d` (asl nusxa bilan bir xil). 1 338 qator × 7 ustun (age, sex, bmi, children, smoker, region, charges).
- Kod (`common.load_raw`) avval ombordagi fayl, keyin ombor raw manzili, soʻngra asl manba manzilidan oʻqiydi. Yoʻlni `INS_DATA` muhit oʻzgaruvchisi orqali ham berish mumkin.
- Tozalash qoidasi (`common.clean`): faqat bitta to‘liq bir xil qator (qator raqami 581) olib tashlanadi → 1 337 qator. Maqsadli summa (charges) kesilmaydi va o‘zgartirilmaydi. IQR tashqarisidagi charges 139 qator va bmi 9 qator o‘z holicha qoldiriladi. Bo‘sh qiymatlar yo‘q.
- **Sun’iy maʼlumot yaratilmaydi · maʼlumot kengaytirilmaydi (sintetik qatorlar, qatorlarni takrorlash, javobga shovqin qoʻshish yoʻq).**
- 1-qism ajratish: charges boʻyicha 10 ta kvantil boʻyicha qatlamlangan 80:20, `random_state=42` → oʻquv 1 069 / sinov 268 (`data/split.csv`). 2-qism tekshiruv: xuddi shu 10 kvantil boʻyicha qatlamlangan `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`.
- Asosiy taqqoslash (hammaga oʻquv oʻrtachasi $13 250): 1-qism sinov MAE $9 151 · R² −0,0001 · yuqori 10% xarajat MAE $28 371.
- Qayta ishlab chiqarish: `cd code && python f1.py` … (ombor ildizidan `python code/f1.py` ham ishlaydi)

## Ogohlantirish

Bu seriya taʼlim uchun tushuntirishdir. Sugʻurtaga yozilish, sugʻurta toʻlovi, toʻlov hisoblash, sarmoya yoki tibbiyot boʻyicha maslahat emas. Maʼlumot ochiq oʻquv maʼlumotining asl nusxasi boʻlib, sugʻurta kompaniyasining hozirgi toʻlov yoki koʻrib chiqish mezonlarini bildirmaydi. Sogʻliq maʼlumoti (chekish, BMI) faqat tushuntirish uchun, tibbiy maslahat emas. Haqiqiy sugʻurta toʻlovini hisoblashda jins, hudud, yosh kabi xususiyatlardan foydalanish nazorat qoidalariga koʻra taqiqlangan yoki cheklangan boʻlishi mumkin.

---

<a id="ru"></a>

**[한국어](#ko)** · English · 中文 · 日本語 · O'zbekcha · Русский (перевод запланирован)

---
<a id="ko"></a>
# AI (искусственный интеллект) x Бизнес #1 Страхование_03_регрессия

Интерактивный учебник по созданию регрессионной модели, которая предсказывает годовые медицинские расходы (сумму выставленных счетов) по возрасту, полу, ИМТ, числу детей, статусу курения и региону 1,337 держателей health-страховки. Достаточно нажимать кнопки, а тот же код можно запустить в Google Colab без изменений. Шесть выпусков: ловушка среднего → очистка данных, сохраняющая хвост → кривые пяти моделей → запас и затраты → суррогатная модель, переносящая лучшую модель в таблицу правил → приложение для оценки. Предыдущие серии: Инсуртех_01 Классификационная модель · 02 Классификационная модель_практика.

- Текст: Ан Сансун (генеральный директор M-Robo)
- Лицензия: CC BY-NC 4.0 (текст, код, рисунки). Данные соответствуют условиям исходного источника.
- Публичный адрес: https://adminmrobo.github.io/ai-biz-insurtech-03/ (имя репозитория `adminmrobo/ai-biz-insurtech-03` — рабочее; чтобы поменять, исправьте CFG в build/kit.py и REPO_URL в code/common.py и пересоберите)
- Часть 2, практическая: https://adminmrobo.github.io/ai-biz-insurtech-04/

## Язык

| Язык | Папка | Статус |
|---|---|---|
| 한국어 | `/` | Оригинал |
| English · 中文 · 日本語 · O'zbekcha · Русский | `en/` `zh/` `ja/` `uz/` `ru/` | Перевод запланирован |

Язык выбирается в поле в правом верхнем углу страницы. Выбор запоминается в браузере (`it3_lang`), а также можно добавить к адресу `?lang=xx`.

## Список выпусков

| Выпуск | Файлы | Название | Тип |
|---|---|---|---|
| 1 | `1_charges_question.html` | Среднее для всех: ловушка среднего | Объяснение · 4 проверочных вопроса |
| 2 | `2_data_cleaning.html` | Не удалять, а сохранить: дубликаты · выбросы · логарифм | Метод · 3 проверочных вопроса |
| 3 | `3_five_models.html` | Пять моделей, пять кривых | Анимация · 4 проверочных вопроса · рекомендации |
| 4 | `4_margin_lab.html` | Лаборатория запаса и стоимости | Лабораторная · 3 проверочных вопроса · задание |
| 5 | `5_surrogate_tree.html` | Дерево, которое подражает лучшей модели | Объяснение · 4 проверочных вопроса |
| 6 | `6_quote_app.html` | Стандарт — это и есть смета: приложение оценки медрасходов | Обзор · 4 проверочных вопроса · рекомендации |

Стартовая страница `index.html` · ответы для преподавателя `answers.html` (#a1 … #a6) · всего 22 проверочных вопроса

## Папка

```
├── index.html · 1_… ~ 6_….html · answers.html · 404.html
├── assets/                   식구 그림(인슈어테크_01·02 와 같은 파일) · hero.webp(키 비주얼) · s{n}.webp(편 끝 장면 1440×800) · c{n}.webp(지도 카드, 장면 가운데 720×660)
├── code/                     정식 코드: common.py(1부·2부 같은 파일), f1.py ~ f6.py
│   └── easy/                 초보용 코드: e1.py ~ e6.py (def·for·if·lambda·들여쓰기 없음)
├── data/                     insurance.csv · split.csv · surrogate_tree.json
├── prompts/                  AI 튜터 프롬프트 ai_prompt_1.md ~ ai_prompt_6.md
├── README.md · LICENSE.md · .nojekyll
```

## данные

- Первоисточник: https://raw.githubusercontent.com/fintech-data/Revolution/main/data/insurance.csv
- `data/insurance.csv` — **точная копия** указанного файла. md5 `d5364d06246fb4bfa4cc7d1ee89ebd0d` (совпадает с оригиналом). 1 338 строк × 7 столбцов (age, sex, bmi, children, smoker, region, charges).
- Код (`common.load_raw`) читает файл в таком порядке: файл в репозитории → raw-адрес репозитория → адрес первоисточника. Путь можно задать переменной окружения `INS_DATA`.
- Правило очистки (`common.clean`): удаляется одна полностью совпадающая строка (номер строки 581) → 1 337 строк. Целевое значение (charges) не обрезается и не исправляется. 139 строк charges и 9 строк bmi вне IQR оставляются как есть. Пропусков нет.
- **Синтетические данные, аугментацию (искусственные строки, копирование строк, шум в ответах) мы не делаем.**
- Часть 1, разбиение: стратифицированное 80:20 по 10 децилям charges, `random_state=42` → обучение 1 069 / проверка 268 (`data/split.csv`). Часть 2, валидация: `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` по тем же децилям.
- Базовая линия (всем — среднее обучающей выборки, $13 250): в части 1 на проверке MAE $9 151 · R² −0,0001 · MAE для верхних 10% дорогих случаев $28 371.
- Воспроизведение: `cd code && python f1.py` … (можно и из корня репозитория: `python code/f1.py`)

## Важно

Эта серия — учебные объяснения. Это не совет по страхованию, страховым премиям, рассмотрению страховых выплат, инвестициям или медицине. Данные — открытый учебный набор и не отражают действующие тарифы или правила андеррайтинга какой-либо страховой компании. Данные о здоровье (курение, ИМТ) приведены для объяснения и не являются медицинской рекомендацией. При реальном расчёте страховых премий использование таких признаков, как пол, регион или возраст, может быть запрещено или ограничено нормами регулятора.

---

<a id="vi"></a>

**[Tiếng Hàn](#ko)** · English · 中文 · 日本語 · O'zbekcha · Русский (sẽ dịch) · **Tiếng Việt**

---
<a id="ko"></a>
# AI (Trí tuệ nhân tạo) x Kinh doanh #1 Insurtech_03_Mô hình hồi quy

Sách tương tác xây mô hình hồi quy dự đoán chi phí y tế 1 năm (số tiền yêu cầu bồi thường) từ tuổi, giới tính, BMI, số con, hút thuốc và khu vực của 1.337 người có bảo hiểm y tế. Có thể bấm nút để làm theo, và chạy cùng mã trên Google Colab. Gồm sáu tập: cái bẫy của trung bình → xử lý dữ liệu giữ lại phần đuôi → đường cong của năm mô hình → phần dự phòng và chi phí → mô hình thay thế chuyển mô hình tốt nhất thành bảng quy tắc → ứng dụng báo giá. Chuỗi trước: Insurtech_01 mô hình phân loại · 02 phân loại thực hành.

- Bài viết: Ahn Sangsun (Giám đốc điều hành M-Robo)
- Giấy phép: CC BY-NC 4.0 (bài viết, mã, hình). Dữ liệu tuân theo điều kiện của nguồn gốc.
- Địa chỉ công khai: https://adminmrobo.github.io/ai-biz-insurtech-03/ (tên kho `adminmrobo/ai-biz-insurtech-03` chỉ là tạm — muốn đổi thì sửa CFG trong build/kit.py và REPO_URL trong code/common.py, rồi build lại)
- Phần 2 bản thực hành: https://adminmrobo.github.io/ai-biz-insurtech-04/

## Ngôn ngữ

| Ngôn ngữ | Thư mục | Trạng thái |
|---|---|---|
| 한국어 | `/` | Bản gốc |
| English · 中文 · 日本語 · O'zbekcha · Русский | `en/` `zh/` `ja/` `uz/` `ru/` | Dự kiến dịch |

Chọn ở ô ngôn ngữ phía trên bên phải trang. Lựa chọn được ghi nhớ trên trình duyệt (`it3_lang`), hoặc có thể thêm `?lang=xx` vào địa chỉ.

## Danh sách chương

| Chương | Tệp | Tiêu đề | Loại |
|---|---|---|---|
| 1 | `1_charges_question.html` | Chỉ trung bình cho mọi người: Cạm bẫy của trung bình | Giải thích · 4 câu kiểm tra |
| 2 | `2_data_cleaning.html` | Đừng xóa, hãy giữ: trùng lặp · ngoại lệ · log | Thực hành · 3 câu kiểm tra |
| 3 | `3_five_models.html` | Năm mô hình, năm đường cong | Dạng hoạt hình · 4 câu kiểm tra · hướng dẫn |
| 4 | `4_margin_lab.html` | Phòng thí nghiệm dự phòng và chi phí | Dạng phòng thí nghiệm · 3 câu kiểm tra · bài thí nghiệm |
| 5 | `5_surrogate_tree.html` | Cây bắt chước mô hình tốt nhất | Giải thích · 4 câu kiểm tra |
| 6 | `6_quote_app.html` | Bảng tiêu chuẩn chính là báo giá: ứng dụng báo giá chi phí y tế | Dạng tổng kết · 4 câu kiểm tra · hướng dẫn |

Trang đầu `index.html` · đáp án cho giảng viên `answers.html` (#a1 … #a6) · tổng cộng 22 câu kiểm tra.

## Thư mục

```
├── index.html · 1_… ~ 6_….html · answers.html · 404.html
├── assets/                   식구 그림(인슈어테크_01·02 와 같은 파일) · hero.webp(키 비주얼) · s{n}.webp(편 끝 장면 1440×800) · c{n}.webp(지도 카드, 장면 가운데 720×660)
├── code/                     정식 코드: common.py(1부·2부 같은 파일), f1.py ~ f6.py
│   └── easy/                 초보용 코드: e1.py ~ e6.py (def·for·if·lambda·들여쓰기 없음)
├── data/                     insurance.csv · split.csv · surrogate_tree.json
├── prompts/                  AI 튜터 프롬프트 ai_prompt_1.md ~ ai_prompt_6.md
├── README.md · LICENSE.md · .nojekyll
```

## Dữ liệu

- Nguồn gốc: https://raw.githubusercontent.com/fintech-data/Revolution/main/data/insurance.csv
- `data/insurance.csv` là bản **sao y nguyên** của tệp trên. md5 `d5364d06246fb4bfa4cc7d1ee89ebd0d` (giống bản gốc). 1.338 dòng × 7 cột (age, sex, bmi, children, smoker, region, charges).
- Mã (`common.load_raw`) đọc theo thứ tự: tệp trong kho → địa chỉ raw của kho → địa chỉ nguồn gốc. Cũng có thể truyền đường dẫn qua biến môi trường `INS_DATA`.
- Quy tắc làm sạch (`common.clean`): chỉ bỏ 1 dòng trùng hoàn toàn (số dòng 581) → còn 1.337 dòng. Số tiền cần dự đoán (charges) không bị cắt hay sửa. 139 dòng charges và 9 dòng bmi nằm ngoài IQR được giữ nguyên. Không có giá trị thiếu.
- **Không tạo dữ liệu giả · không tăng cường dữ liệu (dòng tổng hợp · nhân đôi dòng · thêm nhiễu vào đáp án).**
- Phần 1, chia: chia tầng theo thập phân vị charges 80:20, `random_state=42` → học 1,069 / kiểm tra 268 (`data/split.csv`). Phần 2, kiểm định: `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` chia tầng theo cùng thập phân vị.
- Đường cơ sở (mức trung bình học $13,250 cho tất cả mọi người): Phần 1, MAE kiểm tra $9,151 · R² −0.0001 · MAE top 10% chi phí cao $28,371.
- Tái lập: `cd code && python f1.py` … (cũng có thể chạy `python code/f1.py` từ thư mục gốc của kho).

## Lưu ý

Chuỗi bài này là phần giải thích phục vụ học tập. Không phải tư vấn mua bảo hiểm, phí bảo hiểm, thẩm định bồi thường, đầu tư hay y tế. Dữ liệu là bản gốc của bộ dữ liệu học tập công khai, không phản ánh biểu phí hay tiêu chuẩn thẩm định hiện hành của bất kỳ công ty bảo hiểm thực tế nào. Thông tin sức khỏe (hút thuốc · BMI) chỉ dùng để minh họa, không phải tư vấn y tế. Trong định phí bảo hiểm thực tế, việc sử dụng các đặc điểm như giới tính, khu vực, tuổi có thể bị cấm hoặc hạn chế theo quy định giám sát.

---

<a id="vi"></a>

**[한국어](#ko) · [English](#en) · [中文](#zh) · [日本語](#ja) · [Oʻzbekcha](#uz) · [Русский](#ru) · [Tiếng Việt](#vi)**

---

<a id="ko"></a>

**[Tiếng Hàn](#ko)** · English · 中文 · 日本語 · O'zbekcha · Русский (sẽ dịch) · **Tiếng Việt**

---
<a id="ko"></a>
# AI (Trí tuệ nhân tạo) x Kinh doanh #1 Insurtech_03_Mô hình hồi quy

Sách tương tác xây mô hình hồi quy dự đoán chi phí y tế 1 năm (số tiền yêu cầu bồi thường) từ tuổi, giới tính, BMI, số con, hút thuốc và khu vực của 1.337 người có bảo hiểm y tế. Có thể bấm nút để làm theo, và chạy cùng mã trên Google Colab. Gồm sáu tập: cái bẫy của trung bình → xử lý dữ liệu giữ lại phần đuôi → đường cong của năm mô hình → phần dự phòng và chi phí → mô hình thay thế chuyển mô hình tốt nhất thành bảng quy tắc → ứng dụng báo giá. Chuỗi trước: Insurtech_01 mô hình phân loại · 02 phân loại thực hành.

- Bài viết: Ahn Sangsun (Giám đốc điều hành M-Robo)
- Giấy phép: CC BY-NC 4.0 (bài viết, mã, hình). Dữ liệu tuân theo điều kiện của nguồn gốc.
- Địa chỉ công khai: https://adminmrobo.github.io/ai-biz-insurtech-03/ (tên kho `adminmrobo/ai-biz-insurtech-03` chỉ là tạm — muốn đổi thì sửa CFG trong build/kit.py và REPO_URL trong code/common.py, rồi build lại)
- Phần 2 bản thực hành: https://adminmrobo.github.io/ai-biz-insurtech-04/

## Ngôn ngữ

| Ngôn ngữ | Thư mục | Trạng thái |
|---|---|---|
| 한국어 | `/` | Bản gốc |
| English · 中文 · 日本語 · O'zbekcha · Русский | `en/` `zh/` `ja/` `uz/` `ru/` | Dự kiến dịch |

Chọn ở ô ngôn ngữ phía trên bên phải trang. Lựa chọn được ghi nhớ trên trình duyệt (`it3_lang`), hoặc có thể thêm `?lang=xx` vào địa chỉ.

## Danh sách chương

| Chương | Tệp | Tiêu đề | Loại |
|---|---|---|---|
| 1 | `1_charges_question.html` | Chỉ trung bình cho mọi người: Cạm bẫy của trung bình | Giải thích · 4 câu kiểm tra |
| 2 | `2_data_cleaning.html` | Đừng xóa, hãy giữ: trùng lặp · ngoại lệ · log | Thực hành · 3 câu kiểm tra |
| 3 | `3_five_models.html` | Năm mô hình, năm đường cong | Dạng hoạt hình · 4 câu kiểm tra · hướng dẫn |
| 4 | `4_margin_lab.html` | Phòng thí nghiệm dự phòng và chi phí | Dạng phòng thí nghiệm · 3 câu kiểm tra · bài thí nghiệm |
| 5 | `5_surrogate_tree.html` | Cây bắt chước mô hình tốt nhất | Giải thích · 4 câu kiểm tra |
| 6 | `6_quote_app.html` | Bảng tiêu chuẩn chính là báo giá: ứng dụng báo giá chi phí y tế | Dạng tổng kết · 4 câu kiểm tra · hướng dẫn |

Trang đầu `index.html` · đáp án cho giảng viên `answers.html` (#a1 … #a6) · tổng cộng 22 câu kiểm tra.

## Thư mục

```
├── index.html · 1_… ~ 6_….html · answers.html · 404.html
├── assets/                   식구 그림(인슈어테크_01·02 와 같은 파일) · hero.webp(키 비주얼) · s{n}.webp(편 끝 장면 1440×800) · c{n}.webp(지도 카드, 장면 가운데 720×660)
├── code/                     정식 코드: common.py(1부·2부 같은 파일), f1.py ~ f6.py
│   └── easy/                 초보용 코드: e1.py ~ e6.py (def·for·if·lambda·들여쓰기 없음)
├── data/                     insurance.csv · split.csv · surrogate_tree.json
├── prompts/                  AI 튜터 프롬프트 ai_prompt_1.md ~ ai_prompt_6.md
├── README.md · LICENSE.md · .nojekyll
```

## Dữ liệu

- Nguồn gốc: https://raw.githubusercontent.com/fintech-data/Revolution/main/data/insurance.csv
- `data/insurance.csv` là bản **sao y nguyên** của tệp trên. md5 `d5364d06246fb4bfa4cc7d1ee89ebd0d` (giống bản gốc). 1.338 dòng × 7 cột (age, sex, bmi, children, smoker, region, charges).
- Mã (`common.load_raw`) đọc theo thứ tự: tệp trong kho → địa chỉ raw của kho → địa chỉ nguồn gốc. Cũng có thể truyền đường dẫn qua biến môi trường `INS_DATA`.
- Quy tắc làm sạch (`common.clean`): chỉ bỏ 1 dòng trùng hoàn toàn (số dòng 581) → còn 1.337 dòng. Số tiền cần dự đoán (charges) không bị cắt hay sửa. 139 dòng charges và 9 dòng bmi nằm ngoài IQR được giữ nguyên. Không có giá trị thiếu.
- **Không tạo dữ liệu giả · không tăng cường dữ liệu (dòng tổng hợp · nhân đôi dòng · thêm nhiễu vào đáp án).**
- Phần 1, chia: chia tầng theo thập phân vị charges 80:20, `random_state=42` → học 1,069 / kiểm tra 268 (`data/split.csv`). Phần 2, kiểm định: `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` chia tầng theo cùng thập phân vị.
- Đường cơ sở (mức trung bình học $13,250 cho tất cả mọi người): Phần 1, MAE kiểm tra $9,151 · R² −0.0001 · MAE top 10% chi phí cao $28,371.
- Tái lập: `cd code && python f1.py` … (cũng có thể chạy `python code/f1.py` từ thư mục gốc của kho).

## Lưu ý

Chuỗi bài này là phần giải thích phục vụ học tập. Không phải tư vấn mua bảo hiểm, phí bảo hiểm, thẩm định bồi thường, đầu tư hay y tế. Dữ liệu là bản gốc của bộ dữ liệu học tập công khai, không phản ánh biểu phí hay tiêu chuẩn thẩm định hiện hành của bất kỳ công ty bảo hiểm thực tế nào. Thông tin sức khỏe (hút thuốc · BMI) chỉ dùng để minh họa, không phải tư vấn y tế. Trong định phí bảo hiểm thực tế, việc sử dụng các đặc điểm như giới tính, khu vực, tuổi có thể bị cấm hoặc hạn chế theo quy định giám sát.

---

<a id="en"></a>

**[Korean](#ko)** · **English** · 中文 · 日本語 · O'zbekcha · Русский (translation planned)

---
<a id="ko"></a>
# AI (artificial intelligence) x Business #1 InsurTech_03_Regression model

This is an interactive course that builds a regression model predicting one-year medical costs (claim amounts) from the age, sex, BMI, number of children, smoking status, and region of 1,337 health insurance subscribers. Just press the buttons to follow along, and the same code can be run as is in Google Colab. It has six parts: the averages trap → data cleaning that protects the tail → curves of five models → safety margin and cost → a surrogate model that moves the best model into a rule table → an estimate app. Previous series: Insurtech_01 classification model · 02 classification model in practice.

- Article: Ahn Sangsun (CEO, M-Robo Inc.)
- License: CC BY-NC 4.0 (text, code, figures). Data follows the terms of its original source.
- Public address: https://adminmrobo.github.io/ai-biz-insurtech-03/ (the repo name `adminmrobo/ai-biz-insurtech-03` is a placeholder — to change it, edit CFG in build/kit.py and REPO_URL in code/common.py, then rebuild)
- Part 2, hands-on: https://adminmrobo.github.io/ai-biz-insurtech-04/

## Language

| Language | Folder | Status |
|---|---|---|
| 한국어 | `/` | Source |
| English · 中文 · 日本語 · O'zbekcha · Русский | `en/` `zh/` `ja/` `uz/` `ru/` | Translation pending |

Choose from the language box at the top right of the page. Your choice is remembered in the browser (`it3_lang`), and you can also add `?lang=xx` to the address.

## Chapter list

| Chapter | Files | Title | Type |
|---|---|---|---|
| 1 | `1_charges_question.html` | Average for everyone: the mean trap | Explainer · 4 check questions |
| 2 | `2_data_cleaning.html` | Keep, don't cut: duplicates · outliers · log | How-to · 3 check questions |
| 3 | `3_five_models.html` | Five models, five curves | Animation · 4 check questions · guidelines |
| 4 | `4_margin_lab.html` | Margin and cost lab | Lab · 3 check questions · lab tasks |
| 5 | `5_surrogate_tree.html` | A tree that imitates the best model | Explainer · 4 check questions |
| 6 | `6_quote_app.html` | The standard is the quote: a medical cost estimator app | Summary · 4 check questions · guidelines |

Start page `index.html` · answer key for educators `answers.html` (#a1 … #a6) · 22 check questions in total

## Folder

```
├── index.html · 1_… ~ 6_….html · answers.html · 404.html
├── assets/                   식구 그림(인슈어테크_01·02 와 같은 파일) · hero.webp(키 비주얼) · s{n}.webp(편 끝 장면 1440×800) · c{n}.webp(지도 카드, 장면 가운데 720×660)
├── code/                     정식 코드: common.py(1부·2부 같은 파일), f1.py ~ f6.py
│   └── easy/                 초보용 코드: e1.py ~ e6.py (def·for·if·lambda·들여쓰기 없음)
├── data/                     insurance.csv · split.csv · surrogate_tree.json
├── prompts/                  AI 튜터 프롬프트 ai_prompt_1.md ~ ai_prompt_6.md
├── README.md · LICENSE.md · .nojekyll
```

## Data

- Original source: https://raw.githubusercontent.com/fintech-data/Revolution/main/data/insurance.csv
- `data/insurance.csv` is an **exact copy** of the file above. md5 `d5364d06246fb4bfa4cc7d1ee89ebd0d` (same as the original). 1,338 rows × 7 columns (age, sex, bmi, children, smoker, region, charges).
- The code (`common.load_raw`) reads from the file in the repo first, then from the repo's raw URL, then from the original source URL. You can also set the path with the environment variable `INS_DATA`.
- Cleaning rule (`common.clean`): only remove one completely identical row (row number 581) → 1,337 rows. The target amount (charges) is neither trimmed nor altered. The 139 charges rows and 9 bmi rows outside the IQR are kept as is. No missing values.
- **We do not generate synthetic data or augment the data (no synthetic rows, no row duplication, no added noise to the answers).**
- Part 1 split: stratified 80:20 by 10 charges deciles, `random_state=42` → training 1,069 / test 268 (`data/split.csv`). Part 2 validation: `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` stratified on the same deciles.
- Baseline (predict the training mean $13,250 for everyone): Part 1 test MAE $9,151 · R² −0.0001 · MAE for the top 10% of costs $28,371.
- To reproduce: `cd code && python f1.py` … (you can also run `python code/f1.py` from the repo root)

## Note

This series is educational. It is not advice about buying insurance, insurance premiums, insurance claim decisions, investing, or medical matters. The data is the original public learning dataset and does not represent any insurer's current premium-setting or underwriting rules. Health information (smoking, BMI) is for illustration only and is not medical advice. In real premium pricing, using characteristics such as sex, region, or age may be prohibited or restricted under regulatory rules.

---

<a id="zh"></a>

**[Tiếng Hàn](#ko)** · English · 中文 · 日本語 · O'zbekcha · Русский (sẽ dịch) · **Tiếng Việt**

---
<a id="ko"></a>
# AI（人工智能）x 商业 #1 保险科技_03_回归模型

这是一本交互式教材，用1,337名参保人的年龄、性别、BMI、子女数、是否吸烟和地区来预测一年医疗费用（理赔金额）的回归模型。只需点按钮即可跟着做，同样的代码也可以直接在Google Colab中运行。共六篇：平均值的陷阱 → 保留尾部的数据清洗 → 五个模型的曲线 → 余量与成本 → 把最优模型转为规则表的代理模型 → 报价应用。前一系列：InsurTech_01 分类模型 · 02 分类模型_实战。

- 文章：文章 · 安相善（(株)M-Robo 代表）
- 许可：CC BY-NC 4.0（文章、代码、图画）。数据遵循原出处的条件。
- 公开地址：https://adminmrobo.github.io/ai-biz-insurtech-03/（仓库名 `adminmrobo/ai-biz-insurtech-03` 为暂定 — 如需更改，请修改 build/kit.py 中的 CFG 和 code/common.py 中的 REPO_URL，然后重新构建）
- 第2部实战篇：https://adminmrobo.github.io/ai-biz-insurtech-04/

## 语言

| 语言 | 文件夹 | 状态 |
|---|---|---|
| 한국어 | `/` | 原文 |
| English · 中文 · 日本語 · O'zbekcha · Русский | `en/` `zh/` `ja/` `uz/` `ru/` | 待翻译 |

在页面右上角的语言框中选择。选择会记录在浏览器中（`it3_lang`），也可以在地址后加上 `?lang=xx`。

## 章节列表

| 章 | 文件 | 标题 | 类型 |
|---|---|---|---|
| 1 | `1_charges_question.html` | 对所有人都只给平均值：平均值的陷阱 | 讲解型 · 确认题 4 道 |
| 2 | `2_data_cleaning.html` | 不删除，要守住：重复 · 异常值 · 对数 | 方法型 · 确认题 3 道 |
| 3 | `3_five_models.html` | 五个模型，五条曲线 | 动画型 · 确认题 4 道 · 指南 |
| 4 | `4_margin_lab.html` | 余量与成本实验室 | 实验室型 · 确认题 3 道 · 实验任务 |
| 5 | `5_surrogate_tree.html` | 模仿最优模型的树 | 讲解型 · 确认题 4 道 |
| 6 | `6_quote_app.html` | 标准即报价：医疗费报价应用 | 整理型 · 确认题 4 道 · 指南 |

首页 `index.html` · 教师用答案 `answers.html`（#a1 … #a6）· 确认题共 22 道

## 文件夹

```
├── index.html · 1_… ~ 6_….html · answers.html · 404.html
├── assets/                   식구 그림(인슈어테크_01·02 와 같은 파일) · hero.webp(키 비주얼) · s{n}.webp(편 끝 장면 1440×800) · c{n}.webp(지도 카드, 장면 가운데 720×660)
├── code/                     정식 코드: common.py(1부·2부 같은 파일), f1.py ~ f6.py
│   └── easy/                 초보용 코드: e1.py ~ e6.py (def·for·if·lambda·들여쓰기 없음)
├── data/                     insurance.csv · split.csv · surrogate_tree.json
├── prompts/                  AI 튜터 프롬프트 ai_prompt_1.md ~ ai_prompt_6.md
├── README.md · LICENSE.md · .nojekyll
```

## 数据

- 原始来源：https://raw.githubusercontent.com/fintech-data/Revolution/main/data/insurance.csv
- `data/insurance.csv` 是上述文件的**原样复制**。md5 `d5364d06246fb4bfa4cc7d1ee89ebd0d`（与原文件相同）。1,338行 × 7列（age, sex, bmi, children, smoker, region, charges）。
- 代码（`common.load_raw`）按仓库内文件 → 仓库 raw 地址 → 原始来源地址的顺序读取。也可以通过环境变量 `INS_DATA` 指定路径。
- 清洗规则（`common.clean`）：只删除完全相同的一行（行号581）→ 1,337行。要预测的金额（charges）不做截断或修改。IQR之外的charges 139行、bmi 9行保持原样。无缺失值。
- **不做虚拟数据生成，也不做数据增强（合成行、行复制、给答案加噪声）。**
- 第1部划分：按 charges 十分位分层 80:20，`random_state=42` → 训练 1,069 / 测试 268（`data/split.csv`）。第2部验证：同样按十分位分层的 `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`。
- 基线（对所有人都预测训练均值 $13,250）：第1部测试 MAE $9,151 · R² −0.0001 · 高额前10% MAE $28,371。
- 复现：`cd code && python f1.py` …（在仓库根目录运行 `python code/f1.py` 也可以）

## 注意

本系列为教学说明，不构成投保、保费、理赔审核、投资或医疗方面的建议。数据为公开学习数据的原件，不代表任何真实保险公司当前的保费计算或审核标准。健康信息（吸烟、BMI）仅用于说明，不是医疗建议。在实际保费计算中，使用性别、地区、年龄等特征可能被监管规定禁止或限制。

---

<a id="ja"></a>

**[Tiếng Hàn](#ko)** · English · 中文 · 日本語 · O'zbekcha · Русский (sẽ dịch) · **Tiếng Việt**

---
<a id="ko"></a>
# AI(人工知能) x ビジネス #1 インシュアテック_03_回帰モデル

健康保険加入者1,337人の年齢・性別・BMI・子ども数・喫煙の有無・地域から1年の医療費(請求額)を当てる回帰モデルを作るインタラクティブ教材です。ボタンを押すだけでついて来られ、同じコードをGoogle Colabでそのまま実行できます。平均の落とし穴 → テールを守るデータ整理 → モデル5つの曲線 → 余裕分と費用 → 最良のモデルを規則表へ移す代理モデル → 見積もりアプリまでの6編です。前のシリーズ：インシュアテック_01 分類モデル · 02 分類モデル_実践。

- 文：文 · アン・サンソン ((株)M-Robo 代表)
- ライセンス：CC BY-NC 4.0(文・コード・図)。データは元の出典の条件に従います。
- 公開URL: https://adminmrobo.github.io/ai-biz-insurtech-03/ (リポジトリ名 `adminmrobo/ai-biz-insurtech-03` は仮称です。変更する場合は build/kit.py の CFG と code/common.py の REPO_URL を直してから、ビルドし直してください)
- 第2部 実戦編: https://adminmrobo.github.io/ai-biz-insurtech-04/

## 言語

| 言語 | フォルダ | 状態 |
|---|---|---|
| 한국어 | `/` | 原文 |
| English · 中文 · 日本語 · O'zbekcha · Русский | `en/` `zh/` `ja/` `uz/` `ru/` | 翻訳予定 |

ページ右上の言語ボックスで選びます。選択はブラウザに記憶され(`it3_lang`)、アドレスに `?lang=xx` を付けても切り替えられます。

## 編の一覧

| 編 | ファイル | タイトル | 種類 |
|---|---|---|---|
| 1 | `1_charges_question.html` | みんなに平均だけ: 平均の罠 | 解説型 · 確認問題 4 |
| 2 | `2_data_cleaning.html` | 捨てずに守る: 重複 · 外れ値 · 対数 | 方法型 · 確認問題 3 |
| 3 | `3_five_models.html` | モデル五つ、曲線五本 | アニメーション型 · 確認問題 4 · ガイドライン |
| 4 | `4_margin_lab.html` | 余裕分と費用ラボ | 実験室型 · 確認問題 3 · 実験課題 |
| 5 | `5_surrogate_tree.html` | 最強モデルをまねる木 | 解説型 · 確認問題 4 |
| 6 | `6_quote_app.html` | 基準書がそのまま見積もり: 医療費見積もりアプリ | 整理型 · 確認問題 4 · ガイドライン |

トップ画面 `index.html` · 教員用の解答 `answers.html` (#a1 … #a6) · 確認問題は全部で22問

## フォルダ

```
├── index.html · 1_… ~ 6_….html · answers.html · 404.html
├── assets/                   식구 그림(인슈어테크_01·02 와 같은 파일) · hero.webp(키 비주얼) · s{n}.webp(편 끝 장면 1440×800) · c{n}.webp(지도 카드, 장면 가운데 720×660)
├── code/                     정식 코드: common.py(1부·2부 같은 파일), f1.py ~ f6.py
│   └── easy/                 초보용 코드: e1.py ~ e6.py (def·for·if·lambda·들여쓰기 없음)
├── data/                     insurance.csv · split.csv · surrogate_tree.json
├── prompts/                  AI 튜터 프롬프트 ai_prompt_1.md ~ ai_prompt_6.md
├── README.md · LICENSE.md · .nojekyll
```

## データ

- 原典: https://raw.githubusercontent.com/fintech-data/Revolution/main/data/insurance.csv
- `data/insurance.csv` は上記ファイルを**そのままコピー**したものです。md5 `d5364d06246fb4bfa4cc7d1ee89ebd0d` (原典と同じ)。1,338行 × 7列(age, sex, bmi, children, smoker, region, charges)。
- コード(`common.load_raw`)は、リポジトリ内のファイル → リポジトリの raw アドレス → 原典アドレス の順に読みます。環境変数 `INS_DATA` でパスを指定することもできます。
- 整理規則(`common.clean`): 完全に同じ行1件(行番号581)だけを除く → 1,337行。予測する金額(charges)は切ったり直したりしない。IQR の外側にある charges 139行・bmi 9行はそのまま残す。欠損なし。
- **仮想データの生成・データ拡張(合成行・行の複製・正解へのノイズ付加)は行いません。**
- 第1部の分割: charges の10分位で層化した 80:20、`random_state=42` → 学習 1,069 / 検証 268 (`data/split.csv`)。第2部の検証: 同じ10分位で層化した `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`。
- 基準線(全員に学習平均 $13,250): 第1部の検証 MAE $9,151 · R² −0.0001 · 高額上位10% MAE $28,371。
- 再現: `cd code && python f1.py` … (リポジトリのルートで `python code/f1.py` でも可)

## 注意

このシリーズは教育用の説明です。保険への加入・保険料・保険金の審査・投資・医療について助言するものではありません。データは公開されている学習用データの原典で、実際の保険会社の現在の保険料算定や審査基準を示すものではありません。健康情報(喫煙・BMI)は説明用であり、医療上の助言ではありません。実際の保険料算定で性別・地域・年齢などの特性を使うことは、監督規定により禁止または制限されている場合があります。

---

<a id="uz"></a>

**[Koreyscha](#ko)** · English · 中文 · 日本語 · O'zbekcha · Русский (tarjima kutilmoqda)

---
<a id="ko"></a>
# AI(sun‘iy intellekt) x biznes #1 Insurtech_03_regressiya modeli

1 337 nafar sog‘liqni sug‘urtalash mijozining yoshi, jinsi, BMI, bolalar soni, chekish holati va hududi bo‘yicha 1 yillik tibbiy xarajatni (da’vo summasi) bashorat qiluvchi regressiya modelini yaratish bo‘yicha interaktiv qo‘llanma. Tugmalar bilan kuzatib boring; bir xil kodni Google Colab’da to‘g‘ridan-to‘g‘ri ishga tushiring. O‘rtacha qiymat tuzog‘i → quyruqni saqlaydigan ma’lumotlarni tozalash → beshta modelning egri chiziqlari → zaxira va xarajat → eng yaxshi modelni qoidalar jadvaliga ko‘chiruvchi surrogat model → narx hisoblash ilovasi — jami olti qism. Oldingi seriya: insurtech_01 tasniflash modeli · 02 tasniflash modeli_amaliyot.

- Matn: Ahn Sangsun (M-Robo kompaniyasi rahbari)
- Litsenziya: CC BY-NC 4.0 (matn · kod · rasm). Maʼlumot asl manba shartlariga bo‘ysunadi.
- Ommaviy manzil: https://adminmrobo.github.io/ai-biz-insurtech-03/ (`adminmrobo/ai-biz-insurtech-03` ombor nomi vaqtinchalik — oʻzgartirish uchun build/kit.py dagi CFG va code/common.py dagi REPO_URL ni tahrirlab, qayta yigʻing)
- 2-qism amaliy: https://adminmrobo.github.io/ai-biz-insurtech-04/

## Til

| Til | Papka | Holat |
|---|---|---|
| 한국어 | `/` | Asl |
| English · 中文 · 日本語 · O'zbekcha · Русский | `en/` `zh/` `ja/` `uz/` `ru/` | Tarjima rejalashtirilgan |

Sahifaning oʻng yuqori burchagidagi til oynasidan tanlanadi. Tanlov brauzerda saqlanadi (`it3_lang`), manzilga `?lang=xx` qoʻshsa ham boʻladi.

## Qismlar roʻyxati

| Qism | Fayllar | Sarlavha | Turi |
|---|---|---|---|
| 1 | `1_charges_question.html` | Hammaga faqat oʻrtacha qiymat: oʻrtacha qiymat tuzogi | Izohli tur · tekshiruv savollari 4 ta |
| 2 | `2_data_cleaning.html` | Oʻchirmay saqlang: takrorlar · chetga chiqqanlar · log | Usul turi · tekshiruv savollari 3 ta |
| 3 | `3_five_models.html` | Besh model, besh egri | Animatsiyali tur · tekshiruv savollari 4 ta · qoʻllanma |
| 4 | `4_margin_lab.html` | Zaxira va xarajat laboratoriyasi | Laboratoriya turi · tekshiruv savollari 3 ta · amaliy topshiriq |
| 5 | `5_surrogate_tree.html` | Eng yaxshi modelga taqlid qiluvchi daraxt | Izohli tur · tekshiruv savollari 4 ta |
| 6 | `6_quote_app.html` | Qogʻoz qoida narxlash: tibbiy xarajat narxlash ilovasi | Xulosa turi · tekshiruv savollari 4 ta · qoʻllanma |

Boshlangʻich sahifa `index.html` · oʻqituvchi uchun javoblar `answers.html` (#a1 … #a6) · tekshiruv savollari jami 22 ta

## Papka

```
├── index.html · 1_… ~ 6_….html · answers.html · 404.html
├── assets/                   식구 그림(인슈어테크_01·02 와 같은 파일) · hero.webp(키 비주얼) · s{n}.webp(편 끝 장면 1440×800) · c{n}.webp(지도 카드, 장면 가운데 720×660)
├── code/                     정식 코드: common.py(1부·2부 같은 파일), f1.py ~ f6.py
│   └── easy/                 초보용 코드: e1.py ~ e6.py (def·for·if·lambda·들여쓰기 없음)
├── data/                     insurance.csv · split.csv · surrogate_tree.json
├── prompts/                  AI 튜터 프롬프트 ai_prompt_1.md ~ ai_prompt_6.md
├── README.md · LICENSE.md · .nojekyll
```

## Maʼlumot

- Asl manba: https://raw.githubusercontent.com/fintech-data/Revolution/main/data/insurance.csv
- `data/insurance.csv` yuqoridagi faylning **aynan nusxasi**. md5 `d5364d06246fb4bfa4cc7d1ee89ebd0d` (asl nusxa bilan bir xil). 1 338 qator × 7 ustun (age, sex, bmi, children, smoker, region, charges).
- Kod (`common.load_raw`) avval ombordagi fayl, keyin ombor raw manzili, soʻngra asl manba manzilidan oʻqiydi. Yoʻlni `INS_DATA` muhit oʻzgaruvchisi orqali ham berish mumkin.
- Tozalash qoidasi (`common.clean`): faqat bitta to‘liq bir xil qator (qator raqami 581) olib tashlanadi → 1 337 qator. Maqsadli summa (charges) kesilmaydi va o‘zgartirilmaydi. IQR tashqarisidagi charges 139 qator va bmi 9 qator o‘z holicha qoldiriladi. Bo‘sh qiymatlar yo‘q.
- **Sun’iy maʼlumot yaratilmaydi · maʼlumot kengaytirilmaydi (sintetik qatorlar, qatorlarni takrorlash, javobga shovqin qoʻshish yoʻq).**
- 1-qism ajratish: charges boʻyicha 10 ta kvantil boʻyicha qatlamlangan 80:20, `random_state=42` → oʻquv 1 069 / sinov 268 (`data/split.csv`). 2-qism tekshiruv: xuddi shu 10 kvantil boʻyicha qatlamlangan `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`.
- Asosiy taqqoslash (hammaga oʻquv oʻrtachasi $13 250): 1-qism sinov MAE $9 151 · R² −0,0001 · yuqori 10% xarajat MAE $28 371.
- Qayta ishlab chiqarish: `cd code && python f1.py` … (ombor ildizidan `python code/f1.py` ham ishlaydi)

## Ogohlantirish

Bu seriya taʼlim uchun tushuntirishdir. Sugʻurtaga yozilish, sugʻurta toʻlovi, toʻlov hisoblash, sarmoya yoki tibbiyot boʻyicha maslahat emas. Maʼlumot ochiq oʻquv maʼlumotining asl nusxasi boʻlib, sugʻurta kompaniyasining hozirgi toʻlov yoki koʻrib chiqish mezonlarini bildirmaydi. Sogʻliq maʼlumoti (chekish, BMI) faqat tushuntirish uchun, tibbiy maslahat emas. Haqiqiy sugʻurta toʻlovini hisoblashda jins, hudud, yosh kabi xususiyatlardan foydalanish nazorat qoidalariga koʻra taqiqlangan yoki cheklangan boʻlishi mumkin.

---

<a id="ru"></a>

**[Tiếng Hàn](#ko)** · English · 中文 · 日本語 · O'zbekcha · Русский (sẽ dịch) · **Tiếng Việt**

---
<a id="ko"></a>
# AI (искусственный интеллект) x Бизнес #1 Страхование_03_регрессия

Интерактивный учебник по созданию регрессионной модели, которая предсказывает годовые медицинские расходы (сумму выставленных счетов) по возрасту, полу, ИМТ, числу детей, статусу курения и региону 1,337 держателей health-страховки. Достаточно нажимать кнопки, а тот же код можно запустить в Google Colab без изменений. Шесть выпусков: ловушка среднего → очистка данных, сохраняющая хвост → кривые пяти моделей → запас и затраты → суррогатная модель, переносящая лучшую модель в таблицу правил → приложение для оценки. Предыдущие серии: Инсуртех_01 Классификационная модель · 02 Классификационная модель_практика.

- Текст: Ан Сансун (генеральный директор M-Robo)
- Лицензия: CC BY-NC 4.0 (текст, код, рисунки). Данные соответствуют условиям исходного источника.
- Публичный адрес: https://adminmrobo.github.io/ai-biz-insurtech-03/ (имя репозитория `adminmrobo/ai-biz-insurtech-03` — рабочее; чтобы поменять, исправьте CFG в build/kit.py и REPO_URL в code/common.py и пересоберите)
- Часть 2, практическая: https://adminmrobo.github.io/ai-biz-insurtech-04/

## Язык

| Язык | Папка | Статус |
|---|---|---|
| 한국어 | `/` | Оригинал |
| English · 中文 · 日本語 · O'zbekcha · Русский | `en/` `zh/` `ja/` `uz/` `ru/` | Перевод запланирован |

Язык выбирается в поле в правом верхнем углу страницы. Выбор запоминается в браузере (`it3_lang`), а также можно добавить к адресу `?lang=xx`.

## Список выпусков

| Выпуск | Файлы | Название | Тип |
|---|---|---|---|
| 1 | `1_charges_question.html` | Среднее для всех: ловушка среднего | Объяснение · 4 проверочных вопроса |
| 2 | `2_data_cleaning.html` | Не удалять, а сохранить: дубликаты · выбросы · логарифм | Метод · 3 проверочных вопроса |
| 3 | `3_five_models.html` | Пять моделей, пять кривых | Анимация · 4 проверочных вопроса · рекомендации |
| 4 | `4_margin_lab.html` | Лаборатория запаса и стоимости | Лабораторная · 3 проверочных вопроса · задание |
| 5 | `5_surrogate_tree.html` | Дерево, которое подражает лучшей модели | Объяснение · 4 проверочных вопроса |
| 6 | `6_quote_app.html` | Стандарт — это и есть смета: приложение оценки медрасходов | Обзор · 4 проверочных вопроса · рекомендации |

Стартовая страница `index.html` · ответы для преподавателя `answers.html` (#a1 … #a6) · всего 22 проверочных вопроса

## Папка

```
├── index.html · 1_… ~ 6_….html · answers.html · 404.html
├── assets/                   식구 그림(인슈어테크_01·02 와 같은 파일) · hero.webp(키 비주얼) · s{n}.webp(편 끝 장면 1440×800) · c{n}.webp(지도 카드, 장면 가운데 720×660)
├── code/                     정식 코드: common.py(1부·2부 같은 파일), f1.py ~ f6.py
│   └── easy/                 초보용 코드: e1.py ~ e6.py (def·for·if·lambda·들여쓰기 없음)
├── data/                     insurance.csv · split.csv · surrogate_tree.json
├── prompts/                  AI 튜터 프롬프트 ai_prompt_1.md ~ ai_prompt_6.md
├── README.md · LICENSE.md · .nojekyll
```

## данные

- Первоисточник: https://raw.githubusercontent.com/fintech-data/Revolution/main/data/insurance.csv
- `data/insurance.csv` — **точная копия** указанного файла. md5 `d5364d06246fb4bfa4cc7d1ee89ebd0d` (совпадает с оригиналом). 1 338 строк × 7 столбцов (age, sex, bmi, children, smoker, region, charges).
- Код (`common.load_raw`) читает файл в таком порядке: файл в репозитории → raw-адрес репозитория → адрес первоисточника. Путь можно задать переменной окружения `INS_DATA`.
- Правило очистки (`common.clean`): удаляется одна полностью совпадающая строка (номер строки 581) → 1 337 строк. Целевое значение (charges) не обрезается и не исправляется. 139 строк charges и 9 строк bmi вне IQR оставляются как есть. Пропусков нет.
- **Синтетические данные, аугментацию (искусственные строки, копирование строк, шум в ответах) мы не делаем.**
- Часть 1, разбиение: стратифицированное 80:20 по 10 децилям charges, `random_state=42` → обучение 1 069 / проверка 268 (`data/split.csv`). Часть 2, валидация: `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` по тем же децилям.
- Базовая линия (всем — среднее обучающей выборки, $13 250): в части 1 на проверке MAE $9 151 · R² −0,0001 · MAE для верхних 10% дорогих случаев $28 371.
- Воспроизведение: `cd code && python f1.py` … (можно и из корня репозитория: `python code/f1.py`)

## Важно

Эта серия — учебные объяснения. Это не совет по страхованию, страховым премиям, рассмотрению страховых выплат, инвестициям или медицине. Данные — открытый учебный набор и не отражают действующие тарифы или правила андеррайтинга какой-либо страховой компании. Данные о здоровье (курение, ИМТ) приведены для объяснения и не являются медицинской рекомендацией. При реальном расчёте страховых премий использование таких признаков, как пол, регион или возраст, может быть запрещено или ограничено нормами регулятора.

---

<a id="vi"></a>

**[Tiếng Hàn](#ko)** · English · 中文 · 日本語 · O'zbekcha · Русский (sẽ dịch) · **Tiếng Việt**

---
<a id="ko"></a>
# AI (Trí tuệ nhân tạo) x Kinh doanh #1 Insurtech_03_Mô hình hồi quy

Sách tương tác xây mô hình hồi quy dự đoán chi phí y tế 1 năm (số tiền yêu cầu bồi thường) từ tuổi, giới tính, BMI, số con, hút thuốc và khu vực của 1.337 người có bảo hiểm y tế. Có thể bấm nút để làm theo, và chạy cùng mã trên Google Colab. Gồm sáu tập: cái bẫy của trung bình → xử lý dữ liệu giữ lại phần đuôi → đường cong của năm mô hình → phần dự phòng và chi phí → mô hình thay thế chuyển mô hình tốt nhất thành bảng quy tắc → ứng dụng báo giá. Chuỗi trước: Insurtech_01 mô hình phân loại · 02 phân loại thực hành.

- Bài viết: Ahn Sangsun (Giám đốc điều hành M-Robo)
- Giấy phép: CC BY-NC 4.0 (bài viết, mã, hình). Dữ liệu tuân theo điều kiện của nguồn gốc.
- Địa chỉ công khai: https://adminmrobo.github.io/ai-biz-insurtech-03/ (tên kho `adminmrobo/ai-biz-insurtech-03` chỉ là tạm — muốn đổi thì sửa CFG trong build/kit.py và REPO_URL trong code/common.py, rồi build lại)
- Phần 2 bản thực hành: https://adminmrobo.github.io/ai-biz-insurtech-04/

## Ngôn ngữ

| Ngôn ngữ | Thư mục | Trạng thái |
|---|---|---|
| 한국어 | `/` | Bản gốc |
| English · 中文 · 日本語 · O'zbekcha · Русский | `en/` `zh/` `ja/` `uz/` `ru/` | Dự kiến dịch |

Chọn ở ô ngôn ngữ phía trên bên phải trang. Lựa chọn được ghi nhớ trên trình duyệt (`it3_lang`), hoặc có thể thêm `?lang=xx` vào địa chỉ.

## Danh sách chương

| Chương | Tệp | Tiêu đề | Loại |
|---|---|---|---|
| 1 | `1_charges_question.html` | Chỉ trung bình cho mọi người: Cạm bẫy của trung bình | Giải thích · 4 câu kiểm tra |
| 2 | `2_data_cleaning.html` | Đừng xóa, hãy giữ: trùng lặp · ngoại lệ · log | Thực hành · 3 câu kiểm tra |
| 3 | `3_five_models.html` | Năm mô hình, năm đường cong | Dạng hoạt hình · 4 câu kiểm tra · hướng dẫn |
| 4 | `4_margin_lab.html` | Phòng thí nghiệm dự phòng và chi phí | Dạng phòng thí nghiệm · 3 câu kiểm tra · bài thí nghiệm |
| 5 | `5_surrogate_tree.html` | Cây bắt chước mô hình tốt nhất | Giải thích · 4 câu kiểm tra |
| 6 | `6_quote_app.html` | Bảng tiêu chuẩn chính là báo giá: ứng dụng báo giá chi phí y tế | Dạng tổng kết · 4 câu kiểm tra · hướng dẫn |

Trang đầu `index.html` · đáp án cho giảng viên `answers.html` (#a1 … #a6) · tổng cộng 22 câu kiểm tra.

## Thư mục

```
├── index.html · 1_… ~ 6_….html · answers.html · 404.html
├── assets/                   식구 그림(인슈어테크_01·02 와 같은 파일) · hero.webp(키 비주얼) · s{n}.webp(편 끝 장면 1440×800) · c{n}.webp(지도 카드, 장면 가운데 720×660)
├── code/                     정식 코드: common.py(1부·2부 같은 파일), f1.py ~ f6.py
│   └── easy/                 초보용 코드: e1.py ~ e6.py (def·for·if·lambda·들여쓰기 없음)
├── data/                     insurance.csv · split.csv · surrogate_tree.json
├── prompts/                  AI 튜터 프롬프트 ai_prompt_1.md ~ ai_prompt_6.md
├── README.md · LICENSE.md · .nojekyll
```

## Dữ liệu

- Nguồn gốc: https://raw.githubusercontent.com/fintech-data/Revolution/main/data/insurance.csv
- `data/insurance.csv` là bản **sao y nguyên** của tệp trên. md5 `d5364d06246fb4bfa4cc7d1ee89ebd0d` (giống bản gốc). 1.338 dòng × 7 cột (age, sex, bmi, children, smoker, region, charges).
- Mã (`common.load_raw`) đọc theo thứ tự: tệp trong kho → địa chỉ raw của kho → địa chỉ nguồn gốc. Cũng có thể truyền đường dẫn qua biến môi trường `INS_DATA`.
- Quy tắc làm sạch (`common.clean`): chỉ bỏ 1 dòng trùng hoàn toàn (số dòng 581) → còn 1.337 dòng. Số tiền cần dự đoán (charges) không bị cắt hay sửa. 139 dòng charges và 9 dòng bmi nằm ngoài IQR được giữ nguyên. Không có giá trị thiếu.
- **Không tạo dữ liệu giả · không tăng cường dữ liệu (dòng tổng hợp · nhân đôi dòng · thêm nhiễu vào đáp án).**
- Phần 1, chia: chia tầng theo thập phân vị charges 80:20, `random_state=42` → học 1,069 / kiểm tra 268 (`data/split.csv`). Phần 2, kiểm định: `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` chia tầng theo cùng thập phân vị.
- Đường cơ sở (mức trung bình học $13,250 cho tất cả mọi người): Phần 1, MAE kiểm tra $9,151 · R² −0.0001 · MAE top 10% chi phí cao $28,371.
- Tái lập: `cd code && python f1.py` … (cũng có thể chạy `python code/f1.py` từ thư mục gốc của kho).

## Lưu ý

Chuỗi bài này là phần giải thích phục vụ học tập. Không phải tư vấn mua bảo hiểm, phí bảo hiểm, thẩm định bồi thường, đầu tư hay y tế. Dữ liệu là bản gốc của bộ dữ liệu học tập công khai, không phản ánh biểu phí hay tiêu chuẩn thẩm định hiện hành của bất kỳ công ty bảo hiểm thực tế nào. Thông tin sức khỏe (hút thuốc · BMI) chỉ dùng để minh họa, không phải tư vấn y tế. Trong định phí bảo hiểm thực tế, việc sử dụng các đặc điểm như giới tính, khu vực, tuổi có thể bị cấm hoặc hạn chế theo quy định giám sát.
