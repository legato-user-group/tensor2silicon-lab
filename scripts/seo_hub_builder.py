#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SEO / AEO / Syndication Hub Builder for Tensor2Silicon WebBook:
1. docs/intro/glossary.md  — 42-term Korean/English AI Compiler & GPU Kernel Technical Glossary
2. docs/intro/faq.md       — Role-based Reading Roadmaps & 14 High-Intent Developer FAQs (FAQPage Schema)
3. docs/404.md             — Helpful Korean 404 Navigation Hub
4. docs/public/llms.txt & llms-full.txt — AI Answer Engine (ChatGPT, Perplexity, Claude, Gemini) Discovery Files
5. docs/public/feed.xml    — RSS 2.0 XML Syndication Feed (Naver Yeti & Developer Aggregators)
6. docs/public/robots.txt  — Search & AI Crawler Policy
"""

from datetime import datetime, timezone
import html
import json
import re
from pathlib import Path

SITE_URL = "https://legato-user-group.github.io/tensor2silicon-lab"

GLOSSARY_SECTIONS = [
    {
        "section": "1. 실행 스택 & 컴파일러 프레임워크 (Execution Stacks)",
        "terms": [
            {
                "term": "AI 실행 스택 5대 계층 (5-Layer AI Execution Stack)",
                "en": "Model → Graph/IR → Compiler → Runtime → Silicon",
                "def": "텐서 수식 한 줄이 실제 가속기 하드웨어에서 실행되기까지 거치는 다섯 단계(① 모델·텐서 연산, ② 계산 그래프·IR, ③ 컴파일러 최적화, ④ 비동기 런타임, ⑤ 온칩 메모리·실리콘 유닛)를 일컫습니다. 성능 병목이 어느 계층에서 발생하는지 분리 진단하는 핵심 기준점입니다.",
                "links": [("[⚡ Ch.01 압축](../ch01/guide)", "[📘 Ch.01 본문](../ch01/)")],
            },
            {
                "term": "Eager 실행 vs 그래프 컴파일 (Eager Mode vs Graph Compilation)",
                "en": "Define-by-Run vs Ahead/Just-In-Time Graph Capture",
                "def": "Eager 모드는 Python 인터프리터가 연산을 만날 때마다 개별 커널을 즉시 호출해 디버깅이 쉽지만 중간 텐서의 HBM 왕복과 런치 오버헤드가 누적됩니다. 반면 그래프 컴파일(`torch.compile`, `jax.jit`)은 전체 연산 흐름을 IR로 먼저 포착해 연산자 결합(Fusion)과 메모리 재배치를 수행합니다.",
                "links": [("[⚡ Ch.01 압축](../ch01/guide)", "[📘 Ch.01 본문](../ch01/)")],
            },
            {
                "term": "TorchDynamo & AOTAutograd",
                "en": "PyTorch 2.0 Bytecode Capture & Ahead-of-Time Autograd",
                "def": "`torch.compile`의 프론트엔드로, TorchDynamo가 CPython 프레임 평가 시점에 바이트코드를 분석해 FX 그래프를 추출하고 지원 불가 구문에서는 Graph Break를 일으킵니다. 이어 AOTAutograd가 순전파와 역전파 그래프를 미리 추적해 저수준 기본 연산(PrimTorch/ATen)으로 분해합니다.",
                "links": [("[⚡ Ch.01 압축](../ch01/guide)", "[📘 Ch.01 본문](../ch01/)")],
            },
            {
                "term": "TorchInductor",
                "en": "PyTorch 2.0 Default Compiler Backend",
                "def": "PyTorch 2.0의 기본 컴파일러 백엔드로, 분해된 ATen/Prim IR 위에서 루프 수준 스케줄링과 커널 퓨전을 수행한 뒤 GPU 타겟에서는 고성능 **Triton** 커널을, CPU 타겟에서는 C++/OpenMP 코드를 자동 생성합니다.",
                "links": [("[⚡ Ch.01 압축](../ch01/guide)", "[📘 Ch.01 본문](../ch01/)")],
            },
            {
                "term": "OpenXLA & StableHLO",
                "en": "Accelerated Linear Algebra & Portable High-Level Operations IR",
                "def": "JAX·TensorFlow·PyTorch/XLA가 공유하는 개방형 ML 컴파일러 생태계입니다. 프레임워크의 연산 그래프를 버전 호환성이 보장되는 `StableHLO` IR로 직렬화한 뒤, XLA 컴파일러가 타겟 GPU·TPU에 맞춘 타일링·퓨전·버퍼 할당 바이너리를 생성합니다.",
                "links": [("[⚡ Ch.01 압축](../ch01/guide)", "[📘 Ch.01 본문](../ch01/)")],
            },
            {
                "term": "Modular MAX & Mojo",
                "en": "MLIR-Native Execution Engine & Systems Programming Language",
                "def": "처음부터 다단계 중간 표현(**MLIR**) 위에서 설계된 통합 추론·컴파일 스택과 시스템 프로그래밍 언어입니다. Python 문법 호환성을 유지하면서도 컴파일 타임 메타프로그래밍과 SIMD·타일 제어를 단일 언어(`Mojo`) 안에서 직접 기술합니다.",
                "links": [("[⚡ Ch.01 압축](../ch01/guide)", "[📘 Ch.01 본문](../ch01/)")],
            },
            {
                "term": "Epilogue Fusion (에필로그 결합)",
                "en": "GEMM + Bias + Activation Single-Kernel Fusion",
                "def": "`Y = ReLU(X @ W + b)`처럼 대규모 행렬곱(GEMM) 직후에 뒤따르는 편향 덧셈·활성화 함수를 별도 커널로 분리하지 않고, 누산기 레지스터에 결과가 살아 있을 때 바로 계산해 최종 결과만 HBM에 한 번 기록하는 핵심 최적화입니다.",
                "links": [("[⚡ Ch.01 압축](../ch01/guide)", "[📘 Ch.02 본문](../ch02/)")],
            },
            {
                "term": "비동기 디스패치 & 스트림 (Asynchronous Dispatch & Stream)",
                "en": "Host-Device Queueing & Synchronization",
                "def": "CPU(호스트)가 GPU(디바이스) 작업 큐(Stream)에 커널 실행 명령만 등록하고 완료를 기다리지 않은 채 즉시 다음 Python 줄로 넘어가는 실행 방식입니다. 따라서 GPU 커널 시간을 정확히 측정하려면 반드시 `torch.cuda.synchronize()` 또는 디바이스 이벤트 타이머를 사용해야 합니다.",
                "links": [("[⚡ Ch.01 압축](../ch01/guide)", "[⚡ Ch.05 압축](../ch05/guide)")],
            },
            {
                "term": "Legato IR",
                "en": "Open Low-Level Intermediate Representation for Heterogeneous xPUs",
                "def": "이기종 국산 AI 반도체(NPU)와 GPU 생태계 파편화를 줄이기 위해 연구·개발 중인 개방형 저수준 중간 표현(IR) 체계로, 상위 컴파일러 스택과 다양한 실리콘 백엔드 사이의 공통 최적화 계층을 지향합니다.",
                "links": [("[📖 책 소개](./overview)", "[📘 Ch.01 본문](../ch01/)")],
            },
        ],
    },
    {
        "section": "2. 커널 실행 시간 & 메모리 계층 (Memory Hierarchy & Bottlenecks)",
        "terms": [
            {
                "term": "FLOPs (부동소수점 연산 수) vs FLOP/s (초당 연산 처리율)",
                "en": "Floating-Point Operations vs Operations Per Second",
                "def": "`FLOPs`(소문자 s)는 특정 워크로드가 수행해야 하는 **총 연산 횟수(일감의 양)**이고, `TFLOP/s`(또는 TFLOPS)는 하드웨어가 1초에 처리할 수 있는 **연산 속도**입니다. $M \\times K$와 $K \\times N$ 행렬곱의 총 연산량은 곱셈과 덧셈을 합쳐 $F = 2MNK$ FLOPs입니다.",
                "links": [("[⚡ Ch.02 압축](../ch02/guide)", "[📘 Ch.02 본문](../ch02/)")],
            },
            {
                "term": "메모리 이동량 Q (HBM Data Traffic)",
                "en": "Bytes Read + Bytes Written across Off-Chip Memory",
                "def": "커널 실행 중 오프칩 메모리(HBM/GDDR)에서 읽어온 바이트 수와 기록한 바이트 수의 총합($Q = Q_{\\text{read}} + Q_{\\text{write}}$)입니다. 원소 수가 같더라도 `FP32`(4B), `FP16`/`BF16`(2B), `INT8`(1B) 등 데이터 타입(`dtype`) 크기에 비례해 달라집니다.",
                "links": [("[⚡ Ch.02 압축](../ch02/guide)", "[📘 Ch.02 본문](../ch02/)")],
            },
            {
                "term": "Compute-Bound (연산 병목) vs Memory-Bound (메모리 병목)",
                "en": "Compute-Limited vs Bandwidth-Limited Execution",
                "def": "연산 시간($t_{\\text{comp}} = F / P_{\\text{peak}}$)이 데이터 이동 시간($t_{\\text{mem}} = Q / \\text{BW}$)보다 길면 **Compute-Bound**, 반대이면 **Memory-Bound**입니다. Vector Add·ReLU·LayerNorm·Softmax·LLM Decode는 대표적인 Memory-Bound 연산이며, 대규모 행렬곱(GEMM)은 타일링을 통해 Compute-Bound 영역에 도달합니다.",
                "links": [("[⚡ Ch.02 압축](../ch02/guide)", "[📘 Ch.02 본문](../ch02/)")],
            },
            {
                "term": "HBM (고대역폭 메모리) vs 온칩 SRAM (Shared Memory / VMEM)",
                "en": "Off-Chip 1T1C Stacked DRAM vs On-Chip 6T SRAM",
                "def": "HBM은 커패시터 기반(1T1C) 적층 DRAM으로 수십~수백 GB 용량을 제공하지만 연산 유닛과 멀고 대역폭이 수 TB/s 수준입니다. 반면 칩 내부 SRAM(GPU Shared Memory/Register, TPU VMEM)은 6-트랜지스터(6T) 구조로 용량은 수십 MB 이하로 작지만 수십 TB/s 이상의 초고속 접근을 제공합니다.",
                "links": [("[⚡ Ch.02 압축](../ch02/guide)", "[🧑‍🔬 박준 물리구조 해부](../ch02/researchers/junpark)")],
            },
            {
                "term": "Kernel Fusion (커널 결합 / 연산자 퓨전)",
                "en": "Multi-Operator Single-Kernel Execution",
                "def": "연속된 여러 연산을 하나의 커널로 묶어, 앞 연산의 출력 텐서를 HBM에 저장하지 않고 온칩 레지스터·SRAM 위에서 바로 다음 연산의 입력으로 소비하는 기법입니다. 총 FLOPs는 그대로여도 HBM 왕복 바이트($Q$)와 커널 런치 횟수를 극적으로 줄여 Memory-Bound 구간에서 수 배의 가속을 만듭니다.",
                "links": [("[⚡ Ch.02 압축](../ch02/guide)", "[⚡ Ch.05 압축](../ch05/guide)")],
            },
            {
                "term": "Kernel Launch Overhead (커널 런치 오버헤드)",
                "en": "Fixed Per-Kernel Dispatch Latency",
                "def": "커널 하나를 디바이스에 시작할 때마다 발생하는 수 마이크로초($\\mu\\text{s}$) 내외의 고정 지연 시간입니다. 작은 텐서에 수십 개의 자잘한 커널을 실행하면 실제 연산·메모리 시간보다 런치 오버헤드가 전체 실행 시간을 지배하게 됩니다.",
                "links": [("[⚡ Ch.02 압축](../ch02/guide)", "[📘 Ch.02 본문](../ch02/)")],
            },
            {
                "term": "실효 대역폭 (Effective Memory Bandwidth)",
                "en": "Achieved Useful Bytes / Measured Kernel Time",
                "def": "알고리즘상 꼭 필요한 최소 HBM 읽기·쓰기 바이트 수($Q_{\\text{min}}$)를 실측 커널 시간($t_{\\text{measured}}$)으로 나눈 값($\\text{BW}_{\\text{eff}} = Q_{\\text{min}} / t$)입니다. 하드웨어 피크 대역폭 대비 몇 %를 달성했는지 평가하는 Memory-Bound 커널의 핵심 성적표입니다.",
                "links": [("[⚡ Ch.05 압축](../ch05/guide)", "[📘 Ch.05 본문](../ch05/)")],
            },
            {
                "term": "CUDA Graph (그래프 기반 런치 오버헤드 제거)",
                "en": "Static Kernel Sequence Capture & Single-Launch Replay",
                "def": "수십~수백 개의 작은 커널 호출 순서를 미리 하나의 실행 그래프로 녹화(Capture)해 두었다가, 추론 시 CPU 디스패치 한 번으로 전체 시퀀스를 재생(Replay)함으로써 Python 및 드라이버 런치 오버헤드를 제거하는 런타임 기법입니다.",
                "links": [("[⚡ Ch.01 압축](../ch01/guide)", "[⚡ Ch.02 압축](../ch02/guide)")],
            },
        ],
    },
    {
        "section": "3. Roofline 모델 & 타일링 최적화 (Roofline & Tiling)",
        "terms": [
            {
                "term": "산술 강도 (Arithmetic Intensity, I = F / Q)",
                "en": "FLOPs per Byte Transferred from HBM",
                "def": "오프칩 메모리(HBM)에서 데이터 1 Byte를 옮길 때마다 수행하는 부동소수점 연산 수($I = F / Q$, 단위: `FLOP/Byte`)입니다. 데이터 재사용이 많을수록 분모 $Q$가 줄어들어 산술 강도 $I$가 높아집니다.",
                "links": [("[⚡ Ch.03 압축](../ch03/guide)", "[📘 Ch.03 본문](../ch03/)")],
            },
            {
                "term": "하드웨어 분기점 (Ridge Point, I*)",
                "en": "Peak Compute / Peak Memory Bandwidth",
                "def": "가속기의 피크 연산 성능($P_{\\text{peak}}$)을 피크 메모리 대역폭($\\text{BW}_{\\text{peak}}$)으로 나눈 비율($I^* = P_{\\text{peak}} / \\text{BW}_{\\text{peak}}$)입니다. 예컨대 NVIDIA A100 FP16 Tensor Core(`312 TFLOP/s`, `2.0 TB/s`)의 분기점은 약 `156 FLOP/Byte`이며, 커널의 산술 강도가 $I < I^*$이면 Memory-Bound, $I > I^*$이면 Compute-Bound가 됩니다.",
                "links": [("[⚡ Ch.03 압축](../ch03/guide)", "[📘 Ch.03 본문](../ch03/)")],
            },
            {
                "term": "Roofline 성능 상한 모델 (Roofline Performance Model)",
                "en": "P_attainable = min(P_peak, I × BW_peak)",
                "def": "가로축에 산술 강도($I$), 세로축에 달성 가능 성능($P$)을 놓아 대각선 메모리 지붕($I \\times \\text{BW}_{\\text{peak}}$)과 수평 연산 지붕($P_{\\text{peak}}$) 중 더 낮은 값으로 하드웨어 이론 상한을 시각화하는 모델입니다.",
                "links": [("[⚡ Ch.03 압축](../ch03/guide)", "[📘 Ch.03 본문](../ch03/)")],
            },
            {
                "term": "2D Block Tiling (2차원 블록 타일링)",
                "en": "Output-Stationary / Tile-Based Matrix Multiplication",
                "def": "출력 행렬 $C$를 $B_M \\times B_N$ 타일로 나누고, 필요한 $A$($B_M \\times B_K$)와 $B$($B_K \\times B_N$) 조각을 온칩 SRAM(Shared Memory)에 불러와 타일 내부 원소들이 수십~수백 번 공유 재사용하게 만드는 핵심 기법입니다. 정사각 타일 크기 $T$를 쓰면 HBM 읽기량이 약 $1/T$로 줄어들어 산술 강도가 $T$배 상승합니다.",
                "links": [("[⚡ Ch.03 압축](../ch03/guide)", "[⚡ Ch.06 압축](../ch06/guide)")],
            },
            {
                "term": "온칩 용량 제약과 점유율 역설 (SRAM Capacity & Occupancy Trade-off)",
                "en": "Shared Memory / Register Limit vs Active Warps per SM",
                "def": "타일 크기($B_M, B_N, B_K$)와 파이프라인 단계(`num_stages`)를 무작정 키우면 블록당 요구하는 Shared Memory나 레지스터가 SM 한도를 초과해 컴파일이 실패(`OutOfResources`)하거나, 동시에 상주 가능한 블록 수(Occupancy)가 급감해 지연 은닉 능력이 떨어지는 현상입니다.",
                "links": [("[⚡ Ch.03 압축](../ch03/guide)", "[⚡ Ch.06 압축](../ch06/guide)")],
            },
            {
                "term": "SM 워프 점유율 (Warp Occupancy)",
                "en": "Active Warps / Maximum Supported Warps per SM",
                "def": "하나의 SM이 하드웨어적으로 동시에 유지할 수 있는 최대 워프 수 대비 현재 활성화된 워프 비율입니다. 메모리 지연 은닉에 도움을 주지만, 점유율 100%가 항상 최고 성능을 뜻하지는 않으며 레지스터·타일 재사용률과의 균형이 더 중요합니다.",
                "links": [("[⚡ Ch.03 압축](../ch03/guide)", "[⚡ Ch.06 압축](../ch06/guide)")],
            },
            {
                "term": "FlashAttention (IO-Aware 타일링 어텐션)",
                "en": "Tiled Online-Softmax Attention Avoiding O(N^2) HBM Materialization",
                "def": "거대한 $N \\times N$ 어텐션 점수 행렬을 HBM에 한 번도 기록하지 않고, $Q, K, V$ 블록을 온칩 SRAM에 타일 단위로 불러와 Online Softmax 보정식과 행렬곱을 단일 융합 커널 안에서 끝내는 대표적인 Roofline·타일링 응용 알고리즘입니다.",
                "links": [("[⚡ Ch.03 압축](../ch03/guide)", "[⚡ Ch.05 압축](../ch05/guide)")],
            },
        ],
    },
    {
        "section": "4. xPU 아키텍처 비교 & LLM 추론 병목 (xPU & LLM Serving)",
        "terms": [
            {
                "term": "SIMT (Single Instruction, Multiple Threads)",
                "en": "GPU Streaming Multiprocessor Execution Model",
                "def": "NVIDIA·AMD GPU의 실행 방식으로, 32개(또는 64개) 스레드를 하나의 **워프(Warp)**로 묶어 동일 명령어를 실행하되 각 스레드가 독립된 레지스터와 주소를 가집니다. 워프 스케줄러가 수십 개 워프를 사이클마다 전환해 메모리 지연을 감춥니다.",
                "links": [("[⚡ Ch.04 압축](../ch04/guide)", "[📘 Ch.04 본문](../ch04/)")],
            },
            {
                "term": "Systolic Array (시스톨릭 어레이, MXU)",
                "en": "2D Spatial MAC Pipeline in Google TPU & NPUs",
                "def": "Google TPU의 행렬 곱셈 유닛(MXU)과 다수 NPU가 채택한 2차원 격자 연산기입니다. 중간 결과를 매번 레지스터나 캐시에 쓰지 않고 인접 연산기(PE)로 심장 박동처럼 직접 흘려보내, 정형 대규모 행렬곱에서 제어 오버헤드와 전력 소모를 대폭 줄입니다.",
                "links": [("[⚡ Ch.04 압축](../ch04/guide)", "[📘 Ch.04 본문](../ch04/)")],
            },
            {
                "term": "NPU / LPU (특화 신경망·언어 추론 가속기)",
                "en": "Domain-Specific Neural / Language Processing Unit",
                "def": "범용 스레드 제어와 하드웨어 캐시 일관성 회로를 덜어내는 대신 대용량 온칩 SRAM과 컴파일러 정적 스케줄링(DMA + 타일 파이프라인)에 집중한 도메인 특화 가속기입니다. 워크로드 형상이 하드웨어 데이터플로우와 맞을 때 뛰어난 전성비와 예측 가능한 지연 시간을 보입니다.",
                "links": [("[⚡ Ch.04 압축](../ch04/guide)", "[📘 Ch.04 본문](../ch04/)")],
            },
            {
                "term": "2:4 Sparsity 스펙시트 함정 (Dense vs Sparse Peak TFLOPS)",
                "en": "Structured Sparsity Spec Sheet Pitfall",
                "def": "벤더 홍보 자료에 기재된 피크 연산 수치에 `with 2:4 Sparsity` 각주가 붙어 있다면, 일반 밀집(Dense) 모델을 돌릴 때의 실제 이론 상한은 그 **절반(1/2)**입니다. 가속기를 공정하게 비교할 때는 반드시 동일 정밀도(`Dense BF16/FP16` 등)로 정규화해야 합니다.",
                "links": [("[⚡ Ch.04 압축](../ch04/guide)", "[📘 Ch.04 본문](../ch04/)")],
            },
            {
                "term": "LLM Prefill (TTFT) vs Decode (TPOT)",
                "en": "Time-To-First-Token (Compute-Bound) vs Time-Per-Output-Token (Memory-Bound)",
                "def": "LLM 추론에서 입력 프롬프트 토큰 전체를 한 번에 행렬-행렬 곱(GEMM)으로 처리하는 **Prefill** 단계는 산술 강도가 높아 **Compute-Bound**이며 첫 토큰 지연(`TTFT`)을 좌우합니다. 반면 토큰을 하나씩 생성하며 거대한 가중치와 KV Cache를 매 스텝 읽어야 하는 **Decode** 단계는 산술 강도가 극도로 낮아 **HBM 대역폭(Memory-Bound)**이 생성 속도(`TPOT`)를 결정합니다.",
                "links": [("[⚡ Ch.04 압축](../ch04/guide)", "[📘 Ch.04 본문](../ch04/)")],
            },
            {
                "term": "KV Cache & Memory Wall",
                "en": "Autoregressive Attention Key-Value Tensor Footprint",
                "def": "자기회귀 디코딩 중 이전 토큰들의 Key·Value 텐서를 재계산하지 않기 위해 HBM에 저장해 두는 캐시입니다. 컨텍스트 길이와 배치 크기가 커질수록 KV Cache 용량과 읽기 트래픽이 폭증하여 가속기 메모리 용량·대역폭 한계(Memory Wall)의 주원인이 됩니다.",
                "links": [("[⚡ Ch.04 압축](../ch04/guide)", "[📘 Ch.04 본문](../ch04/)")],
            },
            {
                "term": "양자화 (FP8 · INT8 · Weight-Only W4A16)",
                "en": "Precision Reduction for Compute & Memory-Bandwidth Acceleration",
                "def": "가중치와 활성화를 `FP8`/`INT8`로 낮추면 저정밀도 Tensor Core를 활용해 **Prefill(연산 병목)** 처리량까지 2배 이상 높일 수 있고, 가중치만 4비트로 압축하는 `W4A16`은 HBM 가중치 읽기량($Q$)을 1/4로 줄여 **Decode(대역폭 병목)** 속도를 크게 끌어올립니다.",
                "links": [("[⚡ Ch.02 압축](../ch02/guide)", "[⚡ Ch.04 압축](../ch04/guide)")],
            },
        ],
    },
    {
        "section": "5. Triton 커널 프로그래밍 & 다단계 컴파일러 IR (Triton & MLIR)",
        "terms": [
            {
                "term": "Triton 블록 프로그래밍 모델 (SPMD Block-Level DSL)",
                "en": "Single Program, Multiple Data on Tile Blocks (@triton.jit)",
                "def": "개별 스레드 인덱스(`threadIdx.x`)를 직접 다루는 CUDA C++와 달리, 프로그래머는 데이터 블록(타일) 단위의 포인터 배열과 연산만 Python(`@triton.jit`)으로 기술하고 블록 내부의 워프 분할·메모리 병합·Shared Memory 배치는 컴파일러에 맡기는 생산적 커널 개발 모델입니다.",
                "links": [("[⚡ Ch.05 압축](../ch05/guide)", "[📘 Ch.05 본문](../ch05/)")],
            },
            {
                "term": "tl.program_id · tl.arange · 경계 마스킹 (Boundary Masking)",
                "en": "Block Offset Calculation & Out-of-Bounds Guard",
                "def": "`pid = tl.program_id(0)`로 현재 프로그램 인스턴스 번호를 얻고 `offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)`로 원소 오프셋 벡터를 만듭니다. 텐서 길이가 `BLOCK_SIZE`의 배수가 아닐 때 범위 밖 메모리를 건드리지 않도록 `mask = offs < N`을 `tl.load`/`tl.store`에 전달합니다.",
                "links": [("[⚡ Ch.05 압축](../ch05/guide)", "[📘 Ch.05 본문](../ch05/)")],
            },
            {
                "term": "리덕션 항등원 패딩 (Neutral Padding: -inf vs 0.0)",
                "en": "Safe Padding Values for Softmax Max & Sum Reductions",
                "def": "블록 크기를 2의 거듭제곱으로 맞출 때 남는 패딩 칸에 `0.0`을 넣으면, 음수 입력 행의 최댓값(`tl.max`)이 `0`으로 오염되거나 `exp(0) = 1`이 분모 합산에 더해져 Softmax 결과가 틀어집니다. 따라서 최댓값/지수 리덕션 전 패딩 값(`other`)에는 반드시 `-float('inf')`를 지정해야 `exp(-inf) = 0`이 되어 정확도가 보존됩니다.",
                "links": [("[⚡ Ch.05 압축](../ch05/guide)", "[📘 Ch.05 본문](../ch05/)")],
            },
            {
                "term": "Fused Softmax & Online Softmax",
                "en": "Single-Pass / Single-Kernel Row-Wise Softmax",
                "def": "분리된 PyTorch 기본 구현에서는 최댓값 추출·뺄셈·지수·합산·나눗셈마다 HBM을 약 `8MN` 바이트 왕복하지만, Triton Fused Softmax는 한 행을 온칩 SRAM/레지스터에 한 번만 읽어와 모든 리덕션을 마치고 결과만 기록(`2MN`)해 HBM 이동량을 1/4로 줄입니다. 행이 온칩 용량보다 길 때는 스트리밍 보정식을 쓰는 Online Softmax로 확장합니다.",
                "links": [("[⚡ Ch.05 압축](../ch05/guide)", "[🧑‍🔬 박준 Online Softmax](../ch05/researchers/junpark)")],
            },
            {
                "term": "2차원 포인터 브로드캐스팅 (2D Pointer Broadcasting)",
                "en": "offs_m[:, None] * stride_m + offs_k[None, :] * stride_k",
                "def": "Triton에서 `[BM, 1]` 열 벡터와 `[1, BK]` 행 벡터를 더하는 브로드캐스팅 수식만으로 `[BM, BK]` 2차원 메모리 주소 타일 전체를 한 번에 생성하는 관용구입니다. 루프마다 `a_ptrs += BK * stride_ak`처럼 포인터 타일 전체를 K축으로 전진시킵니다.",
                "links": [("[⚡ Ch.06 압축](../ch06/guide)", "[📘 Ch.06 본문](../ch06/)")],
            },
            {
                "term": "Grouped Ordering (GROUP_SIZE_M, L2 캐시 재사용)",
                "en": "Swizzled Program ID Scheduling for L2 Cache Hit Rate",
                "def": "출력 타일 크기($B_M, B_N$)를 바꾸지 않고 프로그램 실행 순서(`pid` → `pid_m, pid_n` 매핑)만 `GROUP_SIZE_M`개 행씩 묶어 순회하는 스케줄링 기법입니다. 동시에 실행되는 SM들이 좁은 영역의 $A$ 행 타일과 $B$ 열 타일을 칩 공유 **L2 캐시**에서 함께 재사용하게 만들어 실효 HBM 읽기 트래픽을 크게 줄입니다.",
                "links": [("[⚡ Ch.06 압축](../ch06/guide)", "[🧑‍🔬 김신곤 L2 손계산](../ch06/researchers/singon)")],
            },
            {
                "term": "FP32 누산기 (FP32 Accumulator in Mixed-Precision GEMM)",
                "en": "acc = tl.zeros((BM, BN), dtype=tl.float32)",
                "def": "입력 행렬 $A, B$가 `FP16`이나 `BF16`이더라도 수천 번의 내적 덧셈이 누적되는 동안 정밀도 손실과 오버플로를 막기 위해 누산기(`acc`)는 `FP32` 레지스터로 유지하고, K 루프가 모두 끝난 에필로그 시점에 출력 타입으로 변환해 저장하는 표준 설계입니다.",
                "links": [("[⚡ Ch.06 압축](../ch06/guide)", "[📘 Ch.06 본문](../ch06/)")],
            },
            {
                "term": "Software Pipelining (num_stages) & @triton.autotune",
                "en": "Multi-Stage Async Copy Overlap & Empirical Config Search",
                "def": "`num_stages`는 현재 타일을 Tensor Core에서 계산하는 동안 다음 $K$ 단계 타일을 HBM에서 Shared Memory로 미리 비동기 복사(`cp.async`)하기 위한 다중 버퍼 단계 수입니다. `@triton.autotune`은 하드웨어마다 다른 최적의 `(BM, BN, BK, num_warps, num_stages)` 조합을 실제 입력 크기에서 벤치마크해 자동 선택합니다.",
                "links": [("[⚡ Ch.06 압축](../ch06/guide)", "[📘 Ch.06 본문](../ch06/)")],
            },
            {
                "term": "Shared Memory Bank Conflict & Swizzling (뱅크 충돌 회피)",
                "en": "XOR Address Swizzling in TTGIR (#shared)",
                "def": "GPU Shared Memory는 32개 뱅크로 나뉘어 있어 한 워프의 여러 스레드가 같은 뱅크의 서로 다른 주소를 동시에 읽으면 직렬화(Bank Conflict)되어 대역폭이 급락합니다. Triton 컴파일러는 `TTGIR` 단계에서 행·열 비트를 XOR로 섞는 **Swizzle 레이아웃**을 자동 적용해 충돌 없이 Tensor Core로 데이터를 공급합니다.",
                "links": [("[⚡ Ch.06 압축](../ch06/guide)", "[🧑‍🔬 송무복 A100 IR 실측](../ch06/researchers/mbsong)")],
            },
            {
                "term": "TTIR (Triton IR)",
                "en": "Hardware-Independent MLIR Dialect for Tile Programs",
                "def": "Python `@triton.jit` AST에서 처음 변환되는 하드웨어 독립적 MLIR 방언입니다. `tt.load`, `tt.dot`, `scf.for`처럼 타일/텐서 수준의 연산 의미만 담고 있으며 아직 워프 분배나 Shared Memory 스위즐 정보는 포함하지 않습니다.",
                "links": [("[⚡ Ch.06 압축](../ch06/guide)", "[📘 Ch.06 본문](../ch06/)")],
            },
            {
                "term": "TTGIR (TritonGPU IR)",
                "en": "Target-Aware Layout, Warp & Async Pipeline MLIR Dialect",
                "def": "TTIR에 타겟 GPU 아키텍처 정보를 입힌 핵심 최적화 계층입니다. `#blocked`, `#mma`(Tensor Core 프래그먼트 배치), `#shared`(뱅크 충돌 회피 Swizzle 레이아웃) 인코딩과 `ttg.local_alloc`, 비동기 파이프라인 명령이 이 단계에서 결정됩니다.",
                "links": [("[⚡ Ch.06 압축](../ch06/guide)", "[🧑‍🔬 송무복 A100 IR 실측](../ch06/researchers/mbsong)")],
            },
            {
                "term": "LLVM IR · PTX · SASS",
                "en": "Low-Level Compiler IR → Virtual GPU ISA → Native Silicon Machine Code",
                "def": "`TTGIR`이 레지스터·포인터 중심의 `LLVM IR`(NVVM)로 내려간 뒤, NVIDIA 가상 어셈블리인 **`PTX`**(`cp.async`, `mma.sync.aligned.m16n8k16...`)를 거쳐 최종적으로 해당 GPU 아키텍처(`sm_80` A100, `sm_120` RTX 5090 등) 실리콘이 직접 실행하는 기계어 **`SASS`**(`HMMA`, `LDGSTS`, `LDS`)로 컴파일됩니다.",
                "links": [("[⚡ Ch.06 압축](../ch06/guide)", "[🧑‍🔬 박준 RTX 5090 실측](../ch06/researchers/junpark)")],
            },
        ],
    },
]

FAQ_ITEMS = [
    {
        "q": "PyTorch로 모델 학습·서빙만 해본 엔지니어인데 어디서부터 어떤 순서로 읽어야 하나요?",
        "a": "바쁜 실무자라면 먼저 각 장의 『⚡ 15분 핵심 압축 교안(Core Digest)』 6편(총 90분 분량)을 Chapter 01부터 Chapter 06까지 순서대로 완독하는 것을 추천합니다. 전체 지도가 머릿속에 그려진 뒤, 본인의 업무와 직결되는 절(예: LLM 서빙 엔지니어라면 2·3·4장, 커널/컴파일러 엔지니어라면 1·5·6장)의 『📘 전체 심화 본문』으로 점프해 능동 학습 퀘스트와 시뮬레이터를 풀어보시면 가장 효율적입니다.",
    },
    {
        "q": "모델의 연산량(FLOPs)을 절반으로 줄였는데 왜 실제 GPU 추론 속도는 거의 빨라지지 않나요?",
        "a": "해당 연산 구간이 연산기 속도가 아니라 HBM 메모리 대역폭에 막혀 있는 Memory-Bound 상태이기 때문입니다. 커널 실행 시간은 연산 시간(F / P_peak)과 데이터 이동 시간(Q / BW_peak) 중 더 큰 쪽이 지배하므로, 산술 강도(I = F / Q)가 하드웨어 분기점(I*)보다 낮은 연산에서는 FLOPs를 줄이는 것보다 Kernel Fusion·양자화·타일링으로 HBM 읽기/쓰기 바이트(Q)와 커널 런치 횟수를 줄여야 실제 지연 시간이 단축됩니다. (Chapter 02·03에서 정량 손계산으로 다룹니다.)",
    },
    {
        "q": "torch.compile을 켜면 내부적으로 어떤 과정을 거쳐 빨라지나요?",
        "a": "Python 바이트코드 실행 시점에 TorchDynamo가 연산 그래프(FX)를 포착하고, AOTAutograd가 순전파·역전파 그래프를 기본 연산(ATen/Prim)으로 분해한 뒤, 기본 백엔드인 TorchInductor가 연속된 원소별 연산과 리덕션·행렬곱 에필로그를 결합(Operator Fusion)하여 타겟 GPU용 Triton 커널 코드를 자동 생성·컴파일합니다. 이를 통해 중간 텐서의 HBM 왕복과 Python 디스패치 오버헤드가 제거됩니다. (Chapter 01에서 OpenXLA, Modular MAX와 함께 비교합니다.)",
    },
    {
        "q": "Roofline 모델의 산술 강도(I = F / Q)와 하드웨어 분기점(I*)은 어떻게 계산하나요?",
        "a": "산술 강도 I는 커널이 수행하는 총 부동소수점 연산 수(F, FLOPs)를 HBM에서 읽고 쓴 총 바이트 수(Q, Bytes)로 나눈 값(FLOP/Byte)입니다. 하드웨어 분기점 I*는 가속기의 피크 연산 성능(P_peak)을 피크 메모리 대역폭(BW_peak)으로 나눈 값입니다. 예를 들어 피크 연산이 312 TFLOP/s이고 대역폭이 2.0 TB/s인 GPU라면 I* = 156 FLOP/Byte이며, 커널의 I가 156보다 작으면 Memory-Bound, 크면 Compute-Bound 영역에 놓입니다. (Chapter 03 내장 Roofline 시뮬레이터에서 즉시 실험할 수 있습니다.)",
    },
    {
        "q": "행렬곱(GEMM)에서 타일 크기(BM, BN, BK)를 무조건 크게 잡으면 왜 안 되나요?",
        "a": "타일을 키우면 HBM 재사용률이 올라가 산술 강도(I)는 높아지지만, 한 프로그램 블록이 온칩 Shared Memory(SRAM)와 레지스터에 동시에 올려야 하는 데이터 용량이 함께 커집니다. 특히 다중 스테이지 파이프라이닝(num_stages)까지 곱해진 버퍼 크기가 SM당 Shared Memory 한도(예: 96~164 KiB)를 넘으면 OutOfResources 컴파일 오류가 발생하거나, 동시 상주 워프 수(Occupancy)가 급감해 오히려 성능이 떨어집니다. (Chapter 03·06에서 용량식을 직접 계산합니다.)",
    },
    {
        "q": "GPU(SIMT), Google TPU(Systolic Array), NPU는 어떤 기준으로 비교해야 스펙시트에 속지 않나요?",
        "a": "단순 피크 TOPS/TFLOPS 숫자 하나만 비교하면 안 됩니다. ① 정밀도와 2:4 Sparsity 포함 여부를 제거한 동일 Dense 기준 연산 성능, ② HBM/온칩 SRAM 메모리 대역폭과 용량(즉 하드웨어 분기점 I*), ③ 인터커넥트 대역폭, ④ 동적 형상·제어 흐름을 처리하는 컴파일러 성숙도를 함께 봐야 합니다. 어떤 칩이 더 빠른지는 워크로드가 Prefill(연산 병목)인지 Decode(대역폭 병목)인지에 따라 완전히 뒤집힐 수 있습니다. (Chapter 04에서 역전 사례를 손계산으로 증명합니다.)",
    },
    {
        "q": "LLM 서빙에서 Prefill(TTFT)과 Decode(TPOT)의 병목이 정반대인 이유는 무엇인가요?",
        "a": "Prefill 단계는 수백~수천 개의 입력 프롬프트 토큰을 한꺼번에 묶어 거대한 행렬-행렬 곱(GEMM)을 수행하므로 가중치 한 번 로드로 수많은 연산을 재사용해 Compute-Bound가 됩니다. 반면 자기회귀 Decode 단계는 스텝마다 토큰을 1개씩 생성하면서 수십 GB의 모델 가중치와 누적된 KV Cache를 매번 HBM에서 읽어와 행렬-벡터 곱에 가까운 연산을 수행하므로 산술 강도가 1~수 FLOP/Byte에 머물러 철저한 HBM 대역폭 병목(Memory-Bound)이 됩니다. (Chapter 04 참조)",
    },
    {
        "q": "실무에서 CUDA C++ 대신 Python 기반 Triton을 먼저 배워도 충분한가요?",
        "a": "네, 현대 AI 시스템 최적화 입문과 실무 커널 개발의 표준 출발점으로 Triton이 매우 효과적입니다. PyTorch 2.0(TorchInductor) 자체가 내부 커널 생성 언어로 Triton을 사용하며, 블록 단위 포인터와 마스킹·타일 루프만 명확히 설계하면 워프 분할·Shared Memory 스위즐·Tensor Core 명령(MMA)·비동기 복사 파이프라인을 컴파일러가 자동 생성해 CUDA C++ 수작업에 버금가는 성능을 훨씬 짧은 코드로 달성할 수 있습니다. (Chapter 05·06 실습 수록)",
    },
    {
        "q": "Triton Softmax 커널에서 tl.load의 패딩값(other)으로 왜 0.0이 아니라 -float('inf')를 써야 하나요?",
        "a": "행 길이가 BLOCK_SIZE보다 작을 때 범위 밖 패딩 칸을 0.0으로 채우면, 해당 행의 실제 원소들이 모두 음수(예: -3, -5)일 경우 최댓값 리덕션(tl.max) 결과가 0.0으로 오염되고, 분모 합산에서도 exp(0) = 1.0이 패딩 칸 개수만큼 더해져 Softmax 확률값이 완전히 틀어집니다. 패딩 칸을 -inf로 채워야 최댓값에 영향을 주지 않고 exp(-inf) = 0이 되어 수학적 정확도가 완벽히 보존됩니다. (Chapter 05 핵심 함정)",
    },
    {
        "q": "Triton 행렬곱의 GROUP_SIZE_M(Grouped Ordering)은 타일 크기를 안 바꾸는데 어떻게 속도를 높이나요?",
        "a": "프로그램 ID를 단순 행 우선(Row-major) 순서로 실행하면 동시에 돌아가는 SM들이 서로 다른 수많은 B 열 타일을 요청해 공유 L2 캐시에서 금방 밀려납니다(Cache Thrashing). 반면 GROUP_SIZE_M개 행씩 작은 사각형 구역으로 묶어 실행 순서를 재배치하면, 동시 실행 블록들이 적은 수의 A 행 타일과 B 열 타일을 L2 캐시 위에서 높은 적중률로 공유하므로 실제 HBM에서 다시 읽어오는 트래픽이 크게 줄어듭니다. (Chapter 06 참조)",
    },
    {
        "q": "작성한 Triton 커널이 실제 GPU 기계어(TTIR → TTGIR → PTX → SASS)로 변환된 결과는 어떻게 확인하나요?",
        "a": "Triton 커널 실행 후 반환된 CompiledKernel 객체의 `.asm['ttir']`, `.asm['ttgir']`, `.asm['llir']`, `.asm['ptx']`, `.asm['cubin']` 사전을 조회하거나 `cuobjdump --dump-sass`를 사용하면 각 컴파일 단계의 실제 산출물을 그대로 추출할 수 있습니다. GPU가 없는 환경에서도 본 웹북 Chapter 06에 내장된 인터랙티브 『다단계 IR 파이프라인 탐색기』에서 NVIDIA A100과 RTX 5090 실측 IR·PTX·SASS를 단계별로 직접 비교할 수 있습니다.",
    },
    {
        "q": "GPU가 없는 노트북이나 태블릿에서도 이 웹북으로 실습할 수 있나요?",
        "a": "가능합니다! 본 웹북은 모든 장의 정량 예제를 종이와 펜(또는 암산)으로 직접 검증할 수 있게 설계했으며, 브라우저 안에서 바로 동작하는 인터랙티브 Roofline & 타일 시뮬레이터, 개념 매칭 퀘스트, A100·RTX 5090 실측 다단계 IR 탐색기, 인터랙티브 슬라이드 덱을 내장하고 있어 별도 GPU 설치 없이도 핵심 원리를 끝까지 실습할 수 있습니다.",
    },
    {
        "q": "사내 스터디, 대학교 수업, 기술 블로그에 이 웹북의 내용을 인용하거나 활용해도 되나요?",
        "a": "네, 언제든 환영합니다! 『Tensor2Silicon: AI 모델에서 가속기 커널까지』의 모든 원고와 예제 코드는 개방형 Apache License 2.0 하에 무료로 공개되어 있습니다. 블로그·발표자료·스터디 레포지토리에 인용하실 때는 각 페이지 하단의 『인용문 / 마크다운 링크 복사』 버튼을 이용해 출처(대표 저자: 이영빈 · Tensor2Silicon Lab)와 링크를 함께 표기해 주시면 됩니다.",
    },
    {
        "q": "이 웹북은 누가 집필하고 검증했나요?",
        "a": "모두의연구소 커뮤니티팀 팀장이자 Google AI GDE인 이영빈(Youngbin Lee, @yblee110) 대표 저자가 전체 6장 커리큘럼을 설계하고 심화 본문·15분 핵심 압축 교안·정량 계산 예제와 연습문제 해설을 단독 집필했으며, 공동 연구진 5인(송무복, 김신곤, 박준, 김인조, 이재형)이 NVIDIA A100, RTX 5090, RTX 4070 및 TPU 아키텍처 환경에서 수식과 컴파일러 IR·어셈블리를 교차 검증하고 심화 노트를 수록했습니다.",
    },
]


def build_glossary_markdown(seo_frontmatter_fn) -> str:
    defined_terms_schema = []
    for sec in GLOSSARY_SECTIONS:
        for item in sec["terms"]:
            defined_terms_schema.append({"name": item["term"], "description": item["def"]})

    term_count = len(defined_terms_schema)
    fm = seo_frontmatter_fn(
        f"AI 컴파일러·GPU 커널 핵심 용어 사전 (Roofline·Tiling·Triton·IR {term_count}선)",
        f"산술 강도(Arithmetic Intensity), Roofline, Tiling, torch.compile, OpenXLA, GPU vs TPU, Triton, TTIR·TTGIR·PTX·SASS까지 AI 가속기 시스템 핵심 용어 {term_count}선 정리 (집필: 이영빈)",
        extra={"pageSchemaType": "glossary", "glossaryTerms": defined_terms_schema},
    )

    lines = [
        fm,
        f"# 📖 AI 컴파일러·GPU 커널 핵심 용어 사전 ({term_count}선)\n",
        f"> **『Tensor2Silicon: AI 모델에서 가속기 커널까지』** 전 6장에 등장하는 **AI 실행 스택·메모리 계층·Roofline·타일링·xPU 아키텍처·Triton 및 다단계 IR 핵심 개념 {term_count}선**을 한눈에 찾고 해당 장의 본문과 15분 압축 교안으로 바로 이동할 수 있는 기술 레퍼런스입니다.\n",
        '<div class="t2s-dual-track-shortcut">\n'
        '  <span>🧭 <strong>처음 방문하셨나요?</strong> 내 직무에 맞는 추천 학습 순서와 자주 묻는 질문부터 확인해 보세요!</span>\n'
        '  <a href="./faq">❓ 직무별 독서 로드맵 &amp; FAQ 열기 →</a>\n'
        '</div>\n',
        "---\n",
    ]

    for sec in GLOSSARY_SECTIONS:
        lines.append(f"## {sec['section']}\n")
        for item in sec["terms"]:
            l1, l2 = item["links"][0]
            lines.append(f"### {item['term']}")
            lines.append(f"- **영문 표기 / 키워드**: `{item['en']}`")
            lines.append(f"- **핵심 정의**: {item['def']}")
            lines.append(f"- **관련 장 바로가기**: {l1} · {l2}\n")
        lines.append("---\n")

    return "\n".join(lines) + "\n"


def build_faq_markdown(seo_frontmatter_fn) -> str:
    fm = seo_frontmatter_fn(
        "자주 묻는 질문(FAQ) & 직무별 AI 커널·컴파일러 독서 로드맵",
        "torch.compile 동작 원리, Memory-Bound 병목 계산, Roofline 산술 강도, GPU·TPU·NPU 비교, LLM Prefill·Decode 차이, Triton 입문까지 자주 묻는 질문 14선과 90분 완주 로드맵",
        extra={"pageSchemaType": "faq", "faqItems": FAQ_ITEMS},
    )

    lines = [
        fm,
        "# ❓ 자주 묻는 질문 (FAQ) & 직무별 독서 로드맵\n",
        "**『Tensor2Silicon: AI 모델에서 가속기 커널까지』**를 가장 빠르게 활용하는 **4가지 직무별 추천 코스**와, 엔지니어들이 가장 자주 검색하고 질문하는 **핵심 기술 Q&A 14선**을 정리했습니다.\n",
        "---\n",
        "## 🗺️ 직무·목적별 추천 독서 로드맵 (Reading Tracks)\n",
        "| 독자 유형 | 추천 완주 경로 | 예상 소요 시간 | 핵심 달성 목표 |",
        "| :--- | :--- | :---: | :--- |",
        "| **⚡ 바쁜 실무자 · 전체 조감 코스** | [Ch.01 압축](../ch01/guide) → [Ch.02 압축](../ch02/guide) → [Ch.03 압축](../ch03/guide) → [Ch.04 압축](../ch04/guide) → [Ch.05 압축](../ch05/guide) → [Ch.06 압축](../ch06/guide) | **약 90분** | 모델 수식부터 실리콘 기계어까지 전 6장 핵심 수식·비교표·코드를 빈틈없이 제패 |",
        "| **🤖 LLM 서빙 · 추론 최적화 엔지니어** | [Ch.02 본문](../ch02/) → [Ch.03 본문](../ch03/) → [Ch.04 본문](../ch04/) → [Ch.05 본문](../ch05/) | **약 3시간** | Memory-Bound 진단, Roofline 분기점 계산, Prefill(`TTFT`)·Decode(`TPOT`) 병목과 커널 퓨전 체득 |",
        "| **⚙️ GPU 커널 · AI 컴파일러 엔지니어** | [Ch.01 본문](../ch01/) → [Ch.03 본문](../ch03/) → [Ch.05 본문](../ch05/) → [Ch.06 본문](../ch06/) + 연구진 실측 노트 | **약 4.5시간** | `torch.compile`·`OpenXLA`·`MAX` 비교, Triton 1D/2D 커널 작성 및 `TTIR→TTGIR→PTX→SASS` 해부 |",
        "| **🎓 팀 스터디 · 대학원 세미나 발제** | 장별 `⚡ 15분 압축 교안` 사전 리딩 → 본문 `Checkpoint 1~5` 공동 풀이 → `연구진 실측 노트` 토론 | **6회 세션** | 눈으로만 읽지 않고 손계산·시뮬레이션·파인만 한줄설명으로 팀원 전원 완독 인증 달성 |\n",
        "---\n",
        "## 💡 AI 실행 스택 · Roofline · Triton 핵심 Q&A 14선\n",
    ]

    for idx, qa in enumerate(FAQ_ITEMS, start=1):
        lines.append(f"### Q{idx}. {qa['q']}\n")
        lines.append(f"{qa['a']}\n")

    lines.append("---\n")
    lines.append(
        "## 🚀 지금 바로 첫 장 시작하기\n\n"
        "- ⚡ 빠르게 핵심부터 훑고 싶다면: **[Chapter 01 · 15분 핵심 압축 교안 열기](../ch01/guide)**\n"
        "- 📘 깊이 있게 정독하고 퀘스트에 도전하려면: **[Chapter 01 · 전체 심화 본문 열기](../ch01/)**\n"
        "- 📖 개념이 헷갈릴 때 찾아보는 레퍼런스: **[AI 컴파일러·GPU 커널 핵심 용어 사전 열기](./glossary)**\n"
    )
    return "\n".join(lines) + "\n"


def build_404_markdown() -> str:
    return """---
title: "페이지를 찾을 수 없습니다 (404)"
description: "요청하신 페이지 주소가 변경되었거나 존재하지 않습니다. Tensor2Silicon 전 6장 목차에서 원하는 장으로 바로 이동하세요."
robots: "noindex, follow"
---

# 🧭 찾으시는 페이지 주소가 변경되었거나 존재하지 않습니다

찾고 계신 주제에 맞춰 아래 **전 6장 바로가기** 또는 상단 **웹북 검색(`Ctrl + K` / `⌘ + K`)**을 이용해 보세요!

| 장 (Chapter) | 핵심 주제 | 빠른 이동 |
| :---: | :--- | :---: |
| **홈 & 서문** | 책 소개 · 5대 실행 스택 · 용어 사전 · FAQ | [🏠 홈](/) · [📖 용어 사전](/intro/glossary) · [❓ FAQ](/intro/faq) |
| **Chapter 01** | 모델에서 실리콘까지 (`torch.compile` · `OpenXLA` · `MAX`) | [⚡ 15분 압축](/ch01/guide) · [📘 심화 본문](/ch01/) |
| **Chapter 02** | 커널의 시간은 어디에서 소비되는가 (연산 vs 메모리 병목) | [⚡ 15분 압축](/ch02/guide) · [📘 심화 본문](/ch02/) |
| **Chapter 03** | Roofline과 Tiling (산술 강도 $I = F/Q$ · 2D 타일 재사용) | [⚡ 15분 압축](/ch03/guide) · [📘 심화 본문](/ch03/) |
| **Chapter 04** | xPU를 어떻게 비교할 것인가 (GPU · TPU · NPU & Prefill/Decode) | [⚡ 15분 압축](/ch04/guide) · [📘 심화 본문](/ch04/) |
| **Chapter 05** | Python에서 Triton 커널로 (블록 포인터 · Fused Softmax) | [⚡ 15분 압축](/ch05/guide) · [📘 심화 본문](/ch05/) |
| **Chapter 06** | Tiled MatMul과 컴파일 과정 (`TTIR → TTGIR → PTX → SASS`) | [⚡ 15분 압축](/ch06/guide) · [📘 심화 본문](/ch06/) |
"""


def strip_html_for_llms(md_text: str) -> str:
    # Remove YAML frontmatter
    s = re.sub(r"^---\n.*?\n---\n+", "", md_text, flags=re.S)
    # Remove custom Vue/HTML blocks that are UI-only
    s = re.sub(r"<WeekNavBar\b[^>]*/>", "", s, flags=re.S)
    s = re.sub(r"<div class=\"t2s-[^\"]*\">.*?</div>\s*</div>", "", s, flags=re.S)
    s = re.sub(r"<[^>]+>", "", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


def generate_llms_and_rss_and_robots(public_dir: Path, chapters_meta: dict, book_dir: Path, overview_md: str, glossary_md: str, faq_md: str):
    public_dir.mkdir(parents=True, exist_ok=True)

    # 1. robots.txt — explicitly welcoming major Search & AI Answer Engine bots
    robots_txt = f"""User-agent: *
Allow: /

User-agent: Googlebot
Allow: /

User-agent: Yeti
Allow: /

User-agent: bingbot
Allow: /

User-agent: OAI-SearchBot
Allow: /

User-agent: GPTBot
Allow: /

User-agent: ChatGPT-User
Allow: /

User-agent: PerplexityBot
Allow: /

User-agent: ClaudeBot
Allow: /

User-agent: Google-Extended
Allow: /

Sitemap: {SITE_URL}/sitemap.xml
"""
    (public_dir / "robots.txt").write_text(robots_txt, encoding="utf-8")

    # 2. llms.txt (Standard concise AI directory per llmstxt.org)
    llms_lines = [
        "# Tensor2Silicon: AI 모델에서 가속기 커널까지 (From Tensor to Silicon)",
        "",
        "> PyTorch·Transformer 수식 한 줄이 계산 그래프(IR), 컴파일러(`torch.compile`, `OpenXLA`, `Modular MAX`), 런타임을 거쳐 GPU·TPU·NPU 실리콘 명령어(`Triton`, `TTIR`, `TTGIR`, `PTX`, `SASS`)에 도달하기까지의 전 과정을 정량적 손계산과 커널 코드로 연결한 한국어 오픈소스 6장 완결 기술 웹북입니다. 대표 저자: 이영빈 (Youngbin Lee, `yblee`, @yblee110) · 모두의연구소 T2S Lab · 라이선스: Apache-2.0.",
        "",
        f"- Canonical Website: {SITE_URL}/",
        f"- Complete Single-File Corpus for LLMs: {SITE_URL}/llms-full.txt",
        f"- Sitemap: {SITE_URL}/sitemap.xml",
        f"- RSS Feed: {SITE_URL}/feed.xml",
        "- GitHub Repository: https://github.com/legato-user-group/tensor2silicon-lab",
        "- Lead Author: 이영빈 (Youngbin Lee, yblee) — https://github.com/yblee110",
        "",
        "## 서문 & 핵심 레퍼런스 (Preface, Glossary & FAQ)",
        f"- [책 소개 & AI 실행 스택 5대 계층 아키텍처]({SITE_URL}/intro/overview.html): 모델·그래프(IR)·컴파일러·런타임·실리콘 5대 계층 구조와 집필 원칙",
        f"- [AI 컴파일러·GPU 커널 핵심 용어 사전 (Glossary)]({SITE_URL}/intro/glossary.html): 산술 강도, Roofline, Tiling, TorchInductor, OpenXLA, Triton, TTIR·TTGIR·PTX·SASS 등 핵심 용어 정리",
        f"- [자주 묻는 질문 (FAQ) & 직무별 독서 로드맵]({SITE_URL}/intro/faq.html): 실무 개발자 질문 14선 해답 및 90분 완주 학습 트랙",
        f"- [대표 저자 & 공동 연구진 소개]({SITE_URL}/intro/contributors.html): 대표 저자 이영빈(yblee) 및 공동 검증 연구진 5인(송무복, 김신곤, 박준, 김인조, 이재형) 아카이브",
        "",
        "## 전 6장 15분 핵심 압축 교안 (Core Digests — Fast Technical Reference)",
    ]

    for ch, meta in sorted(chapters_meta.items()):
        llms_lines.append(
            f"- [Chapter 0{ch} 15분 핵심 압축 교안: {meta['title']}]({SITE_URL}/ch0{ch}/guide.html): {meta['subtitle']}"
        )

    llms_lines.append("")
    llms_lines.append("## 전 6장 전체 심화 본문 (Full Chapters — Deep-Dive & Quantitative Proofs)")
    for ch, meta in sorted(chapters_meta.items()):
        llms_lines.append(
            f"- [Chapter 0{ch} 심화 본문: {meta['title']}]({SITE_URL}/ch0{ch}/): {meta['question']} ({meta['subtitle']})"
        )

    llms_lines.append("")
    llms_lines.append("## 연구진 하드웨어 실측 & 심화 분석 노트 (Hardware Benchmarks: A100, RTX 5090, RTX 4070, TPU)")
    for ch, meta in sorted(chapters_meta.items()):
        for r in meta["researchers"]:
            llms_lines.append(
                f"- [Ch.0{ch} {r['name']} — {r['badge']}]({SITE_URL}/ch0{ch}/researchers/{r['id']}.html): {r['summary']}"
            )

    (public_dir / "llms.txt").write_text("\n".join(llms_lines) + "\n", encoding="utf-8")

    # 3. llms-full.txt (Full technical digest + glossary + FAQ corpus for RAG & AI Search citations)
    full_sections = [
        "# Tensor2Silicon: AI 모델에서 가속기 커널까지 — Full Technical Reference Corpus",
        f"Source: {SITE_URL}/ | Author: 이영빈 (Youngbin Lee, yblee, @yblee110) | License: Apache-2.0\n",
        f"---\n## [Preface] 책 소개 & 5대 계층 아키텍처 ({SITE_URL}/intro/overview.html)\n",
        strip_html_for_llms(overview_md),
    ]
    for ch, meta in sorted(chapters_meta.items()):
        digest_path = book_dir / "scripts" / "digests" / f"ch0{ch}_digest.md"
        if digest_path.exists():
            d_txt = strip_html_for_llms(digest_path.read_text(encoding="utf-8"))
            full_sections.append(
                f"\n---\n## [Chapter 0{ch} Core Digest] {meta['title']} ({SITE_URL}/ch0{ch}/guide.html | Full Chapter: {SITE_URL}/ch0{ch}/)\n\n{d_txt}"
            )
    full_sections.append(
        f"\n---\n## [Glossary] AI 컴파일러·GPU 커널 핵심 용어 사전 ({SITE_URL}/intro/glossary.html)\n\n"
        + strip_html_for_llms(glossary_md)
    )
    full_sections.append(
        f"\n---\n## [FAQ] 자주 묻는 질문 & 독서 로드맵 ({SITE_URL}/intro/faq.html)\n\n"
        + strip_html_for_llms(faq_md)
    )
    (public_dir / "llms-full.txt").write_text("\n\n".join(full_sections) + "\n", encoding="utf-8")

    # 4. feed.xml (Valid RSS 2.0 + Atom XML Feed for Naver Yeti & Feed Readers)
    now_rfc822 = datetime.now(timezone.utc).strftime("%a, %d %b %Y %H:%M:%S GMT")
    rss_items = []

    feed_entries = [
        (
            "Tensor2Silicon 서문: AI 실행 스택 5대 계층 아키텍처",
            f"{SITE_URL}/intro/overview.html",
            "PyTorch·Transformer 수식이 그래프(IR), 컴파일러, 런타임을 거쳐 GPU·TPU·NPU 실리콘 명령어에 도달하는 5대 계층 구조 소개 (집필: 이영빈)",
        ),
        (
            "AI 컴파일러·GPU 커널 핵심 용어 사전 (Glossary)",
            f"{SITE_URL}/intro/glossary.html",
            "산술 강도, Roofline, Tiling, torch.compile, OpenXLA, Triton, TTIR·TTGIR·PTX·SASS 핵심 기술 용어 레퍼런스",
        ),
        (
            "자주 묻는 질문(FAQ) & 직무별 AI 커널·컴파일러 독서 로드맵",
            f"{SITE_URL}/intro/faq.html",
            "실무 엔지니어가 가장 자주 묻는 AI 실행 스택·메모리 병목·Roofline·Triton 질문 14선 해답",
        ),
    ]
    for ch, meta in sorted(chapters_meta.items()):
        feed_entries.append(
            (
                f"Chapter 0{ch}. {meta['title']} — 전체 심화 본문 (집필: 이영빈)",
                f"{SITE_URL}/ch0{ch}/",
                f"{meta['subtitle']} · 핵심 질문: {meta['question']}",
            )
        )
        feed_entries.append(
            (
                f"[15분 핵심 압축] Chapter 0{ch}. {meta['title']} (Core Digest)",
                f"{SITE_URL}/ch0{ch}/guide.html",
                f"15분 핵심 요약 — {meta['subtitle']} 수식·비교표·손계산·코드 총정리",
            )
        )

    for title, url, desc in feed_entries:
        rss_items.append(
            f"""    <item>
      <title>{html.escape(title)}</title>
      <link>{html.escape(url)}</link>
      <guid isPermaLink="true">{html.escape(url)}</guid>
      <description>{html.escape(desc)}</description>
      <dc:creator>이영빈 (Youngbin Lee, yblee)</dc:creator>
      <pubDate>{now_rfc822}</pubDate>
    </item>"""
        )

    feed_xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0" xmlns:atom="http://www.w3.org/2005/Atom" xmlns:dc="http://purl.org/dc/elements/1.1/">
  <channel>
    <title>Tensor2Silicon: AI 모델에서 가속기 커널까지</title>
    <link>{SITE_URL}/</link>
    <atom:link href="{SITE_URL}/feed.xml" rel="self" type="application/rss+xml" />
    <description>PyTorch·Transformer 수식에서 그래프(IR), 컴파일러, 런타임, GPU·TPU·NPU 실리콘 명령어까지 연결하는 전 6장 완결 기술 웹북 (집필: 이영빈 · yblee)</description>
    <language>ko-KR</language>
    <lastBuildDate>{now_rfc822}</lastBuildDate>
{chr(10).join(rss_items)}
  </channel>
</rss>
"""
    (public_dir / "feed.xml").write_text(feed_xml, encoding="utf-8")
