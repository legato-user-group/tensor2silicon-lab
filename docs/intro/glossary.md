---
title: "AI 컴파일러·GPU 커널 핵심 용어 사전 (Roofline·Tiling·Triton·IR 43선)"
description: "산술 강도(Arithmetic Intensity), Roofline, Tiling, torch.compile, OpenXLA, GPU vs TPU, Triton, TTIR·TTGIR·PTX·SASS까지 AI 가속기 시스템 핵심 용어 43선 정리 (집필: 이영빈)"
pageSchemaType: "glossary"
glossaryTerms: [{"name": "AI 실행 스택 5대 계층 (5-Layer AI Execution Stack)", "description": "텐서 수식 한 줄이 실제 가속기 하드웨어에서 실행되기까지 거치는 다섯 단계(① 모델·텐서 연산, ② 계산 그래프·IR, ③ 컴파일러 최적화, ④ 비동기 런타임, ⑤ 온칩 메모리·실리콘 유닛)를 일컫습니다. 성능 병목이 어느 계층에서 발생하는지 분리 진단하는 핵심 기준점입니다."}, {"name": "Eager 실행 vs 그래프 컴파일 (Eager Mode vs Graph Compilation)", "description": "Eager 모드는 Python 인터프리터가 연산을 만날 때마다 개별 커널을 즉시 호출해 디버깅이 쉽지만 중간 텐서의 HBM 왕복과 런치 오버헤드가 누적됩니다. 반면 그래프 컴파일(`torch.compile`, `jax.jit`)은 전체 연산 흐름을 IR로 먼저 포착해 연산자 결합(Fusion)과 메모리 재배치를 수행합니다."}, {"name": "TorchDynamo & AOTAutograd", "description": "`torch.compile`의 프론트엔드로, TorchDynamo가 CPython 프레임 평가 시점에 바이트코드를 분석해 FX 그래프를 추출하고 지원 불가 구문에서는 Graph Break를 일으킵니다. 이어 AOTAutograd가 순전파와 역전파 그래프를 미리 추적해 저수준 기본 연산(PrimTorch/ATen)으로 분해합니다."}, {"name": "TorchInductor", "description": "PyTorch 2.0의 기본 컴파일러 백엔드로, 분해된 ATen/Prim IR 위에서 루프 수준 스케줄링과 커널 퓨전을 수행한 뒤 GPU 타겟에서는 고성능 **Triton** 커널을, CPU 타겟에서는 C++/OpenMP 코드를 자동 생성합니다."}, {"name": "OpenXLA & StableHLO", "description": "JAX·TensorFlow·PyTorch/XLA가 공유하는 개방형 ML 컴파일러 생태계입니다. 프레임워크의 연산 그래프를 버전 호환성이 보장되는 `StableHLO` IR로 직렬화한 뒤, XLA 컴파일러가 타겟 GPU·TPU에 맞춘 타일링·퓨전·버퍼 할당 바이너리를 생성합니다."}, {"name": "Modular MAX & Mojo", "description": "처음부터 다단계 중간 표현(**MLIR**) 위에서 설계된 통합 추론·컴파일 스택과 시스템 프로그래밍 언어입니다. Python 문법 호환성을 유지하면서도 컴파일 타임 메타프로그래밍과 SIMD·타일 제어를 단일 언어(`Mojo`) 안에서 직접 기술합니다."}, {"name": "Epilogue Fusion (에필로그 결합)", "description": "`Y = ReLU(X @ W + b)`처럼 대규모 행렬곱(GEMM) 직후에 뒤따르는 편향 덧셈·활성화 함수를 별도 커널로 분리하지 않고, 누산기 레지스터에 결과가 살아 있을 때 바로 계산해 최종 결과만 HBM에 한 번 기록하는 핵심 최적화입니다."}, {"name": "비동기 디스패치 & 스트림 (Asynchronous Dispatch & Stream)", "description": "CPU(호스트)가 GPU(디바이스) 작업 큐(Stream)에 커널 실행 명령만 등록하고 완료를 기다리지 않은 채 즉시 다음 Python 줄로 넘어가는 실행 방식입니다. 따라서 GPU 커널 시간을 정확히 측정하려면 반드시 `torch.cuda.synchronize()` 또는 디바이스 이벤트 타이머를 사용해야 합니다."}, {"name": "Legato IR", "description": "이기종 국산 AI 반도체(NPU)와 GPU 생태계 파편화를 줄이기 위해 연구·개발 중인 개방형 저수준 중간 표현(IR) 체계로, 상위 컴파일러 스택과 다양한 실리콘 백엔드 사이의 공통 최적화 계층을 지향합니다."}, {"name": "FLOPs (부동소수점 연산 수) vs FLOP/s (초당 연산 처리율)", "description": "`FLOPs`(소문자 s)는 특정 워크로드가 수행해야 하는 **총 연산 횟수(일감의 양)**이고, `TFLOP/s`(또는 TFLOPS)는 하드웨어가 1초에 처리할 수 있는 **연산 속도**입니다. $M \\times K$와 $K \\times N$ 행렬곱의 총 연산량은 곱셈과 덧셈을 합쳐 $F = 2MNK$ FLOPs입니다."}, {"name": "메모리 이동량 Q (HBM Data Traffic)", "description": "커널 실행 중 오프칩 메모리(HBM/GDDR)에서 읽어온 바이트 수와 기록한 바이트 수의 총합($Q = Q_{\\text{read}} + Q_{\\text{write}}$)입니다. 원소 수가 같더라도 `FP32`(4B), `FP16`/`BF16`(2B), `INT8`(1B) 등 데이터 타입(`dtype`) 크기에 비례해 달라집니다."}, {"name": "Compute-Bound (연산 병목) vs Memory-Bound (메모리 병목)", "description": "연산 시간($t_{\\text{comp}} = F / P_{\\text{peak}}$)이 데이터 이동 시간($t_{\\text{mem}} = Q / \\text{BW}$)보다 길면 **Compute-Bound**, 반대이면 **Memory-Bound**입니다. Vector Add·ReLU·LayerNorm·Softmax·LLM Decode는 대표적인 Memory-Bound 연산이며, 대규모 행렬곱(GEMM)은 타일링을 통해 Compute-Bound 영역에 도달합니다."}, {"name": "HBM (고대역폭 메모리) vs 온칩 SRAM (Shared Memory / VMEM)", "description": "HBM은 커패시터 기반(1T1C) 적층 DRAM으로 수십~수백 GB 용량을 제공하지만 연산 유닛과 멀고 대역폭이 수 TB/s 수준입니다. 반면 칩 내부 SRAM(GPU Shared Memory/Register, TPU VMEM)은 6-트랜지스터(6T) 구조로 용량은 수십 MB 이하로 작지만 수십 TB/s 이상의 초고속 접근을 제공합니다."}, {"name": "Kernel Fusion (커널 결합 / 연산자 퓨전)", "description": "연속된 여러 연산을 하나의 커널로 묶어, 앞 연산의 출력 텐서를 HBM에 저장하지 않고 온칩 레지스터·SRAM 위에서 바로 다음 연산의 입력으로 소비하는 기법입니다. 총 FLOPs는 그대로여도 HBM 왕복 바이트($Q$)와 커널 런치 횟수를 극적으로 줄여 Memory-Bound 구간에서 수 배의 가속을 만듭니다."}, {"name": "Kernel Launch Overhead (커널 런치 오버헤드)", "description": "커널 하나를 디바이스에 시작할 때마다 발생하는 수 마이크로초($\\mu\\text{s}$) 내외의 고정 지연 시간입니다. 작은 텐서에 수십 개의 자잘한 커널을 실행하면 실제 연산·메모리 시간보다 런치 오버헤드가 전체 실행 시간을 지배하게 됩니다."}, {"name": "실효 대역폭 (Effective Memory Bandwidth)", "description": "알고리즘상 꼭 필요한 최소 HBM 읽기·쓰기 바이트 수($Q_{\\text{min}}$)를 실측 커널 시간($t_{\\text{measured}}$)으로 나눈 값($\\text{BW}_{\\text{eff}} = Q_{\\text{min}} / t$)입니다. 하드웨어 피크 대역폭 대비 몇 %를 달성했는지 평가하는 Memory-Bound 커널의 핵심 성적표입니다."}, {"name": "CUDA Graph (그래프 기반 런치 오버헤드 제거)", "description": "수십~수백 개의 작은 커널 호출 순서를 미리 하나의 실행 그래프로 녹화(Capture)해 두었다가, 추론 시 CPU 디스패치 한 번으로 전체 시퀀스를 재생(Replay)함으로써 Python 및 드라이버 런치 오버헤드를 제거하는 런타임 기법입니다."}, {"name": "산술 강도 (Arithmetic Intensity, I = F / Q)", "description": "오프칩 메모리(HBM)에서 데이터 1 Byte를 옮길 때마다 수행하는 부동소수점 연산 수($I = F / Q$, 단위: `FLOP/Byte`)입니다. 데이터 재사용이 많을수록 분모 $Q$가 줄어들어 산술 강도 $I$가 높아집니다."}, {"name": "하드웨어 분기점 (Ridge Point, I*)", "description": "가속기의 피크 연산 성능($P_{\\text{peak}}$)을 피크 메모리 대역폭($\\text{BW}_{\\text{peak}}$)으로 나눈 비율($I^* = P_{\\text{peak}} / \\text{BW}_{\\text{peak}}$)입니다. 예컨대 NVIDIA A100 FP16 Tensor Core(`312 TFLOP/s`, `2.0 TB/s`)의 분기점은 약 `156 FLOP/Byte`이며, 커널의 산술 강도가 $I < I^*$이면 Memory-Bound, $I > I^*$이면 Compute-Bound가 됩니다."}, {"name": "Roofline 성능 상한 모델 (Roofline Performance Model)", "description": "가로축에 산술 강도($I$), 세로축에 달성 가능 성능($P$)을 놓아 대각선 메모리 지붕($I \\times \\text{BW}_{\\text{peak}}$)과 수평 연산 지붕($P_{\\text{peak}}$) 중 더 낮은 값으로 하드웨어 이론 상한을 시각화하는 모델입니다."}, {"name": "2D Block Tiling (2차원 블록 타일링)", "description": "출력 행렬 $C$를 $B_M \\times B_N$ 타일로 나누고, 필요한 $A$($B_M \\times B_K$)와 $B$($B_K \\times B_N$) 조각을 온칩 SRAM(Shared Memory)에 불러와 타일 내부 원소들이 수십~수백 번 공유 재사용하게 만드는 핵심 기법입니다. 정사각 타일 크기 $T$를 쓰면 HBM 읽기량이 약 $1/T$로 줄어들어 산술 강도가 $T$배 상승합니다."}, {"name": "온칩 용량 제약과 점유율 역설 (SRAM Capacity & Occupancy Trade-off)", "description": "타일 크기($B_M, B_N, B_K$)와 파이프라인 단계(`num_stages`)를 무작정 키우면 블록당 요구하는 Shared Memory나 레지스터가 SM 한도를 초과해 컴파일이 실패(`OutOfResources`)하거나, 동시에 상주 가능한 블록 수(Occupancy)가 급감해 지연 은닉 능력이 떨어지는 현상입니다."}, {"name": "SM 워프 점유율 (Warp Occupancy)", "description": "하나의 SM이 하드웨어적으로 동시에 유지할 수 있는 최대 워프 수 대비 현재 활성화된 워프 비율입니다. 메모리 지연 은닉에 도움을 주지만, 점유율 100%가 항상 최고 성능을 뜻하지는 않으며 레지스터·타일 재사용률과의 균형이 더 중요합니다."}, {"name": "FlashAttention (IO-Aware 타일링 어텐션)", "description": "거대한 $N \\times N$ 어텐션 점수 행렬을 HBM에 한 번도 기록하지 않고, $Q, K, V$ 블록을 온칩 SRAM에 타일 단위로 불러와 Online Softmax 보정식과 행렬곱을 단일 융합 커널 안에서 끝내는 대표적인 Roofline·타일링 응용 알고리즘입니다."}, {"name": "SIMT (Single Instruction, Multiple Threads)", "description": "NVIDIA·AMD GPU의 실행 방식으로, 32개(또는 64개) 스레드를 하나의 **워프(Warp)**로 묶어 동일 명령어를 실행하되 각 스레드가 독립된 레지스터와 주소를 가집니다. 워프 스케줄러가 수십 개 워프를 사이클마다 전환해 메모리 지연을 감춥니다."}, {"name": "Systolic Array (시스톨릭 어레이, MXU)", "description": "Google TPU의 행렬 곱셈 유닛(MXU)과 다수 NPU가 채택한 2차원 격자 연산기입니다. 중간 결과를 매번 레지스터나 캐시에 쓰지 않고 인접 연산기(PE)로 심장 박동처럼 직접 흘려보내, 정형 대규모 행렬곱에서 제어 오버헤드와 전력 소모를 대폭 줄입니다."}, {"name": "NPU / LPU (특화 신경망·언어 추론 가속기)", "description": "범용 스레드 제어와 하드웨어 캐시 일관성 회로를 덜어내는 대신 대용량 온칩 SRAM과 컴파일러 정적 스케줄링(DMA + 타일 파이프라인)에 집중한 도메인 특화 가속기입니다. 워크로드 형상이 하드웨어 데이터플로우와 맞을 때 뛰어난 전성비와 예측 가능한 지연 시간을 보입니다."}, {"name": "2:4 Sparsity 스펙시트 함정 (Dense vs Sparse Peak TFLOPS)", "description": "벤더 홍보 자료에 기재된 피크 연산 수치에 `with 2:4 Sparsity` 각주가 붙어 있다면, 일반 밀집(Dense) 모델을 돌릴 때의 실제 이론 상한은 그 **절반(1/2)**입니다. 가속기를 공정하게 비교할 때는 반드시 동일 정밀도(`Dense BF16/FP16` 등)로 정규화해야 합니다."}, {"name": "LLM Prefill (TTFT) vs Decode (TPOT)", "description": "LLM 추론에서 입력 프롬프트 토큰 전체를 한 번에 행렬-행렬 곱(GEMM)으로 처리하는 **Prefill** 단계는 산술 강도가 높아 **Compute-Bound**이며 첫 토큰 지연(`TTFT`)을 좌우합니다. 반면 토큰을 하나씩 생성하며 거대한 가중치와 KV Cache를 매 스텝 읽어야 하는 **Decode** 단계는 산술 강도가 극도로 낮아 **HBM 대역폭(Memory-Bound)**이 생성 속도(`TPOT`)를 결정합니다."}, {"name": "KV Cache & Memory Wall", "description": "자기회귀 디코딩 중 이전 토큰들의 Key·Value 텐서를 재계산하지 않기 위해 HBM에 저장해 두는 캐시입니다. 컨텍스트 길이와 배치 크기가 커질수록 KV Cache 용량과 읽기 트래픽이 폭증하여 가속기 메모리 용량·대역폭 한계(Memory Wall)의 주원인이 됩니다."}, {"name": "양자화 (FP8 · INT8 · Weight-Only W4A16)", "description": "가중치와 활성화를 `FP8`/`INT8`로 낮추면 저정밀도 Tensor Core를 활용해 **Prefill(연산 병목)** 처리량까지 2배 이상 높일 수 있고, 가중치만 4비트로 압축하는 `W4A16`은 HBM 가중치 읽기량($Q$)을 1/4로 줄여 **Decode(대역폭 병목)** 속도를 크게 끌어올립니다."}, {"name": "Triton 블록 프로그래밍 모델 (SPMD Block-Level DSL)", "description": "개별 스레드 인덱스(`threadIdx.x`)를 직접 다루는 CUDA C++와 달리, 프로그래머는 데이터 블록(타일) 단위의 포인터 배열과 연산만 Python(`@triton.jit`)으로 기술하고 블록 내부의 워프 분할·메모리 병합·Shared Memory 배치는 컴파일러에 맡기는 생산적 커널 개발 모델입니다."}, {"name": "tl.program_id · tl.arange · 경계 마스킹 (Boundary Masking)", "description": "`pid = tl.program_id(0)`로 현재 프로그램 인스턴스 번호를 얻고 `offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)`로 원소 오프셋 벡터를 만듭니다. 텐서 길이가 `BLOCK_SIZE`의 배수가 아닐 때 범위 밖 메모리를 건드리지 않도록 `mask = offs < N`을 `tl.load`/`tl.store`에 전달합니다."}, {"name": "리덕션 항등원 패딩 (Neutral Padding: -inf vs 0.0)", "description": "블록 크기를 2의 거듭제곱으로 맞출 때 남는 패딩 칸에 `0.0`을 넣으면, 음수 입력 행의 최댓값(`tl.max`)이 `0`으로 오염되거나 `exp(0) = 1`이 분모 합산에 더해져 Softmax 결과가 틀어집니다. 따라서 최댓값/지수 리덕션 전 패딩 값(`other`)에는 반드시 `-float('inf')`를 지정해야 `exp(-inf) = 0`이 되어 정확도가 보존됩니다."}, {"name": "Fused Softmax & Online Softmax", "description": "분리된 PyTorch 기본 구현에서는 최댓값 추출·뺄셈·지수·합산·나눗셈마다 HBM을 약 `8MN` 바이트 왕복하지만, Triton Fused Softmax는 한 행을 온칩 SRAM/레지스터에 한 번만 읽어와 모든 리덕션을 마치고 결과만 기록(`2MN`)해 HBM 이동량을 1/4로 줄입니다. 행이 온칩 용량보다 길 때는 스트리밍 보정식을 쓰는 Online Softmax로 확장합니다."}, {"name": "2차원 포인터 브로드캐스팅 (2D Pointer Broadcasting)", "description": "Triton에서 `[BM, 1]` 열 벡터와 `[1, BK]` 행 벡터를 더하는 브로드캐스팅 수식만으로 `[BM, BK]` 2차원 메모리 주소 타일 전체를 한 번에 생성하는 관용구입니다. 루프마다 `a_ptrs += BK * stride_ak`처럼 포인터 타일 전체를 K축으로 전진시킵니다."}, {"name": "Grouped Ordering (GROUP_SIZE_M, L2 캐시 재사용)", "description": "출력 타일 크기($B_M, B_N$)를 바꾸지 않고 프로그램 실행 순서(`pid` → `pid_m, pid_n` 매핑)만 `GROUP_SIZE_M`개 행씩 묶어 순회하는 스케줄링 기법입니다. 동시에 실행되는 SM들이 좁은 영역의 $A$ 행 타일과 $B$ 열 타일을 칩 공유 **L2 캐시**에서 함께 재사용하게 만들어 실효 HBM 읽기 트래픽을 크게 줄입니다."}, {"name": "FP32 누산기 (FP32 Accumulator in Mixed-Precision GEMM)", "description": "입력 행렬 $A, B$가 `FP16`이나 `BF16`이더라도 수천 번의 내적 덧셈이 누적되는 동안 정밀도 손실과 오버플로를 막기 위해 누산기(`acc`)는 `FP32` 레지스터로 유지하고, K 루프가 모두 끝난 에필로그 시점에 출력 타입으로 변환해 저장하는 표준 설계입니다."}, {"name": "Software Pipelining (num_stages) & @triton.autotune", "description": "`num_stages`는 현재 타일을 Tensor Core에서 계산하는 동안 다음 $K$ 단계 타일을 HBM에서 Shared Memory로 미리 비동기 복사(`cp.async`)하기 위한 다중 버퍼 단계 수입니다. `@triton.autotune`은 하드웨어마다 다른 최적의 `(BM, BN, BK, num_warps, num_stages)` 조합을 실제 입력 크기에서 벤치마크해 자동 선택합니다."}, {"name": "Shared Memory Bank Conflict & Swizzling (뱅크 충돌 회피)", "description": "GPU Shared Memory는 32개 뱅크로 나뉘어 있어 한 워프의 여러 스레드가 같은 뱅크의 서로 다른 주소를 동시에 읽으면 직렬화(Bank Conflict)되어 대역폭이 급락합니다. Triton 컴파일러는 `TTGIR` 단계에서 행·열 비트를 XOR로 섞는 **Swizzle 레이아웃**을 자동 적용해 충돌 없이 Tensor Core로 데이터를 공급합니다."}, {"name": "TTIR (Triton IR)", "description": "Python `@triton.jit` AST에서 처음 변환되는 하드웨어 독립적 MLIR 방언입니다. `tt.load`, `tt.dot`, `scf.for`처럼 타일/텐서 수준의 연산 의미만 담고 있으며 아직 워프 분배나 Shared Memory 스위즐 정보는 포함하지 않습니다."}, {"name": "TTGIR (TritonGPU IR)", "description": "TTIR에 타겟 GPU 아키텍처 정보를 입힌 핵심 최적화 계층입니다. `#blocked`, `#mma`(Tensor Core 프래그먼트 배치), `#shared`(뱅크 충돌 회피 Swizzle 레이아웃) 인코딩과 `ttg.local_alloc`, 비동기 파이프라인 명령이 이 단계에서 결정됩니다."}, {"name": "LLVM IR · PTX · SASS", "description": "`TTGIR`이 레지스터·포인터 중심의 `LLVM IR`(NVVM)로 내려간 뒤, NVIDIA 가상 어셈블리인 **`PTX`**(`cp.async`, `mma.sync.aligned.m16n8k16...`)를 거쳐 최종적으로 해당 GPU 아키텍처(`sm_80` A100, `sm_120` RTX 5090 등) 실리콘이 직접 실행하는 기계어 **`SASS`**(`HMMA`, `LDGSTS`, `LDS`)로 컴파일됩니다."}]
---


# 📖 AI 컴파일러·GPU 커널 핵심 용어 사전 (43선)

> **『Tensor2Silicon: AI 모델에서 가속기 커널까지』** 전 6장에 등장하는 **AI 실행 스택·메모리 계층·Roofline·타일링·xPU 아키텍처·Triton 및 다단계 IR 핵심 개념 43선**을 한눈에 찾고 해당 장의 본문과 15분 압축 교안으로 바로 이동할 수 있는 기술 레퍼런스입니다.

<div class="t2s-dual-track-shortcut">
  <span>🧭 <strong>처음 방문하셨나요?</strong> 내 직무에 맞는 추천 학습 순서와 자주 묻는 질문부터 확인해 보세요!</span>
  <a href="./faq">❓ 직무별 독서 로드맵 &amp; FAQ 열기 →</a>
</div>

---

## 1. 실행 스택 & 컴파일러 프레임워크 (Execution Stacks)

### AI 실행 스택 5대 계층 (5-Layer AI Execution Stack)
- **영문 표기 / 키워드**: `Model → Graph/IR → Compiler → Runtime → Silicon`
- **핵심 정의**: 텐서 수식 한 줄이 실제 가속기 하드웨어에서 실행되기까지 거치는 다섯 단계(① 모델·텐서 연산, ② 계산 그래프·IR, ③ 컴파일러 최적화, ④ 비동기 런타임, ⑤ 온칩 메모리·실리콘 유닛)를 일컫습니다. 성능 병목이 어느 계층에서 발생하는지 분리 진단하는 핵심 기준점입니다.
- **관련 장 바로가기**: [⚡ Ch.01 압축](../ch01/guide) · [📘 Ch.01 본문](../ch01/)

### Eager 실행 vs 그래프 컴파일 (Eager Mode vs Graph Compilation)
- **영문 표기 / 키워드**: `Define-by-Run vs Ahead/Just-In-Time Graph Capture`
- **핵심 정의**: Eager 모드는 Python 인터프리터가 연산을 만날 때마다 개별 커널을 즉시 호출해 디버깅이 쉽지만 중간 텐서의 HBM 왕복과 런치 오버헤드가 누적됩니다. 반면 그래프 컴파일(`torch.compile`, `jax.jit`)은 전체 연산 흐름을 IR로 먼저 포착해 연산자 결합(Fusion)과 메모리 재배치를 수행합니다.
- **관련 장 바로가기**: [⚡ Ch.01 압축](../ch01/guide) · [📘 Ch.01 본문](../ch01/)

### TorchDynamo & AOTAutograd
- **영문 표기 / 키워드**: `PyTorch 2.0 Bytecode Capture & Ahead-of-Time Autograd`
- **핵심 정의**: `torch.compile`의 프론트엔드로, TorchDynamo가 CPython 프레임 평가 시점에 바이트코드를 분석해 FX 그래프를 추출하고 지원 불가 구문에서는 Graph Break를 일으킵니다. 이어 AOTAutograd가 순전파와 역전파 그래프를 미리 추적해 저수준 기본 연산(PrimTorch/ATen)으로 분해합니다.
- **관련 장 바로가기**: [⚡ Ch.01 압축](../ch01/guide) · [📘 Ch.01 본문](../ch01/)

### TorchInductor
- **영문 표기 / 키워드**: `PyTorch 2.0 Default Compiler Backend`
- **핵심 정의**: PyTorch 2.0의 기본 컴파일러 백엔드로, 분해된 ATen/Prim IR 위에서 루프 수준 스케줄링과 커널 퓨전을 수행한 뒤 GPU 타겟에서는 고성능 **Triton** 커널을, CPU 타겟에서는 C++/OpenMP 코드를 자동 생성합니다.
- **관련 장 바로가기**: [⚡ Ch.01 압축](../ch01/guide) · [📘 Ch.01 본문](../ch01/)

### OpenXLA & StableHLO
- **영문 표기 / 키워드**: `Accelerated Linear Algebra & Portable High-Level Operations IR`
- **핵심 정의**: JAX·TensorFlow·PyTorch/XLA가 공유하는 개방형 ML 컴파일러 생태계입니다. 프레임워크의 연산 그래프를 버전 호환성이 보장되는 `StableHLO` IR로 직렬화한 뒤, XLA 컴파일러가 타겟 GPU·TPU에 맞춘 타일링·퓨전·버퍼 할당 바이너리를 생성합니다.
- **관련 장 바로가기**: [⚡ Ch.01 압축](../ch01/guide) · [📘 Ch.01 본문](../ch01/)

### Modular MAX & Mojo
- **영문 표기 / 키워드**: `MLIR-Native Execution Engine & Systems Programming Language`
- **핵심 정의**: 처음부터 다단계 중간 표현(**MLIR**) 위에서 설계된 통합 추론·컴파일 스택과 시스템 프로그래밍 언어입니다. Python 문법 호환성을 유지하면서도 컴파일 타임 메타프로그래밍과 SIMD·타일 제어를 단일 언어(`Mojo`) 안에서 직접 기술합니다.
- **관련 장 바로가기**: [⚡ Ch.01 압축](../ch01/guide) · [📘 Ch.01 본문](../ch01/)

### Epilogue Fusion (에필로그 결합)
- **영문 표기 / 키워드**: `GEMM + Bias + Activation Single-Kernel Fusion`
- **핵심 정의**: `Y = ReLU(X @ W + b)`처럼 대규모 행렬곱(GEMM) 직후에 뒤따르는 편향 덧셈·활성화 함수를 별도 커널로 분리하지 않고, 누산기 레지스터에 결과가 살아 있을 때 바로 계산해 최종 결과만 HBM에 한 번 기록하는 핵심 최적화입니다.
- **관련 장 바로가기**: [⚡ Ch.01 압축](../ch01/guide) · [📘 Ch.02 본문](../ch02/)

### 비동기 디스패치 & 스트림 (Asynchronous Dispatch & Stream)
- **영문 표기 / 키워드**: `Host-Device Queueing & Synchronization`
- **핵심 정의**: CPU(호스트)가 GPU(디바이스) 작업 큐(Stream)에 커널 실행 명령만 등록하고 완료를 기다리지 않은 채 즉시 다음 Python 줄로 넘어가는 실행 방식입니다. 따라서 GPU 커널 시간을 정확히 측정하려면 반드시 `torch.cuda.synchronize()` 또는 디바이스 이벤트 타이머를 사용해야 합니다.
- **관련 장 바로가기**: [⚡ Ch.01 압축](../ch01/guide) · [⚡ Ch.05 압축](../ch05/guide)

### Legato IR
- **영문 표기 / 키워드**: `Open Low-Level Intermediate Representation for Heterogeneous xPUs`
- **핵심 정의**: 이기종 국산 AI 반도체(NPU)와 GPU 생태계 파편화를 줄이기 위해 연구·개발 중인 개방형 저수준 중간 표현(IR) 체계로, 상위 컴파일러 스택과 다양한 실리콘 백엔드 사이의 공통 최적화 계층을 지향합니다.
- **관련 장 바로가기**: [📖 책 소개](./overview) · [📘 Ch.01 본문](../ch01/)

---

## 2. 커널 실행 시간 & 메모리 계층 (Memory Hierarchy & Bottlenecks)

### FLOPs (부동소수점 연산 수) vs FLOP/s (초당 연산 처리율)
- **영문 표기 / 키워드**: `Floating-Point Operations vs Operations Per Second`
- **핵심 정의**: `FLOPs`(소문자 s)는 특정 워크로드가 수행해야 하는 **총 연산 횟수(일감의 양)**이고, `TFLOP/s`(또는 TFLOPS)는 하드웨어가 1초에 처리할 수 있는 **연산 속도**입니다. $M \times K$와 $K \times N$ 행렬곱의 총 연산량은 곱셈과 덧셈을 합쳐 $F = 2MNK$ FLOPs입니다.
- **관련 장 바로가기**: [⚡ Ch.02 압축](../ch02/guide) · [📘 Ch.02 본문](../ch02/)

### 메모리 이동량 Q (HBM Data Traffic)
- **영문 표기 / 키워드**: `Bytes Read + Bytes Written across Off-Chip Memory`
- **핵심 정의**: 커널 실행 중 오프칩 메모리(HBM/GDDR)에서 읽어온 바이트 수와 기록한 바이트 수의 총합($Q = Q_{\text{read}} + Q_{\text{write}}$)입니다. 원소 수가 같더라도 `FP32`(4B), `FP16`/`BF16`(2B), `INT8`(1B) 등 데이터 타입(`dtype`) 크기에 비례해 달라집니다.
- **관련 장 바로가기**: [⚡ Ch.02 압축](../ch02/guide) · [📘 Ch.02 본문](../ch02/)

### Compute-Bound (연산 병목) vs Memory-Bound (메모리 병목)
- **영문 표기 / 키워드**: `Compute-Limited vs Bandwidth-Limited Execution`
- **핵심 정의**: 연산 시간($t_{\text{comp}} = F / P_{\text{peak}}$)이 데이터 이동 시간($t_{\text{mem}} = Q / \text{BW}$)보다 길면 **Compute-Bound**, 반대이면 **Memory-Bound**입니다. Vector Add·ReLU·LayerNorm·Softmax·LLM Decode는 대표적인 Memory-Bound 연산이며, 대규모 행렬곱(GEMM)은 타일링을 통해 Compute-Bound 영역에 도달합니다.
- **관련 장 바로가기**: [⚡ Ch.02 압축](../ch02/guide) · [📘 Ch.02 본문](../ch02/)

### HBM (고대역폭 메모리) vs 온칩 SRAM (Shared Memory / VMEM)
- **영문 표기 / 키워드**: `Off-Chip 1T1C Stacked DRAM vs On-Chip 6T SRAM`
- **핵심 정의**: HBM은 커패시터 기반(1T1C) 적층 DRAM으로 수십~수백 GB 용량을 제공하지만 연산 유닛과 멀고 대역폭이 수 TB/s 수준입니다. 반면 칩 내부 SRAM(GPU Shared Memory/Register, TPU VMEM)은 6-트랜지스터(6T) 구조로 용량은 수십 MB 이하로 작지만 수십 TB/s 이상의 초고속 접근을 제공합니다.
- **관련 장 바로가기**: [⚡ Ch.02 압축](../ch02/guide) · [🧑‍🔬 박준 물리구조 해부](../ch02/researchers/junpark)

### Kernel Fusion (커널 결합 / 연산자 퓨전)
- **영문 표기 / 키워드**: `Multi-Operator Single-Kernel Execution`
- **핵심 정의**: 연속된 여러 연산을 하나의 커널로 묶어, 앞 연산의 출력 텐서를 HBM에 저장하지 않고 온칩 레지스터·SRAM 위에서 바로 다음 연산의 입력으로 소비하는 기법입니다. 총 FLOPs는 그대로여도 HBM 왕복 바이트($Q$)와 커널 런치 횟수를 극적으로 줄여 Memory-Bound 구간에서 수 배의 가속을 만듭니다.
- **관련 장 바로가기**: [⚡ Ch.02 압축](../ch02/guide) · [⚡ Ch.05 압축](../ch05/guide)

### Kernel Launch Overhead (커널 런치 오버헤드)
- **영문 표기 / 키워드**: `Fixed Per-Kernel Dispatch Latency`
- **핵심 정의**: 커널 하나를 디바이스에 시작할 때마다 발생하는 수 마이크로초($\mu\text{s}$) 내외의 고정 지연 시간입니다. 작은 텐서에 수십 개의 자잘한 커널을 실행하면 실제 연산·메모리 시간보다 런치 오버헤드가 전체 실행 시간을 지배하게 됩니다.
- **관련 장 바로가기**: [⚡ Ch.02 압축](../ch02/guide) · [📘 Ch.02 본문](../ch02/)

### 실효 대역폭 (Effective Memory Bandwidth)
- **영문 표기 / 키워드**: `Achieved Useful Bytes / Measured Kernel Time`
- **핵심 정의**: 알고리즘상 꼭 필요한 최소 HBM 읽기·쓰기 바이트 수($Q_{\text{min}}$)를 실측 커널 시간($t_{\text{measured}}$)으로 나눈 값($\text{BW}_{\text{eff}} = Q_{\text{min}} / t$)입니다. 하드웨어 피크 대역폭 대비 몇 %를 달성했는지 평가하는 Memory-Bound 커널의 핵심 성적표입니다.
- **관련 장 바로가기**: [⚡ Ch.05 압축](../ch05/guide) · [📘 Ch.05 본문](../ch05/)

### CUDA Graph (그래프 기반 런치 오버헤드 제거)
- **영문 표기 / 키워드**: `Static Kernel Sequence Capture & Single-Launch Replay`
- **핵심 정의**: 수십~수백 개의 작은 커널 호출 순서를 미리 하나의 실행 그래프로 녹화(Capture)해 두었다가, 추론 시 CPU 디스패치 한 번으로 전체 시퀀스를 재생(Replay)함으로써 Python 및 드라이버 런치 오버헤드를 제거하는 런타임 기법입니다.
- **관련 장 바로가기**: [⚡ Ch.01 압축](../ch01/guide) · [⚡ Ch.02 압축](../ch02/guide)

---

## 3. Roofline 모델 & 타일링 최적화 (Roofline & Tiling)

### 산술 강도 (Arithmetic Intensity, I = F / Q)
- **영문 표기 / 키워드**: `FLOPs per Byte Transferred from HBM`
- **핵심 정의**: 오프칩 메모리(HBM)에서 데이터 1 Byte를 옮길 때마다 수행하는 부동소수점 연산 수($I = F / Q$, 단위: `FLOP/Byte`)입니다. 데이터 재사용이 많을수록 분모 $Q$가 줄어들어 산술 강도 $I$가 높아집니다.
- **관련 장 바로가기**: [⚡ Ch.03 압축](../ch03/guide) · [📘 Ch.03 본문](../ch03/)

### 하드웨어 분기점 (Ridge Point, I*)
- **영문 표기 / 키워드**: `Peak Compute / Peak Memory Bandwidth`
- **핵심 정의**: 가속기의 피크 연산 성능($P_{\text{peak}}$)을 피크 메모리 대역폭($\text{BW}_{\text{peak}}$)으로 나눈 비율($I^* = P_{\text{peak}} / \text{BW}_{\text{peak}}$)입니다. 예컨대 NVIDIA A100 FP16 Tensor Core(`312 TFLOP/s`, `2.0 TB/s`)의 분기점은 약 `156 FLOP/Byte`이며, 커널의 산술 강도가 $I < I^*$이면 Memory-Bound, $I > I^*$이면 Compute-Bound가 됩니다.
- **관련 장 바로가기**: [⚡ Ch.03 압축](../ch03/guide) · [📘 Ch.03 본문](../ch03/)

### Roofline 성능 상한 모델 (Roofline Performance Model)
- **영문 표기 / 키워드**: `P_attainable = min(P_peak, I × BW_peak)`
- **핵심 정의**: 가로축에 산술 강도($I$), 세로축에 달성 가능 성능($P$)을 놓아 대각선 메모리 지붕($I \times \text{BW}_{\text{peak}}$)과 수평 연산 지붕($P_{\text{peak}}$) 중 더 낮은 값으로 하드웨어 이론 상한을 시각화하는 모델입니다.
- **관련 장 바로가기**: [⚡ Ch.03 압축](../ch03/guide) · [📘 Ch.03 본문](../ch03/)

### 2D Block Tiling (2차원 블록 타일링)
- **영문 표기 / 키워드**: `Output-Stationary / Tile-Based Matrix Multiplication`
- **핵심 정의**: 출력 행렬 $C$를 $B_M \times B_N$ 타일로 나누고, 필요한 $A$($B_M \times B_K$)와 $B$($B_K \times B_N$) 조각을 온칩 SRAM(Shared Memory)에 불러와 타일 내부 원소들이 수십~수백 번 공유 재사용하게 만드는 핵심 기법입니다. 정사각 타일 크기 $T$를 쓰면 HBM 읽기량이 약 $1/T$로 줄어들어 산술 강도가 $T$배 상승합니다.
- **관련 장 바로가기**: [⚡ Ch.03 압축](../ch03/guide) · [⚡ Ch.06 압축](../ch06/guide)

### 온칩 용량 제약과 점유율 역설 (SRAM Capacity & Occupancy Trade-off)
- **영문 표기 / 키워드**: `Shared Memory / Register Limit vs Active Warps per SM`
- **핵심 정의**: 타일 크기($B_M, B_N, B_K$)와 파이프라인 단계(`num_stages`)를 무작정 키우면 블록당 요구하는 Shared Memory나 레지스터가 SM 한도를 초과해 컴파일이 실패(`OutOfResources`)하거나, 동시에 상주 가능한 블록 수(Occupancy)가 급감해 지연 은닉 능력이 떨어지는 현상입니다.
- **관련 장 바로가기**: [⚡ Ch.03 압축](../ch03/guide) · [⚡ Ch.06 압축](../ch06/guide)

### SM 워프 점유율 (Warp Occupancy)
- **영문 표기 / 키워드**: `Active Warps / Maximum Supported Warps per SM`
- **핵심 정의**: 하나의 SM이 하드웨어적으로 동시에 유지할 수 있는 최대 워프 수 대비 현재 활성화된 워프 비율입니다. 메모리 지연 은닉에 도움을 주지만, 점유율 100%가 항상 최고 성능을 뜻하지는 않으며 레지스터·타일 재사용률과의 균형이 더 중요합니다.
- **관련 장 바로가기**: [⚡ Ch.03 압축](../ch03/guide) · [⚡ Ch.06 압축](../ch06/guide)

### FlashAttention (IO-Aware 타일링 어텐션)
- **영문 표기 / 키워드**: `Tiled Online-Softmax Attention Avoiding O(N^2) HBM Materialization`
- **핵심 정의**: 거대한 $N \times N$ 어텐션 점수 행렬을 HBM에 한 번도 기록하지 않고, $Q, K, V$ 블록을 온칩 SRAM에 타일 단위로 불러와 Online Softmax 보정식과 행렬곱을 단일 융합 커널 안에서 끝내는 대표적인 Roofline·타일링 응용 알고리즘입니다.
- **관련 장 바로가기**: [⚡ Ch.03 압축](../ch03/guide) · [⚡ Ch.05 압축](../ch05/guide)

---

## 4. xPU 아키텍처 비교 & LLM 추론 병목 (xPU & LLM Serving)

### SIMT (Single Instruction, Multiple Threads)
- **영문 표기 / 키워드**: `GPU Streaming Multiprocessor Execution Model`
- **핵심 정의**: NVIDIA·AMD GPU의 실행 방식으로, 32개(또는 64개) 스레드를 하나의 **워프(Warp)**로 묶어 동일 명령어를 실행하되 각 스레드가 독립된 레지스터와 주소를 가집니다. 워프 스케줄러가 수십 개 워프를 사이클마다 전환해 메모리 지연을 감춥니다.
- **관련 장 바로가기**: [⚡ Ch.04 압축](../ch04/guide) · [📘 Ch.04 본문](../ch04/)

### Systolic Array (시스톨릭 어레이, MXU)
- **영문 표기 / 키워드**: `2D Spatial MAC Pipeline in Google TPU & NPUs`
- **핵심 정의**: Google TPU의 행렬 곱셈 유닛(MXU)과 다수 NPU가 채택한 2차원 격자 연산기입니다. 중간 결과를 매번 레지스터나 캐시에 쓰지 않고 인접 연산기(PE)로 심장 박동처럼 직접 흘려보내, 정형 대규모 행렬곱에서 제어 오버헤드와 전력 소모를 대폭 줄입니다.
- **관련 장 바로가기**: [⚡ Ch.04 압축](../ch04/guide) · [📘 Ch.04 본문](../ch04/)

### NPU / LPU (특화 신경망·언어 추론 가속기)
- **영문 표기 / 키워드**: `Domain-Specific Neural / Language Processing Unit`
- **핵심 정의**: 범용 스레드 제어와 하드웨어 캐시 일관성 회로를 덜어내는 대신 대용량 온칩 SRAM과 컴파일러 정적 스케줄링(DMA + 타일 파이프라인)에 집중한 도메인 특화 가속기입니다. 워크로드 형상이 하드웨어 데이터플로우와 맞을 때 뛰어난 전성비와 예측 가능한 지연 시간을 보입니다.
- **관련 장 바로가기**: [⚡ Ch.04 압축](../ch04/guide) · [📘 Ch.04 본문](../ch04/)

### 2:4 Sparsity 스펙시트 함정 (Dense vs Sparse Peak TFLOPS)
- **영문 표기 / 키워드**: `Structured Sparsity Spec Sheet Pitfall`
- **핵심 정의**: 벤더 홍보 자료에 기재된 피크 연산 수치에 `with 2:4 Sparsity` 각주가 붙어 있다면, 일반 밀집(Dense) 모델을 돌릴 때의 실제 이론 상한은 그 **절반(1/2)**입니다. 가속기를 공정하게 비교할 때는 반드시 동일 정밀도(`Dense BF16/FP16` 등)로 정규화해야 합니다.
- **관련 장 바로가기**: [⚡ Ch.04 압축](../ch04/guide) · [📘 Ch.04 본문](../ch04/)

### LLM Prefill (TTFT) vs Decode (TPOT)
- **영문 표기 / 키워드**: `Time-To-First-Token (Compute-Bound) vs Time-Per-Output-Token (Memory-Bound)`
- **핵심 정의**: LLM 추론에서 입력 프롬프트 토큰 전체를 한 번에 행렬-행렬 곱(GEMM)으로 처리하는 **Prefill** 단계는 산술 강도가 높아 **Compute-Bound**이며 첫 토큰 지연(`TTFT`)을 좌우합니다. 반면 토큰을 하나씩 생성하며 거대한 가중치와 KV Cache를 매 스텝 읽어야 하는 **Decode** 단계는 산술 강도가 극도로 낮아 **HBM 대역폭(Memory-Bound)**이 생성 속도(`TPOT`)를 결정합니다.
- **관련 장 바로가기**: [⚡ Ch.04 압축](../ch04/guide) · [📘 Ch.04 본문](../ch04/)

### KV Cache & Memory Wall
- **영문 표기 / 키워드**: `Autoregressive Attention Key-Value Tensor Footprint`
- **핵심 정의**: 자기회귀 디코딩 중 이전 토큰들의 Key·Value 텐서를 재계산하지 않기 위해 HBM에 저장해 두는 캐시입니다. 컨텍스트 길이와 배치 크기가 커질수록 KV Cache 용량과 읽기 트래픽이 폭증하여 가속기 메모리 용량·대역폭 한계(Memory Wall)의 주원인이 됩니다.
- **관련 장 바로가기**: [⚡ Ch.04 압축](../ch04/guide) · [📘 Ch.04 본문](../ch04/)

### 양자화 (FP8 · INT8 · Weight-Only W4A16)
- **영문 표기 / 키워드**: `Precision Reduction for Compute & Memory-Bandwidth Acceleration`
- **핵심 정의**: 가중치와 활성화를 `FP8`/`INT8`로 낮추면 저정밀도 Tensor Core를 활용해 **Prefill(연산 병목)** 처리량까지 2배 이상 높일 수 있고, 가중치만 4비트로 압축하는 `W4A16`은 HBM 가중치 읽기량($Q$)을 1/4로 줄여 **Decode(대역폭 병목)** 속도를 크게 끌어올립니다.
- **관련 장 바로가기**: [⚡ Ch.02 압축](../ch02/guide) · [⚡ Ch.04 압축](../ch04/guide)

---

## 5. Triton 커널 프로그래밍 & 다단계 컴파일러 IR (Triton & MLIR)

### Triton 블록 프로그래밍 모델 (SPMD Block-Level DSL)
- **영문 표기 / 키워드**: `Single Program, Multiple Data on Tile Blocks (@triton.jit)`
- **핵심 정의**: 개별 스레드 인덱스(`threadIdx.x`)를 직접 다루는 CUDA C++와 달리, 프로그래머는 데이터 블록(타일) 단위의 포인터 배열과 연산만 Python(`@triton.jit`)으로 기술하고 블록 내부의 워프 분할·메모리 병합·Shared Memory 배치는 컴파일러에 맡기는 생산적 커널 개발 모델입니다.
- **관련 장 바로가기**: [⚡ Ch.05 압축](../ch05/guide) · [📘 Ch.05 본문](../ch05/)

### tl.program_id · tl.arange · 경계 마스킹 (Boundary Masking)
- **영문 표기 / 키워드**: `Block Offset Calculation & Out-of-Bounds Guard`
- **핵심 정의**: `pid = tl.program_id(0)`로 현재 프로그램 인스턴스 번호를 얻고 `offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)`로 원소 오프셋 벡터를 만듭니다. 텐서 길이가 `BLOCK_SIZE`의 배수가 아닐 때 범위 밖 메모리를 건드리지 않도록 `mask = offs < N`을 `tl.load`/`tl.store`에 전달합니다.
- **관련 장 바로가기**: [⚡ Ch.05 압축](../ch05/guide) · [📘 Ch.05 본문](../ch05/)

### 리덕션 항등원 패딩 (Neutral Padding: -inf vs 0.0)
- **영문 표기 / 키워드**: `Safe Padding Values for Softmax Max & Sum Reductions`
- **핵심 정의**: 블록 크기를 2의 거듭제곱으로 맞출 때 남는 패딩 칸에 `0.0`을 넣으면, 음수 입력 행의 최댓값(`tl.max`)이 `0`으로 오염되거나 `exp(0) = 1`이 분모 합산에 더해져 Softmax 결과가 틀어집니다. 따라서 최댓값/지수 리덕션 전 패딩 값(`other`)에는 반드시 `-float('inf')`를 지정해야 `exp(-inf) = 0`이 되어 정확도가 보존됩니다.
- **관련 장 바로가기**: [⚡ Ch.05 압축](../ch05/guide) · [📘 Ch.05 본문](../ch05/)

### Fused Softmax & Online Softmax
- **영문 표기 / 키워드**: `Single-Pass / Single-Kernel Row-Wise Softmax`
- **핵심 정의**: 분리된 PyTorch 기본 구현에서는 최댓값 추출·뺄셈·지수·합산·나눗셈마다 HBM을 약 `8MN` 바이트 왕복하지만, Triton Fused Softmax는 한 행을 온칩 SRAM/레지스터에 한 번만 읽어와 모든 리덕션을 마치고 결과만 기록(`2MN`)해 HBM 이동량을 1/4로 줄입니다. 행이 온칩 용량보다 길 때는 스트리밍 보정식을 쓰는 Online Softmax로 확장합니다.
- **관련 장 바로가기**: [⚡ Ch.05 압축](../ch05/guide) · [🧑‍🔬 박준 Online Softmax](../ch05/researchers/junpark)

### 2차원 포인터 브로드캐스팅 (2D Pointer Broadcasting)
- **영문 표기 / 키워드**: `offs_m[:, None] * stride_m + offs_k[None, :] * stride_k`
- **핵심 정의**: Triton에서 `[BM, 1]` 열 벡터와 `[1, BK]` 행 벡터를 더하는 브로드캐스팅 수식만으로 `[BM, BK]` 2차원 메모리 주소 타일 전체를 한 번에 생성하는 관용구입니다. 루프마다 `a_ptrs += BK * stride_ak`처럼 포인터 타일 전체를 K축으로 전진시킵니다.
- **관련 장 바로가기**: [⚡ Ch.06 압축](../ch06/guide) · [📘 Ch.06 본문](../ch06/)

### Grouped Ordering (GROUP_SIZE_M, L2 캐시 재사용)
- **영문 표기 / 키워드**: `Swizzled Program ID Scheduling for L2 Cache Hit Rate`
- **핵심 정의**: 출력 타일 크기($B_M, B_N$)를 바꾸지 않고 프로그램 실행 순서(`pid` → `pid_m, pid_n` 매핑)만 `GROUP_SIZE_M`개 행씩 묶어 순회하는 스케줄링 기법입니다. 동시에 실행되는 SM들이 좁은 영역의 $A$ 행 타일과 $B$ 열 타일을 칩 공유 **L2 캐시**에서 함께 재사용하게 만들어 실효 HBM 읽기 트래픽을 크게 줄입니다.
- **관련 장 바로가기**: [⚡ Ch.06 압축](../ch06/guide) · [🧑‍🔬 김신곤 L2 손계산](../ch06/researchers/singon)

### FP32 누산기 (FP32 Accumulator in Mixed-Precision GEMM)
- **영문 표기 / 키워드**: `acc = tl.zeros((BM, BN), dtype=tl.float32)`
- **핵심 정의**: 입력 행렬 $A, B$가 `FP16`이나 `BF16`이더라도 수천 번의 내적 덧셈이 누적되는 동안 정밀도 손실과 오버플로를 막기 위해 누산기(`acc`)는 `FP32` 레지스터로 유지하고, K 루프가 모두 끝난 에필로그 시점에 출력 타입으로 변환해 저장하는 표준 설계입니다.
- **관련 장 바로가기**: [⚡ Ch.06 압축](../ch06/guide) · [📘 Ch.06 본문](../ch06/)

### Software Pipelining (num_stages) & @triton.autotune
- **영문 표기 / 키워드**: `Multi-Stage Async Copy Overlap & Empirical Config Search`
- **핵심 정의**: `num_stages`는 현재 타일을 Tensor Core에서 계산하는 동안 다음 $K$ 단계 타일을 HBM에서 Shared Memory로 미리 비동기 복사(`cp.async`)하기 위한 다중 버퍼 단계 수입니다. `@triton.autotune`은 하드웨어마다 다른 최적의 `(BM, BN, BK, num_warps, num_stages)` 조합을 실제 입력 크기에서 벤치마크해 자동 선택합니다.
- **관련 장 바로가기**: [⚡ Ch.06 압축](../ch06/guide) · [📘 Ch.06 본문](../ch06/)

### Shared Memory Bank Conflict & Swizzling (뱅크 충돌 회피)
- **영문 표기 / 키워드**: `XOR Address Swizzling in TTGIR (#shared)`
- **핵심 정의**: GPU Shared Memory는 32개 뱅크로 나뉘어 있어 한 워프의 여러 스레드가 같은 뱅크의 서로 다른 주소를 동시에 읽으면 직렬화(Bank Conflict)되어 대역폭이 급락합니다. Triton 컴파일러는 `TTGIR` 단계에서 행·열 비트를 XOR로 섞는 **Swizzle 레이아웃**을 자동 적용해 충돌 없이 Tensor Core로 데이터를 공급합니다.
- **관련 장 바로가기**: [⚡ Ch.06 압축](../ch06/guide) · [🧑‍🔬 송무복 A100 IR 실측](../ch06/researchers/mbsong)

### TTIR (Triton IR)
- **영문 표기 / 키워드**: `Hardware-Independent MLIR Dialect for Tile Programs`
- **핵심 정의**: Python `@triton.jit` AST에서 처음 변환되는 하드웨어 독립적 MLIR 방언입니다. `tt.load`, `tt.dot`, `scf.for`처럼 타일/텐서 수준의 연산 의미만 담고 있으며 아직 워프 분배나 Shared Memory 스위즐 정보는 포함하지 않습니다.
- **관련 장 바로가기**: [⚡ Ch.06 압축](../ch06/guide) · [📘 Ch.06 본문](../ch06/)

### TTGIR (TritonGPU IR)
- **영문 표기 / 키워드**: `Target-Aware Layout, Warp & Async Pipeline MLIR Dialect`
- **핵심 정의**: TTIR에 타겟 GPU 아키텍처 정보를 입힌 핵심 최적화 계층입니다. `#blocked`, `#mma`(Tensor Core 프래그먼트 배치), `#shared`(뱅크 충돌 회피 Swizzle 레이아웃) 인코딩과 `ttg.local_alloc`, 비동기 파이프라인 명령이 이 단계에서 결정됩니다.
- **관련 장 바로가기**: [⚡ Ch.06 압축](../ch06/guide) · [🧑‍🔬 송무복 A100 IR 실측](../ch06/researchers/mbsong)

### LLVM IR · PTX · SASS
- **영문 표기 / 키워드**: `Low-Level Compiler IR → Virtual GPU ISA → Native Silicon Machine Code`
- **핵심 정의**: `TTGIR`이 레지스터·포인터 중심의 `LLVM IR`(NVVM)로 내려간 뒤, NVIDIA 가상 어셈블리인 **`PTX`**(`cp.async`, `mma.sync.aligned.m16n8k16...`)를 거쳐 최종적으로 해당 GPU 아키텍처(`sm_80` A100, `sm_120` RTX 5090 등) 실리콘이 직접 실행하는 기계어 **`SASS`**(`HMMA`, `LDGSTS`, `LDS`)로 컴파일됩니다.
- **관련 장 바로가기**: [⚡ Ch.06 압축](../ch06/guide) · [🧑‍🔬 박준 RTX 5090 실측](../ch06/researchers/junpark)

---

