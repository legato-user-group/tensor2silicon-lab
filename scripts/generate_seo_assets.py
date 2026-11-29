#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Generates Brand Favicons, Web App Manifest, and 1200x630 OpenGraph Social Preview Cards
for the Tensor2Silicon (T2S) 6-Chapter Technical WebBook.
"""

import json
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

BOOK_DIR = Path("/home/leeyb/t2s/t2s_gitbook")
PUBLIC_DIR = BOOK_DIR / "docs" / "public"
OG_DIR = PUBLIC_DIR / "og"

FONT_BOLD_PATH = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
FONT_REG_PATH = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
KR_INDEX = 1
MONO_INDEX = 6


def load_font(bold: bool, size: int, mono: bool = False) -> ImageFont.FreeTypeFont:
    path = FONT_BOLD_PATH if bold else FONT_REG_PATH
    idx = MONO_INDEX if mono else KR_INDEX
    return ImageFont.truetype(path, size, index=idx)


def wrap_text(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.FreeTypeFont, max_width: int) -> list:
    words = text.split(" ")
    lines = []
    cur = ""
    for w in words:
        cand = w if not cur else f"{cur} {w}"
        bbox = draw.textbbox((0, 0), cand, font=font)
        if (bbox[2] - bbox[0]) <= max_width:
            cur = cand
        else:
            if cur:
                lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def draw_silicon_background(W: int, H: int, accent_rgb: tuple) -> Image.Image:
    img = Image.new("RGBA", (W, H), (9, 15, 31, 255))
    draw = ImageDraw.Draw(img, "RGBA")

    # Subtle vertical & horizontal gradient bands
    for y in range(H):
        t = y / max(H - 1, 1)
        r = int(8 + 8 * (1 - t))
        g = int(14 + 16 * (1 - t))
        b = int(30 + 28 * (1 - t))
        draw.line([(0, y), (W, y)], fill=(r, g, b, 255))

    # Silicon wafer / die grid lines
    grid_color = (59, 130, 246, 22)
    for x in range(0, W, 60):
        draw.line([(x, 0), (x, H)], fill=grid_color, width=1)
    for y in range(0, H, 60):
        draw.line([(0, y), (W, y)], fill=grid_color, width=1)

    # Decorative Roofline / Circuit motif on the right side
    ar, ag, ab = accent_rgb
    for radius, alpha in [(340, 22), (240, 32), (140, 42)]:
        cx, cy = W - 130, 140
        draw.ellipse(
            [cx - radius, cy - radius, cx + radius, cy + radius],
            outline=(ar, ag, ab, alpha),
            width=2
        )

    # Stylized Roofline curve in top-right corner
    pts = [(W - 380, 260), (W - 220, 105), (W - 45, 105)]
    draw.line(pts, fill=(ar, ag, ab, 95), width=4)
    draw.ellipse([W - 227, 98, W - 213, 112], fill=(ar, ag, ab, 180))

    # Top accent bar
    draw.rectangle([0, 0, W, 8], fill=(ar, ag, ab, 255))

    # Outer subtle frame
    draw.rounded_rectangle([24, 24, W - 25, H - 25], radius=22, outline=(148, 163, 184, 42), width=2)
    return img


def render_og_card(
    filename: str,
    eyebrow: str,
    title: str,
    subtitle: str,
    tags: list,
    author_line: str = "대표 저자 & 본문 집필: 이영빈 (Youngbin Lee · @yblee110)",
    accent: tuple = (59, 130, 246),
):
    W, H = 1200, 630
    img = draw_silicon_background(W, H, accent)
    draw = ImageDraw.Draw(img, "RGBA")

    f_brand = load_font(bold=True, size=22, mono=True)
    f_eyebrow = load_font(bold=True, size=23)
    f_title = load_font(bold=True, size=50)
    f_sub = load_font(bold=False, size=27)
    f_tag = load_font(bold=True, size=20, mono=True)
    f_footer_b = load_font(bold=True, size=22)
    f_footer_r = load_font(bold=False, size=20, mono=True)

    pad_x = 68

    # Top brand header + Eyebrow pill
    ar, ag, ab = accent
    eb_bbox = draw.textbbox((0, 0), eyebrow, font=f_eyebrow)
    eb_w = eb_bbox[2] - eb_bbox[0] + 36
    eb_h = 46
    draw.rounded_rectangle(
        [pad_x, 62, pad_x + eb_w, 62 + eb_h],
        radius=23,
        fill=(ar, ag, ab, 45),
        outline=(ar, ag, ab, 190),
        width=2,
    )
    draw.text((pad_x + 18, 68), eyebrow, font=f_eyebrow, fill=(240, 249, 255, 255))

    brand_txt = "TENSOR2SILICON WEBBOOK"
    b_bbox = draw.textbbox((0, 0), brand_txt, font=f_brand)
    draw.text((W - pad_x - (b_bbox[2] - b_bbox[0]), 72), brand_txt, font=f_brand, fill=(148, 163, 184, 220))

    # Main Title (up to 2 lines)
    y_cursor = 138
    title_lines = wrap_text(draw, title, f_title, W - pad_x * 2 - 40)
    if len(title_lines) > 2:
        f_title = load_font(bold=True, size=44)
        title_lines = wrap_text(draw, title, f_title, W - pad_x * 2 - 20)[:2]

    for line in title_lines:
        draw.text((pad_x, y_cursor), line, font=f_title, fill=(255, 255, 255, 255))
        y_cursor += 68

    # Subtitle (up to 2 lines, auto-scaling font if long)
    y_cursor += 12
    sub_lines = wrap_text(draw, subtitle, f_sub, W - pad_x * 2 - 30)
    if len(sub_lines) > 2:
        f_sub = load_font(bold=False, size=23)
        sub_lines = wrap_text(draw, subtitle, f_sub, W - pad_x * 2 - 20)[:2]
    for line in sub_lines:
        draw.text((pad_x, y_cursor), line, font=f_sub, fill=(203, 213, 225, 240))
        y_cursor += 40

    # Keyword pills row
    tag_y = 428
    tx = pad_x
    for tag in tags[:5]:
        tb = draw.textbbox((0, 0), tag, font=f_tag)
        tw = tb[2] - tb[0] + 28
        if tx + tw > W - pad_x:
            break
        draw.rounded_rectangle(
            [tx, tag_y, tx + tw, tag_y + 40],
            radius=10,
            fill=(30, 41, 59, 215),
            outline=(100, 116, 139, 120),
            width=1,
        )
        draw.text((tx + 14, tag_y + 7), tag, font=f_tag, fill=(147, 197, 253, 255))
        tx += tw + 12

    # Bottom divider & Author / URL bar
    draw.line([(pad_x, 502), (W - pad_x, 502)], fill=(71, 85, 105, 130), width=1)

    # T2S Chip Badge on bottom left
    draw.rounded_rectangle([pad_x, 524, pad_x + 54, 578], radius=12, fill=(ar, ag, ab, 235))
    f_chip = load_font(bold=True, size=21, mono=True)
    draw.text((pad_x + 8, 537), "T2S", font=f_chip, fill=(255, 255, 255, 255))

    draw.text((pad_x + 70, 524), author_line, font=f_footer_b, fill=(248, 250, 252, 255))
    draw.text(
        (pad_x + 70, 555),
        "legato-user-group.github.io/tensor2silicon-lab  ·  ModuLabs T2S Lab (Apache-2.0)",
        font=f_footer_r,
        fill=(148, 163, 184, 225),
    )

    OG_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OG_DIR / filename
    img.convert("RGB").save(out_path, format="PNG", optimize=True)


def generate_favicons_and_manifest():
    PUBLIC_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Crisp vector favicon.svg
    svg_content = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 128 128">
  <defs>
    <linearGradient id="bg" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#1d4ed8"/>
      <stop offset="55%" stop-color="#2563eb"/>
      <stop offset="100%" stop-color="#0ea5e9"/>
    </linearGradient>
  </defs>
  <rect x="8" y="8" width="112" height="112" rx="26" fill="url(#bg)"/>
  <rect x="18" y="18" width="92" height="92" rx="18" fill="none" stroke="rgba(255,255,255,0.28)" stroke-width="3"/>
  <path d="M28 92 L58 46 L100 46" fill="none" stroke="#34d399" stroke-width="6" stroke-linecap="round" stroke-linejoin="round" opacity="0.85"/>
  <circle cx="58" cy="46" r="5" fill="#34d399"/>
  <text x="64" y="84" text-anchor="middle" font-family="ui-monospace, SFMono-Regular, Menlo, monospace" font-weight="900" font-size="40" fill="#ffffff" letter-spacing="-1">T2S</text>
</svg>
"""
    (PUBLIC_DIR / "favicon.svg").write_text(svg_content, encoding="utf-8")

    # 2. High-res master 512x512 PNG icon rendered via Pillow
    S = 512
    icon = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    d = ImageDraw.Draw(icon, "RGBA")
    # Rounded chip background
    d.rounded_rectangle([16, 16, S - 16, S - 16], radius=108, fill=(29, 78, 216, 255))
    d.rounded_rectangle([36, 36, S - 36, S - 36], radius=90, fill=(37, 99, 235, 255))
    d.rounded_rectangle(
        [62, 62, S - 62, S - 62], radius=68, outline=(255, 255, 255, 85), width=8
    )
    # Stylized Roofline accent at top
    d.line([(116, 210), (228, 118), (396, 118)], fill=(52, 211, 153, 240), width=20)
    d.ellipse([212, 102, 244, 134], fill=(52, 211, 153, 255))
    # T2S monogram
    f_icon = load_font(bold=True, size=176, mono=True)
    tb = d.textbbox((0, 0), "T2S", font=f_icon)
    tw = tb[2] - tb[0]
    d.text(((S - tw) // 2, 198), "T2S", font=f_icon, fill=(255, 255, 255, 255))

    icon.save(PUBLIC_DIR / "favicon-512x512.png", format="PNG", optimize=True)
    icon.resize((192, 192), Image.Resampling.LANCZOS).save(
        PUBLIC_DIR / "favicon-192x192.png", format="PNG", optimize=True
    )
    icon.resize((180, 180), Image.Resampling.LANCZOS).save(
        PUBLIC_DIR / "apple-touch-icon.png", format="PNG", optimize=True
    )
    icon.resize((48, 48), Image.Resampling.LANCZOS).save(
        PUBLIC_DIR / "favicon-48x48.png", format="PNG", optimize=True
    )
    icon.save(
        PUBLIC_DIR / "favicon.ico",
        format="ICO",
        sizes=[(16, 16), (32, 32), (48, 48)],
    )

    # 3. Web App Manifest
    manifest = {
        "name": "Tensor2Silicon: AI 모델에서 가속기 커널까지",
        "short_name": "Tensor2Silicon",
        "description": "PyTorch·Transformer 수식에서 그래프(IR), 컴파일러, 런타임, GPU·TPU·NPU 실리콘 명령어까지 연결하는 전 6장 완결 기술 웹북 (집필: 이영빈)",
        "start_url": "/tensor2silicon-lab/",
        "scope": "/tensor2silicon-lab/",
        "display": "standalone",
        "background_color": "#090f1f",
        "theme_color": "#2563eb",
        "lang": "ko-KR",
        "icons": [
            {"src": "/tensor2silicon-lab/favicon-48x48.png", "sizes": "48x48", "type": "image/png"},
            {"src": "/tensor2silicon-lab/favicon-192x192.png", "sizes": "192x192", "type": "image/png"},
            {"src": "/tensor2silicon-lab/favicon-512x512.png", "sizes": "512x512", "type": "image/png"},
        ],
    }
    (PUBLIC_DIR / "site.webmanifest").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def generate_all_og_cards():
    BLUE = (59, 130, 246)
    EMERALD = (16, 185, 129)
    INDIGO = (99, 102, 241)
    AMBER = (245, 158, 11)

    render_og_card(
        "og-home.png",
        "전 6장 완결 기술 웹북 · 듀얼 트랙 (15분 압축 + 심화 본문)",
        "Tensor2Silicon: AI 모델에서 가속기 커널까지",
        "PyTorch·Transformer 수식이 그래프(IR)·컴파일러·런타임을 거쳐 GPU·TPU·NPU 실리콘 명령어에 도달하는 전 과정 완전 해부",
        ["torch.compile", "OpenXLA", "Roofline & Tiling", "Triton DSL", "TTIR→SASS"],
        accent=BLUE,
    )

    render_og_card(
        "og-overview.png",
        "BOOK PREFACE & ARCHITECTURE · 책 소개",
        "모델에서 실리콘까지 5대 실행 스택 아키텍처",
        "모델 수식 → 그래프·IR → 컴파일러 → 비동기 런타임 → 온칩 메모리와 실리콘 명령어까지 관통하는 핵심 프레임워크",
        ["5-Layer Stack", "Quantitative", "Active Learning", "Legato IR", "Apache-2.0"],
        accent=INDIGO,
    )

    render_og_card(
        "og-contributors.png",
        "AUTHORS & RESEARCHERS · 저자 및 연구진",
        "대표 저자 이영빈(yblee) & 공동 연구진 아카이브",
        "전 6장 본문·압축 교안 집필진과 NVIDIA A100 · RTX 5090 · RTX 4070 · TPU 실측 검증 연구진 소개",
        ["이영빈 (yblee)", "송무복", "김신곤", "박준", "김인조 · 이재형"],
        accent=INDIGO,
    )

    render_og_card(
        "og-glossary.png",
        "TECHNICAL GLOSSARY · 핵심 용어 사전",
        "AI 컴파일러 · GPU 커널 핵심 용어 사전 (42선)",
        "산술 강도(Arithmetic Intensity), Roofline, Tiling, TorchInductor, StableHLO, Triton, TTIR·TTGIR·PTX·SASS 한눈에 정리",
        ["Roofline", "Tiling", "Triton", "MLIR / IR", "GPU · TPU · NPU"],
        accent=EMERALD,
    )

    render_og_card(
        "og-faq.png",
        "FAQ & READING ROADMAP · 독서 로드맵",
        "자주 묻는 질문 14선 & 직무별 학습 로드맵",
        "모델·서빙 엔지니어부터 컴파일러·AI 반도체 엔지니어까지, 실무 질문 해답과 90분 핵심 완주 가이드",
        ["90분 완주 코스", "LLM 서빙 병목", "Triton vs CUDA", "xPU 비교법", "스터디 가이드"],
        accent=AMBER,
    )

    chapters = [
        (
            1,
            "모델에서 실리콘까지",
            "PyTorch 2.0(torch.compile), JAX·OpenXLA, Modular MAX·Mojo 5대 실행 계층 비교와 Epilogue Fusion 손계산",
            ["torch.compile", "TorchInductor", "OpenXLA", "Modular MAX", "Epilogue Fusion"],
        ),
        (
            2,
            "커널의 시간은 어디에서 소비되는가",
            "연산 시간(F/P) vs 메모리 이동 시간(Q/BW), 6T SRAM·HBM 물리 계층, Vector Add와 Kernel Fusion 정량 분석",
            ["Memory-Bound", "Compute-Bound", "SRAM vs HBM", "Kernel Fusion", "Launch Overhead"],
        ),
        (
            3,
            "Roofline과 Tiling",
            "산술 강도(I = F/Q)와 하드웨어 분기점(I*), 2D 타일 온칩 재사용을 통한 HBM 트래픽 절감 및 SRAM 용량 한계",
            ["I = F / Q", "Ridge Point I*", "2D Tiling", "Shared Memory", "Data Reuse"],
        ),
        (
            4,
            "xPU를 어떻게 비교할 것인가",
            "GPU(SIMT)·TPU(Systolic Array)·NPU 아키텍처 대조, Sparsity 스펙 함정 해독, LLM Prefill(TTFT) vs Decode(TPOT)",
            ["GPU vs TPU", "Systolic Array", "SIMT", "Prefill · Decode", "KV Cache Bandwidth"],
        ),
        (
            5,
            "Python에서 Triton 커널로",
            "SPMD 1D 블록 포인터(tl.arange), 경계 마스킹(-inf), 온칩 행 리덕션 기반 Fused Softmax 구현 및 대역폭 검증",
            ["@triton.jit", "tl.arange", "Mask -inf", "Fused Softmax", "4x HBM 절감"],
        ),
        (
            6,
            "Tiled MatMul과 컴파일 과정",
            "2D 타일 행렬곱 커널, L2 캐시 Grouped Ordering, Autotune, TTIR → TTGIR → LLVM IR → PTX → SASS 실측 해부",
            ["2D Tiled GEMM", "GROUP_SIZE_M", "Autotune", "TTIR → TTGIR", "PTX · SASS · MMA"],
        ),
    ]

    for ch, title, sub, tags in chapters:
        render_og_card(
            f"og-ch0{ch}.png",
            f"CHAPTER 0{ch}  ·  전체 심화 본문 & 5단계 능동 학습",
            f"Ch.0{ch} {title}",
            sub,
            tags,
            accent=BLUE,
        )
        render_og_card(
            f"og-ch0{ch}-guide.png",
            f"CHAPTER 0{ch}  ·  15분 핵심 압축 교안 (Core Digest)",
            f"[15분 압축] Ch.0{ch} {title}",
            f"{sub} — 핵심 수식·비교표·손계산·코드 15분 요약",
            tags,
            accent=EMERALD,
        )
        render_og_card(
            f"og-ch0{ch}-res.png",
            f"CHAPTER 0{ch}  ·  연구진 심화 분석 & 하드웨어 실측",
            f"[심화 실측] Ch.0{ch} {title}",
            "A100 · RTX 5090 · RTX 4070 실측 벤치마크, 수식 유도 및 컴파일러 IR 교차 검증 아카이브",
            tags,
            author_line="Tensor2Silicon 연구진 실측 아카이브 · 총괄 및 본문 집필: 이영빈 (@yblee110)",
            accent=INDIGO,
        )


if __name__ == "__main__":
    generate_favicons_and_manifest()
    generate_all_og_cards()
    print("Successfully generated favicons, site.webmanifest, and 23 OpenGraph 1200x630 PNG cards!")
