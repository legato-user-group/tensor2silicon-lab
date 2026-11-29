import { defineConfig } from 'vitepress'
import { withMermaid } from 'vitepress-plugin-mermaid'

const base = process.env.VITEPRESS_BASE || '/'
const SITE_URL = 'https://legato-user-group.github.io/tensor2silicon-lab'

const CHAPTER_TITLES: Record<number, string> = {
  1: 'Chapter 01 · 모델에서 실리콘까지',
  2: 'Chapter 02 · 커널의 시간은 어디에서 소비되는가',
  3: 'Chapter 03 · Roofline과 Tiling',
  4: 'Chapter 04 · xPU를 어떻게 비교할 것인가',
  5: 'Chapter 05 · Python에서 Triton 커널로',
  6: 'Chapter 06 · Tiled MatMul과 컴파일 과정'
}

function resolveOgImage(rel: string): string {
  if (rel === 'index.md') return `${SITE_URL}/og/og-home.png`
  if (rel === 'intro/overview.md') return `${SITE_URL}/og/og-overview.png`
  if (rel === 'intro/contributors.md') return `${SITE_URL}/og/og-contributors.png`
  if (rel === 'intro/glossary.md') return `${SITE_URL}/og/og-glossary.png`
  if (rel === 'intro/faq.md') return `${SITE_URL}/og/og-faq.png`

  const chMatch = rel.match(/^ch0([1-6])\/(.+)$/)
  if (chMatch) {
    const ch = chMatch[1]
    const rest = chMatch[2]
    if (rest === 'index.md') return `${SITE_URL}/og/og-ch0${ch}.png`
    if (rest === 'guide.md') return `${SITE_URL}/og/og-ch0${ch}-guide.png`
    return `${SITE_URL}/og/og-ch0${ch}-res.png`
  }
  return `${SITE_URL}/og/og-home.png`
}

export default withMermaid(
  defineConfig({
    base,
    lang: 'ko-KR',
    title: 'Tensor2Silicon',
    description:
      'AI 모델에서 가속기 커널까지 — 실행 스택·Roofline·타일링·Triton·다단계 IR 기술 웹북 (집필: 이영빈 · yblee)',
    ignoreDeadLinks: true,
    lastUpdated: true,

    sitemap: {
      hostname: `${SITE_URL}/`,
      transformItems(items) {
        const nowIso = new Date().toISOString()
        return items
          .filter((item) => !item.url.includes('404'))
          .map((item) => ({
            ...item,
            lastmod: item.lastmod || nowIso
          }))
      }
    },

    head: [
      [
        'meta',
        {
          name: 'google-site-verification',
          content: 'vYe_KN_4ttea3nb5A3jkXvrJkbnn2GKhQtAV9q8V8bY'
        }
      ],
      ['link', { rel: 'icon', type: 'image/svg+xml', href: `${base}favicon.svg` }],
      ['link', { rel: 'icon', type: 'image/png', sizes: '48x48', href: `${base}favicon-48x48.png` }],
      ['link', { rel: 'icon', type: 'image/png', sizes: '192x192', href: `${base}favicon-192x192.png` }],
      ['link', { rel: 'shortcut icon', href: `${base}favicon.ico` }],
      ['link', { rel: 'apple-touch-icon', sizes: '180x180', href: `${base}apple-touch-icon.png` }],
      ['link', { rel: 'manifest', href: `${base}site.webmanifest` }],
      ['meta', { name: 'theme-color', content: '#2563eb' }],
      [
        'link',
        {
          rel: 'alternate',
          type: 'application/rss+xml',
          title: 'Tensor2Silicon: AI 모델에서 가속기 커널까지 RSS Feed',
          href: `${SITE_URL}/feed.xml`
        }
      ],
      [
        'link',
        {
          rel: 'alternate',
          type: 'text/plain',
          title: 'Tensor2Silicon LLMs Index',
          href: `${SITE_URL}/llms.txt`
        }
      ],
      ['meta', { name: 'author', content: '이영빈 (Youngbin Lee, yblee)' }],
      [
        'meta',
        {
          name: 'keywords',
          content:
            'Tensor2Silicon, T2S Lab, 이영빈, Youngbin Lee, yblee, 모두의연구소, AI 모델에서 가속기 커널까지, AI 가속기, GPU 커널, Triton, Roofline, Tiling, 산술 강도, Arithmetic Intensity, FlashAttention, torch.compile, TorchInductor, JAX, OpenXLA, StableHLO, Modular MAX, Mojo, MLIR, TTIR, TTGIR, PTX, SASS, NPU, TPU, Systolic Array, SIMT, LLM 서빙, Prefill, Decode, KV Cache, Legato IR'
        }
      ],
      ['meta', { property: 'og:site_name', content: 'Tensor2Silicon: AI 모델에서 가속기 커널까지' }],
      ['meta', { property: 'og:locale', content: 'ko_KR' }],
      ['meta', { name: 'twitter:card', content: 'summary_large_image' }]
    ],

    transformHead({ pageData }) {
      const rel = pageData.relativePath || ''
      const isHome = rel === 'index.md'
      const is404 = rel === '404.md'
      let subPath = ''
      if (!isHome) {
        if (rel.endsWith('/index.md')) {
          subPath = rel.slice(0, -'index.md'.length)
        } else {
          subPath = rel.replace(/\.md$/, '.html')
        }
      }
      const canonicalUrl = `${SITE_URL}/${subPath}`
      const ogImage = resolveOgImage(rel)

      const robotsContent =
        (pageData.frontmatter.robots as string) ||
        'index, follow, max-image-preview:large, max-snippet:-1, max-video-preview:-1'

      const rawTitle = (pageData.frontmatter.title as string) || pageData.title || 'Tensor2Silicon'
      const pageTitle = isHome
        ? 'Tensor2Silicon: AI 모델에서 가속기 커널까지 | 실행 스택·Roofline·타일링·Triton 웹북 (이영빈)'
        : `${rawTitle} | Tensor2Silicon`
      const pageDesc =
        (pageData.frontmatter.description as string) ||
        pageData.description ||
        'AI 모델에서 가속기 커널까지 — 실행 스택·Roofline·타일링·Triton·다단계 IR 기술 웹북 (집필: 이영빈 · yblee)'

      const leadAuthor = {
        '@type': 'Person',
        name: '이영빈 (Youngbin Lee)',
        alternateName: ['Youngbin Lee', 'yblee', '이영빈'],
        url: 'https://github.com/yblee110',
        sameAs: ['https://github.com/yblee110']
      }

      const authorEntity = pageData.frontmatter.researcherName
        ? {
            '@type': 'Person',
            name: String(pageData.frontmatter.researcherName)
          }
        : leadAuthor

      const publisherOrg = {
        '@type': 'Organization',
        name: 'Legato User Group & ModuLabs T2S Lab',
        url: 'https://github.com/legato-user-group/tensor2silicon-lab',
        logo: {
          '@type': 'ImageObject',
          url: `${SITE_URL}/favicon-512x512.png`
        }
      }

      const headTags: Array<[string, Record<string, string>, string?]> = [
        ['meta', { name: 'robots', content: robotsContent }],
        ['link', { rel: 'canonical', href: canonicalUrl }],
        ['meta', { property: 'og:type', content: isHome ? 'book' : 'article' }],
        ['meta', { property: 'og:title', content: pageTitle }],
        ['meta', { property: 'og:description', content: pageDesc }],
        ['meta', { property: 'og:url', content: canonicalUrl }],
        ['meta', { property: 'og:image', content: ogImage }],
        ['meta', { property: 'og:image:secure_url', content: ogImage }],
        ['meta', { property: 'og:image:type', content: 'image/png' }],
        ['meta', { property: 'og:image:width', content: '1200' }],
        ['meta', { property: 'og:image:height', content: '630' }],
        ['meta', { property: 'og:image:alt', content: rawTitle }],
        ['meta', { name: 'twitter:title', content: pageTitle }],
        ['meta', { name: 'twitter:description', content: pageDesc }],
        ['meta', { name: 'twitter:image', content: ogImage }]
      ]

      if (!is404) {
        const graphNodes: Record<string, unknown>[] = []

        if (isHome) {
          const chapterParts = [1, 2, 3, 4, 5, 6].map((n) => ({
            '@type': 'Chapter',
            position: n,
            name: CHAPTER_TITLES[n],
            url: `${SITE_URL}/ch0${n}/`
          }))

          graphNodes.push(
            {
              '@type': 'WebSite',
              '@id': `${SITE_URL}/#website`,
              name: 'Tensor2Silicon: AI 모델에서 가속기 커널까지',
              alternateName: ['Tensor2Silicon', 'T2S Lab', 'From Tensor to Silicon'],
              url: `${SITE_URL}/`,
              inLanguage: 'ko-KR',
              publisher: publisherOrg
            },
            {
              '@type': 'Book',
              '@id': `${SITE_URL}/#book`,
              name: 'Tensor2Silicon: AI 모델에서 가속기 커널까지',
              alternateName: 'From Tensor to Silicon',
              description: pageDesc,
              url: `${SITE_URL}/`,
              inLanguage: 'ko-KR',
              bookFormat: 'https://schema.org/EBook',
              isAccessibleForFree: true,
              license: 'https://www.apache.org/licenses/LICENSE-2.0',
              image: ogImage,
              author: leadAuthor,
              publisher: publisherOrg,
              numberOfPages: 6,
              hasPart: chapterParts,
              about: [
                'AI Accelerators',
                'GPU Kernel Optimization',
                'Triton DSL',
                'Roofline Model & Tiling',
                'MLIR Compiler',
                'PyTorch torch.compile & TorchInductor',
                'OpenXLA & StableHLO'
              ]
            },
            {
              '@type': 'Course',
              '@id': `${SITE_URL}/#course`,
              name: 'Tensor2Silicon: AI 모델에서 가속기 커널까지 (전 6장 실전 커리큘럼)',
              description: pageDesc,
              url: `${SITE_URL}/`,
              inLanguage: 'ko-KR',
              isAccessibleForFree: true,
              provider: publisherOrg,
              creator: leadAuthor,
              teaches: [
                'AI 실행 스택 5대 계층 (torch.compile, OpenXLA, Modular MAX)',
                '커널 실행 시간 분해와 Memory-Bound vs Compute-Bound 진단',
                '산술 강도(I = F/Q), Roofline 모델과 2D 타일링 손계산',
                'GPU(SIMT) vs TPU(Systolic Array) vs NPU 비교와 LLM 추론 병목',
                'Triton 블록 프로그래밍과 Fused Softmax 구현',
                '2D Tiled MatMul과 TTIR → TTGIR → LLVM IR → PTX → SASS 컴파일 해부'
              ]
            }
          )
        } else {
          // BreadcrumbList for all subpages
          const chNum = Number(pageData.frontmatter.chapterNum || 0)
          const trackType = String(pageData.frontmatter.trackType || '')
          const crumbs: Array<{ name: string; item: string }> = [
            { name: 'Tensor2Silicon 홈', item: `${SITE_URL}/` }
          ]
          if (chNum >= 1 && chNum <= 6) {
            if (trackType === 'main') {
              crumbs.push({ name: CHAPTER_TITLES[chNum], item: canonicalUrl })
            } else {
              crumbs.push({ name: CHAPTER_TITLES[chNum], item: `${SITE_URL}/ch0${chNum}/` })
              crumbs.push({ name: rawTitle, item: canonicalUrl })
            }
          } else {
            crumbs.push({ name: rawTitle, item: canonicalUrl })
          }

          graphNodes.push({
            '@type': 'BreadcrumbList',
            itemListElement: crumbs.map((c, idx) => ({
              '@type': 'ListItem',
              position: idx + 1,
              name: c.name,
              item: c.item
            }))
          })

          const articleNode: Record<string, unknown> = {
            '@type': chNum ? ['TechArticle', 'LearningResource'] : 'TechArticle',
            headline: pageTitle,
            name: rawTitle,
            description: pageDesc,
            url: canonicalUrl,
            mainEntityOfPage: canonicalUrl,
            inLanguage: 'ko-KR',
            isAccessibleForFree: true,
            license: 'https://www.apache.org/licenses/LICENSE-2.0',
            image: ogImage,
            author: authorEntity,
            publisher: publisherOrg,
            isPartOf: {
              '@type': 'Book',
              '@id': `${SITE_URL}/#book`,
              name: 'Tensor2Silicon: AI 모델에서 가속기 커널까지',
              url: `${SITE_URL}/`
            }
          }
          if (trackType === 'digest') {
            articleNode.timeRequired = 'PT15M'
            articleNode.learningResourceType = 'Core Digest / Summary'
          } else if (trackType === 'main') {
            articleNode.timeRequired = 'PT45M'
            articleNode.learningResourceType = 'Chapter Textbook & Interactive Exercises'
          }
          if (pageData.lastUpdated) {
            articleNode.dateModified = new Date(pageData.lastUpdated).toISOString()
          }
          graphNodes.push(articleNode)

          if (
            pageData.frontmatter.pageSchemaType === 'faq' &&
            Array.isArray(pageData.frontmatter.faqItems)
          ) {
            graphNodes.push({
              '@type': 'FAQPage',
              mainEntity: (
                pageData.frontmatter.faqItems as Array<{ q: string; a: string }>
              ).map((qa) => ({
                '@type': 'Question',
                name: qa.q,
                acceptedAnswer: {
                  '@type': 'Answer',
                  text: qa.a
                }
              }))
            })
          }

          if (
            pageData.frontmatter.pageSchemaType === 'glossary' &&
            Array.isArray(pageData.frontmatter.glossaryTerms)
          ) {
            graphNodes.push({
              '@type': 'DefinedTermSet',
              name: 'Tensor2Silicon AI 컴파일러·GPU 커널 핵심 용어 사전',
              description: pageDesc,
              url: canonicalUrl,
              inLanguage: 'ko-KR',
              hasDefinedTerm: (
                pageData.frontmatter.glossaryTerms as Array<{ name: string; description: string }>
              ).map((t) => ({
                '@type': 'DefinedTerm',
                name: t.name,
                description: t.description,
                inDefinedTermSet: canonicalUrl
              }))
            })
          }
        }

        headTags.push([
          'script',
          { type: 'application/ld+json' },
          JSON.stringify({
            '@context': 'https://schema.org',
            '@graph': graphNodes
          })
        ])
      }

      return headTags
    },

    markdown: {
      math: true,
      lineNumbers: false,
      anchor: {
        slugify: (str: string) =>
          str
            .trim()
            .toLowerCase()
            .replace(/[^\p{L}\p{N}\s-]/gu, '')
            .replace(/\s+/g, '-')
            .replace(/-+/g, '-')
      },
      languageAlias: {
        cuda: 'cpp',
        mlir: 'cpp',
        llvm: 'asm',
        ptx: 'asm',
        sass: 'asm'
      }
    },

    themeConfig: {
      logo: { src: '/favicon.svg', alt: 'Tensor2Silicon 로고' },
      nav: [
        { text: '🏠 홈', link: '/' },
        {
          text: '🧭 시작 가이드 & 사전',
          items: [
            { text: '📖 책 소개 & 5대 실행 스택', link: '/intro/overview' },
            { text: '❓ 독서 로드맵 & FAQ (14선)', link: '/intro/faq' },
            { text: '🔤 핵심 용어 사전 (42선)', link: '/intro/glossary' },
            { text: '✍️ 대표 저자 & 연구진', link: '/intro/contributors' }
          ]
        },
        {
          text: '📚 전체 목차 (1장 ~ 6장)',
          items: [
            { text: 'Chapter 01 · 모델에서 실리콘까지', link: '/ch01/' },
            { text: 'Chapter 02 · 커널의 시간은 어디에서 소비되는가', link: '/ch02/' },
            { text: 'Chapter 03 · Roofline과 Tiling', link: '/ch03/' },
            { text: 'Chapter 04 · xPU를 어떻게 비교할 것인가', link: '/ch04/' },
            { text: 'Chapter 05 · Python에서 Triton 커널로', link: '/ch05/' },
            { text: 'Chapter 06 · Tiled MatMul과 컴파일 과정', link: '/ch06/' }
          ]
        },
        { text: '🔤 용어 사전', link: '/intro/glossary' }
      ],

      sidebar: [
        {
          text: '🚀 서문 & 레퍼런스 (Preface)',
          collapsed: false,
          items: [
            { text: '📖 책 소개 & 5대 실행 스택', link: '/intro/overview' },
            { text: '❓ 독서 로드맵 & 자주 묻는 질문', link: '/intro/faq' },
            { text: '🔤 핵심 용어 사전 (42선)', link: '/intro/glossary' },
            { text: '✍️ 대표 저자 & 연구진 소개', link: '/intro/contributors' }
          ]
        },
        {
          text: 'Chapter 01 · 모델에서 실리콘까지',
          collapsed: false,
          items: [
            { text: '📘 전체 심화 본문 (실행 스택 해부)', link: '/ch01/' },
            { text: '⚡ 15분 핵심 압축 교안 (Core Digest)', link: '/ch01/guide' },
            {
              text: '🧑‍🔬 연구진 심화 노트 (5편)',
              collapsed: true,
              items: [
                { text: 'mbsong · PyTorch·XLA·MAX 2부작', link: '/ch01/researchers/mbsong' },
                { text: 'singon · 아키텍처 다이어그램 해부', link: '/ch01/researchers/singon' },
                { text: 'junpark · 실행 스택 핵심 요약', link: '/ch01/researchers/junpark' },
                { text: 'injokim · 인터랙티브 HTML & 덱', link: '/ch01/researchers/injokim' },
                { text: 'jaehyeong · 컴파일 파이프라인 정리', link: '/ch01/researchers/jaehyeong' }
              ]
            }
          ]
        },
        {
          text: 'Chapter 02 · 커널의 시간과 메모리',
          collapsed: false,
          items: [
            { text: '📘 전체 심화 본문 (연산 vs 메모리 병목)', link: '/ch02/' },
            { text: '⚡ 15분 핵심 압축 교안 (Core Digest)', link: '/ch02/guide' },
            {
              text: '🧑‍🔬 연구진 심화 노트 (5편)',
              collapsed: true,
              items: [
                { text: 'mbsong · GPU·TPU 메모리 계층 비교', link: '/ch02/researchers/mbsong' },
                { text: 'singon · 손계산 & 병목 판별', link: '/ch02/researchers/singon' },
                { text: 'junpark · SRAM vs DRAM 물리 구조', link: '/ch02/researchers/junpark' },
                { text: 'injokim · 수식 모델링 & 정량 분석', link: '/ch02/researchers/injokim' },
                { text: 'jaehyeong · 메모리 계층 & 실전 예제', link: '/ch02/researchers/jaehyeong' }
              ]
            }
          ]
        },
        {
          text: 'Chapter 03 · Roofline과 Tiling',
          collapsed: false,
          items: [
            { text: '📘 전체 심화 본문 (산술 강도와 타일링)', link: '/ch03/' },
            { text: '⚡ 15분 핵심 압축 교안 (Core Digest)', link: '/ch03/guide' },
            {
              text: '🧑‍🔬 연구진 심화 노트 (5편)',
              collapsed: true,
              items: [
                { text: 'mbsong · 타일 크기별 Roofline 분석', link: '/ch03/researchers/mbsong' },
                { text: 'singon · 4×4 & 4096 손계산 해설', link: '/ch03/researchers/singon' },
                { text: 'junpark · 2D Block Tiling 직관', link: '/ch03/researchers/junpark' },
                { text: 'injokim · 수식 유도 & 연습문제 풀이', link: '/ch03/researchers/injokim' },
                { text: 'jaehyeong · Roofline & Tiling 요약', link: '/ch03/researchers/jaehyeong' }
              ]
            }
          ]
        },
        {
          text: 'Chapter 04 · xPU를 어떻게 비교할 것인가',
          collapsed: false,
          items: [
            { text: '📘 전체 심화 본문 (GPU·TPU·NPU 비교)', link: '/ch04/' },
            { text: '⚡ 15분 핵심 압축 교안 (Core Digest)', link: '/ch04/guide' },
            {
              text: '🧑‍🔬 연구진 심화 노트 (3편)',
              collapsed: true,
              items: [
                { text: 'mbsong · GPU vs TPU vs NPU 비교', link: '/ch04/researchers/mbsong' },
                { text: 'singon · xPU 비교 기준 & 손계산', link: '/ch04/researchers/singon' },
                { text: 'junpark · 아키텍처 심층 리서치', link: '/ch04/researchers/junpark' }
              ]
            }
          ]
        },
        {
          text: 'Chapter 05 · Python에서 Triton 커널로',
          collapsed: false,
          items: [
            { text: '📘 전체 심화 본문 (1D 블록 & Softmax)', link: '/ch05/' },
            { text: '⚡ 15분 핵심 압축 교안 (Core Digest)', link: '/ch05/guide' },
            {
              text: '🧑‍🔬 연구진 심화 노트 (5편)',
              collapsed: true,
              items: [
                { text: 'mbsong · Vector Add & Fused Softmax', link: '/ch05/researchers/mbsong' },
                { text: 'singon · RTX 4070 실측 벤치마크', link: '/ch05/researchers/singon' },
                { text: 'junpark · Online Softmax & IR 분석', link: '/ch05/researchers/junpark' },
                { text: 'injokim · 블록 포인터 & 마스킹 해부', link: '/ch05/researchers/kiminjo' },
                { text: 'jaehyeong · Triton 핵심 요약', link: '/ch05/researchers/jaehyeong' }
              ]
            }
          ]
        },
        {
          text: 'Chapter 06 · Tiled MatMul과 컴파일 과정',
          collapsed: false,
          items: [
            { text: '📘 전체 심화 본문 (2D 타일 & 다단계 IR)', link: '/ch06/' },
            { text: '⚡ 15분 핵심 압축 교안 (Core Digest)', link: '/ch06/guide' },
            {
              text: '🧑‍🔬 연구진 심화 노트 (5편)',
              collapsed: true,
              items: [
                { text: 'mbsong · NVIDIA A100 IR·SASS 실측', link: '/ch06/researchers/mbsong' },
                { text: 'junpark · RTX 5090 (sm_120) 실측 해부', link: '/ch06/researchers/junpark' },
                { text: 'singon · L2 그룹핑 & IR 1:1 대응표', link: '/ch06/researchers/singon' },
                { text: 'injokim · 알고리즘 & MLIR 하향 변환', link: '/ch06/researchers/injokim' },
                { text: 'jaehyeong · 핵심 코드 & 컴파일 요약', link: '/ch06/researchers/jaehyeong' }
              ]
            }
          ]
        }
      ],

      socialLinks: [
        { icon: 'github', link: 'https://github.com/legato-user-group/tensor2silicon-lab' }
      ],

      search: {
        provider: 'local',
        options: {
          translations: {
            button: {
              buttonText: '웹북 검색 (수식·용어·코드)',
              buttonAriaLabel: '웹북 검색'
            },
            modal: {
              noResultsText: '검색 결과가 없습니다',
              resetButtonTitle: '초기화',
              footer: {
                selectText: '선택',
                navigateText: '이동',
                closeText: '닫기'
              }
            }
          }
        }
      },

      outline: {
        level: [2, 3],
        label: '📑 이 장의 목차'
      },

      docFooter: {
        prev: '이전 장',
        next: '다음 장'
      },

      lastUpdated: {
        text: '최종 업데이트'
      },

      notFound: {
        title: '페이지를 찾을 수 없습니다',
        quote:
          '요청하신 페이지 주소가 변경되었거나 이동되었습니다. 상단 검색(Ctrl + K)으로 용어를 찾거나 전체 목차 홈으로 이동해 보세요.',
        linkLabel: 'Tensor2Silicon 홈으로 이동',
        linkText: '🏠 전체 목차 홈으로 돌아가기'
      },

      footer: {
        message: '대표 저자 & 커리큘럼 설계: 이영빈 (Youngbin Lee, @yblee110) · Supported by MSIT & IITP (RS-2026-25521385)',
        copyright: 'Copyright © 2026 Youngbin Lee (@yblee110), Legato User Group & Tensor2Silicon Contributors (Apache-2.0)'
      }
    },

    mermaid: {
      theme: 'default'
    }
  })
)
