<script setup lang="ts">
import { computed, ref } from 'vue'
import { useData, withBase } from 'vitepress'

const SITE_URL = 'https://legato-user-group.github.io/tensor2silicon-lab'
const { page, frontmatter } = useData()

const copiedType = ref<'' | 'url' | 'md' | 'cite'>('')

const canonicalUrl = computed(() => {
  const rel = page.value.relativePath || ''
  if (!rel || rel === 'index.md') return `${SITE_URL}/`
  if (rel.endsWith('/index.md')) {
    return `${SITE_URL}/${rel.slice(0, -'index.md'.length)}`
  }
  return `${SITE_URL}/${rel.replace(/\.md$/, '.html')}`
})

const cleanTitle = computed(() => {
  return (frontmatter.value.title as string) || page.value.title || 'Tensor2Silicon: AI 모델에서 가속기 커널까지'
})

const is404OrHome = computed(() => {
  const rel = page.value.relativePath || ''
  return rel === 'index.md' || rel === '404.md' || frontmatter.value.layout === 'home'
})

const xShareUrl = computed(() => {
  const text = `${cleanTitle.value} — Tensor2Silicon 기술 웹북 (집필: 이영빈)`
  return `https://twitter.com/intent/tweet?text=${encodeURIComponent(text)}&url=${encodeURIComponent(canonicalUrl.value)}`
})

const linkedInShareUrl = computed(() => {
  return `https://www.linkedin.com/sharing/share-offsite/?url=${encodeURIComponent(canonicalUrl.value)}`
})

async function copyText(kind: 'url' | 'md' | 'cite') {
  let payload = canonicalUrl.value
  if (kind === 'md') {
    payload = `[${cleanTitle.value} | Tensor2Silicon](${canonicalUrl.value})`
  } else if (kind === 'cite') {
    payload = `이영빈 (Youngbin Lee, yblee), "${cleanTitle.value}," 『Tensor2Silicon: AI 모델에서 가속기 커널까지』, 모두의연구소 T2S Lab, 2026. Available: ${canonicalUrl.value}`
  }

  try {
    await navigator.clipboard.writeText(payload)
    copiedType.value = kind
    setTimeout(() => {
      if (copiedType.value === kind) copiedType.value = ''
    }, 2200)
  } catch {
    // Fallback for older browsers
    const ta = document.createElement('textarea')
    ta.value = payload
    document.body.appendChild(ta)
    ta.select()
    document.execCommand('copy')
    document.body.removeChild(ta)
    copiedType.value = kind
    setTimeout(() => {
      if (copiedType.value === kind) copiedType.value = ''
    }, 2200)
  }
}
</script>

<template>
  <div v-if="!is404OrHome" class="t2s-share-cite-bar">
    <div class="t2s-share-cite-head">
      <div class="t2s-share-cite-title">
        <span>🔗 <strong>이 장이 도움이 되셨나요?</strong> 동료에게 공유하거나 블로그·스터디 노트에 자유롭게 인용해 보세요 (Apache-2.0)</span>
      </div>
      <div class="t2s-share-cite-QuickLinks">
        <a :href="withBase('/intro/glossary')" class="t2s-share-mini-link">🔤 용어 사전</a>
        <a :href="withBase('/intro/faq')" class="t2s-share-mini-link">❓ FAQ</a>
      </div>
    </div>

    <div class="t2s-share-cite-actions">
      <button type="button" class="t2s-share-btn primary" @click="copyText('url')">
        {{ copiedType === 'url' ? '✅ 링크 복사 완료!' : '🔗 페이지 링크 복사' }}
      </button>
      <button type="button" class="t2s-share-btn" @click="copyText('md')">
        {{ copiedType === 'md' ? '✅ 마크다운 복사 완료!' : '📝 마크다운 링크 복사 (Velog·Notion·GitHub)' }}
      </button>
      <button type="button" class="t2s-share-btn" @click="copyText('cite')">
        {{ copiedType === 'cite' ? '✅ 인용문 복사 완료!' : '📚 출처 인용문 복사' }}
      </button>
      <a class="t2s-share-btn social" :href="xShareUrl" target="_blank" rel="noopener noreferrer">
        𝕏 공유
      </a>
      <a class="t2s-share-btn social" :href="linkedInShareUrl" target="_blank" rel="noopener noreferrer">
        in LinkedIn 공유
      </a>
    </div>
  </div>
</template>

<style scoped>
.t2s-share-cite-bar {
  margin: 36px 0 12px 0;
  padding: 16px 18px;
  border-radius: 12px;
  background: var(--vp-c-bg-soft);
  border: 1px solid var(--vp-c-divider);
  display: flex;
  flex-direction: column;
  gap: 12px;
}

.t2s-share-cite-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 8px;
}

.t2s-share-cite-title {
  font-size: 0.85rem;
  color: var(--vp-c-text-2);
  line-height: 1.45;
}

.t2s-share-cite-title strong {
  color: var(--vp-c-text-1);
}

.t2s-share-cite-QuickLinks {
  display: flex;
  gap: 10px;
}

.t2s-share-mini-link {
  font-size: 0.76rem;
  font-weight: 700;
  color: var(--vp-c-brand-1) !important;
  text-decoration: none !important;
}

.t2s-share-mini-link:hover {
  text-decoration: underline !important;
}

.t2s-share-cite-actions {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
}

.t2s-share-btn {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  padding: 6px 12px;
  border-radius: 8px;
  font-size: 0.78rem;
  font-weight: 600;
  cursor: pointer;
  background: var(--vp-c-bg);
  color: var(--vp-c-text-1) !important;
  border: 1px solid var(--vp-c-divider);
  text-decoration: none !important;
  transition: border-color 0.15s ease, transform 0.12s ease, background 0.15s ease;
}

.t2s-share-btn:hover {
  border-color: var(--vp-c-brand-1);
  color: var(--vp-c-brand-1) !important;
  transform: translateY(-1px);
}

.t2s-share-btn.primary {
  background: var(--vp-c-brand-soft);
  border-color: rgba(37, 99, 235, 0.35);
  color: var(--vp-c-brand-1) !important;
  font-weight: 700;
}
</style>
